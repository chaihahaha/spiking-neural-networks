# -*- coding: utf-8 -*-
"""Hierarchical biophysical SNN with dopamine RPE-gated local plasticity.

The benchmark network combines two ideas from computational neuroscience:

1. **Hierarchical recurrent processing**: a conductance-based LIF layer
   (``n_exc`` neurons) sends feed-forward spikes to a second LIF layer
   (``n_exc2`` neurons), and the higher layer sends top-down excitatory
   feedback back to layer 1.  Each layer has refractoriness, spike-frequency
   adaptation (ALIF), lateral inhibition, Tsodyks-Markram short-term
   plasticity at the sensory input, all-to-all triplet STDP and L1 synaptic
   normalisation.

2. **Dopamine reward-prediction-error neurons**: the decision layer has one
   value-predicting class neuron per class (``Q_k = W3[:, k] . x + b3[k]``,
   where ``x`` is the row-normalised trial-integrated first-spike eligibility
   trace of the excitatory layers: a spike opens a decaying synaptic tag, the
   tag is accumulated over the trial, so neurons that respond early accumulate
   more eligibility by the time the reward arrives).  A stochastic decision is sampled from
   ``softmax(Q / temperature)``.  A phasic dopamine neuron compares the
   environmental reward ``r`` (e.g. +1 for a correct choice, -1 for an
   incorrect one) with the chosen class neuron's prediction
   ``Q_a`` and fires ``RPE = r - Q_a`` (Schultz et al. 1997; Montague et al.
   1996).  The dopamine signal gates three-factor Hebbian plasticity
   (Frémaux & Gerstner 2016; Gerstner et al. 2018)::

       dW3[:, a] = eta * RPE * x,    db3[a] = eta * RPE

   so incorrect decisions depress the synapses that drove the wrong class
   neuron while correct decisions strengthen them.  Maximising expected
   reward (classification accuracy) therefore emerges from local
   reward-prediction-error-gated Hebbian updates rather than an explicit
   loss function, gradient, back-propagation or optimiser.
   In practice the benchmark trains in two biological phases: an unsupervised
   triplet-STDP consolidation phase (local Hebbian feature learning with
   ``y=None``), followed by a dopamine-RPE phase in which the STDP weights are
   held fixed (``stdp=False``) while the three-factor rule shapes the value
   neurons; simultaneous STDP drift otherwise prevents the slower reward
   signal from converging.  ``extract_features`` still exposes top-layer
   first-spike latency / count features for an optional linear-probe
   diagnostic.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn.functional as F


@dataclass
class STDPConfig:
    # network / simulation
    n_input: int = 784
    n_exc: int = 2000  # layer 1 excitatory neurons
    n_exc2: int = 256  # layer 2 excitatory neurons
    n_out: int = 10  # decision / value neurons
    n_steps: int = 200  # ms, dt = 1 ms
    dt_ms: float = 1.0
    max_rate_hz: float = 63.75
    gain: float = 80.0  # L1 feed-forward conductance gain
    gain2: float = 80.0  # L2 feed-forward conductance gain
    # top-down feedback L2 -> L1
    feedback_enabled: bool = True
    feedback_gain: float = 0.25  # weak top-down modulation preserves L1 selectivity
    feedback_plastic: bool = True
    # conductance-based LIF neuron (same conventions as snn.biophys)
    tau_mem: float = 20.0
    e_leak: float = -60.0
    v_reset: float = -70.0
    v_thresh: float = -50.0
    t_ref: float = 3.0
    sfa_inc: float = 4.0
    tau_sfa: float = 100.0
    # synapses + lateral inhibition (per-layer kick)
    e_exc: float = 0.0
    tau_exc: float = 5.0
    e_inh: float = -80.0
    tau_inh: float = 10.0
    inh_kick: float = 0.12
    inh_kick2: float = 1.0
    # Tsodyks-Markram short-term plasticity at the sensory input
    stp_enabled: bool = True
    stp_u: float = 0.15
    stp_tau_fac: float = 680.0
    stp_tau_rec: float = 200.0
    # Pfister & Gerstner (2006) all-to-all triplet STDP.
    # Time constants are the visual-cortex fit; the absolute coefficients are
    # rescaled for Poisson rate-coded input (single-pass, T = 200 ms), keeping
    # the a3/a2 frequency-dependent triplet ratio.
    tau_plus: float = 16.8
    tau_minus: float = 33.7
    tau_x: float = 101.0
    tau_y: float = 125.0
    a2_plus: float = 0.1
    a3_plus: float = 0.05
    a2_minus: float = 0.05
    a3_minus: float = 0.01
    stdp_lr: float = 1.0
    w_max: float = 1.0
    w_init_max: float = 0.3
    # synaptic normalisation (L1 per postsynaptic neuron)
    normalize_weights: bool = True
    normalize_every: int = 1
    # intrinsic threshold plasticity (Triesch 2005), optional
    ip_enabled: bool = False
    ip_r_target: float = 2.0
    ip_eta: float = 1e-3
    ip_tau_rate: float = 2000.0
    ip_theta_min: float = -15.0
    ip_theta_max: float = 40.0
    # ---- dopamine RPE three-factor decision plasticity ----
    rpe_enabled: bool = True
    rpe_feature_mode: str = "first_spike"  # first_spike | trace | rate
    rpe_feature_layers: str = "l1_l2"  # l1 | l2 | l1_l2
    rpe_feature_layer_norm: bool = True  # L2-normalise each layer before concat
    rpe_l2_weight: float = 0.25  # relative read-out weight of L2 vs L1 features
    rpe_feature_norm: str = "l2"  # l2 | none
    rpe_feature_scale: float = 1.0
    rpe_tau_elig: float = 66.7  # ms, decay of the first-spike eligibility trace
    actor_temperature: float = 0.5
    actor_weight_decay: float = 0.0
    actor_weight_clip: float = 0.0
    actor_deterministic: bool = False
    rpe_lr_actor: float = 5.0
    rpe_lr_hidden: float = 0.0  # RPE-gated Hebbian on W1/W2 (off by default)
    rpe_lr_feedback: float = 0.0  # RPE-gated Hebbian on feedback Wfb
    reward_correct: float = 1.0
    reward_wrong: float = -1.0
    rpe_clip: float = 5.0
    # dopamine neuron: tonic baseline + phasic RPE-driven burst / pause (Hz)
    da_tonic_hz: float = 5.0
    da_gain_hz: float = 20.0
    # read-out features for the optional linear probe (diagnostic only)
    feature_mode: str = "latency"  # "latency" | "latency_count" | "count"
    seed: int = 0


class STDPSNN:
    """GPU-vectorised hierarchical biophysical SNN with DA-RPE plasticity."""

    def __init__(self, config: STDPConfig, device: torch.device | str = "cpu"):
        self.config = config
        self.device = torch.device(device)
        if config.feature_mode not in ("latency", "latency_count", "count"):
            raise ValueError(f"unknown feature_mode {config.feature_mode!r}")
        if config.rpe_feature_mode not in ("first_spike", "trace", "rate"):
            raise ValueError(f"unknown rpe_feature_mode {config.rpe_feature_mode!r}")
        if config.rpe_feature_layers not in ("l1", "l2", "l1_l2"):
            raise ValueError(f"unknown rpe_feature_layers {config.rpe_feature_layers!r}")
        if config.rpe_feature_norm not in ("l2", "none"):
            raise ValueError(f"unknown rpe_feature_norm {config.rpe_feature_norm!r}")
        if config.n_exc <= 0 or config.n_exc2 <= 0:
            raise ValueError("n_exc and n_exc2 must be positive")
        gen = torch.Generator(device=self.device)
        gen.manual_seed(config.seed)

        def col_l1(rows: int, cols: int, generator: torch.Generator) -> torch.Tensor:
            w = torch.rand(rows, cols, device=self.device, generator=generator) * config.w_init_max
            return w / w.sum(dim=0, keepdim=True).clamp_min(1e-12)

        self.W1 = col_l1(config.n_input, config.n_exc, gen)
        self.W2 = col_l1(config.n_exc, config.n_exc2, gen)
        if config.feedback_enabled:
            self.Wfb = col_l1(config.n_exc2, config.n_exc, gen)
        else:
            self.Wfb = torch.zeros(0, device=self.device)

        # decision / value layer: one linear Q neuron per class, zero-initialised
        n_feat = self.n_rpe_features
        self.W3 = torch.zeros(n_feat, config.n_out, device=self.device)
        self.b3 = torch.zeros(config.n_out, device=self.device)

        self.theta1 = torch.zeros(config.n_exc, device=self.device)
        self.theta2 = torch.zeros(config.n_exc2, device=self.device)
        self._rate_ema1 = torch.zeros(config.n_exc, device=self.device)
        self._rate_ema2 = torch.zeros(config.n_exc2, device=self.device)

        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(config.seed + 12345)

        cfg = config
        self.decay_mem = math.exp(-cfg.dt_ms / cfg.tau_mem)
        self.decay_exc = math.exp(-cfg.dt_ms / cfg.tau_exc)
        self.decay_inh = math.exp(-cfg.dt_ms / cfg.tau_inh)
        self.decay_sfa = math.exp(-cfg.dt_ms / cfg.tau_sfa) if cfg.tau_sfa > 0 else 0.0
        self.decay_r1 = math.exp(-cfg.dt_ms / cfg.tau_plus)
        self.decay_r2 = math.exp(-cfg.dt_ms / cfg.tau_x)
        self.decay_o1 = math.exp(-cfg.dt_ms / cfg.tau_minus)
        self.decay_o2 = math.exp(-cfg.dt_ms / cfg.tau_y)
        self.exp_fac = (
            math.exp(-cfg.dt_ms / cfg.stp_tau_fac) if cfg.stp_tau_fac > 0 else 0.0
        )
        self.exp_rec = math.exp(-cfg.dt_ms / cfg.stp_tau_rec)
        self.decay_ip_rate = math.exp(-cfg.dt_ms / cfg.ip_tau_rate)
        self.decay_elig = math.exp(-cfg.dt_ms / cfg.rpe_tau_elig)
        self.p_max = cfg.max_rate_hz * cfg.dt_ms / 1000.0
        self.ref_steps = int(round(cfg.t_ref / cfg.dt_ms)) if cfg.t_ref > 0 else 0

    @property
    def n_rpe_features(self) -> int:
        cfg = self.config
        if cfg.rpe_feature_layers == "l1":
            return cfg.n_exc
        if cfg.rpe_feature_layers == "l2":
            return cfg.n_exc2
        return cfg.n_exc + cfg.n_exc2

    @property
    def n_params(self) -> int:
        cfg = self.config
        n = cfg.n_input * cfg.n_exc + cfg.n_exc * cfg.n_exc2
        n += self.n_rpe_features * cfg.n_out + cfg.n_out  # decision Q neurons
        if cfg.feedback_enabled:
            n += cfg.n_exc2 * cfg.n_exc
        return n

    @property
    def n_features(self) -> int:
        return self.config.n_exc2 * (
            2 if self.config.feature_mode == "latency_count" else 1
        )

    # ------------------------------------------------------------------
    def _triplet_update(
        self, W, pre, post, r1, r2, o1, o2, inv_B: float, do_norm: bool
    ) -> None:
        cfg = self.config
        r1.mul_(self.decay_r1)
        r2.mul_(self.decay_r2)
        o1.mul_(self.decay_o1)
        o2.mul_(self.decay_o2)
        coef_post = post * (cfg.a2_plus + cfg.a3_plus * o2)
        W.add_(r1.transpose(0, 1) @ coef_post, alpha=cfg.stdp_lr * inv_B)
        coef_pre = pre * (cfg.a2_minus + cfg.a3_minus * r2)
        W.add_(coef_pre.transpose(0, 1) @ o1, alpha=-cfg.stdp_lr * inv_B)
        W.clamp_(0.0, cfg.w_max)
        if do_norm:
            W.div_(W.sum(dim=0, keepdim=True).clamp_min(1e-12))
        r1.add_(pre)
        r2.add_(pre)
        o1.add_(post)
        o2.add_(post)

    def _normalize_cols(self, W: torch.Tensor) -> None:
        cfg = self.config
        W.clamp_(0.0, cfg.w_max)
        W.div_(W.sum(dim=0, keepdim=True).clamp_min(1e-12))

    # ------------------------------------------------------------------
    @torch.no_grad()
    def _run(
        self,
        x01: torch.Tensor,
        y: torch.Tensor | None = None,
        learn: bool = False,
        stdp_learn: bool = True,
        record_features: bool = False,
        feature_mode: str | None = None,
    ) -> dict:
        """Simulate one trial (T steps) for a batch of images ``(B, 784)``."""
        cfg = self.config
        dev = self.device
        B = x01.shape[0]
        T = cfg.n_steps
        n_in, n1, n2 = cfg.n_input, cfg.n_exc, cfg.n_exc2
        dtype = self.W1.dtype
        p_in = (x01 * self.p_max).clamp(0.0, 1.0)

        # layer 1 state
        v1 = torch.full((B, n1), cfg.e_leak, device=dev, dtype=dtype)
        ref1 = torch.zeros(B, n1, device=dev, dtype=torch.int32)
        adapt1 = torch.zeros_like(v1)
        g1_exc = torch.zeros_like(v1)
        g1_inh = torch.zeros(B, 1, device=dev, dtype=dtype)
        # layer 2 state
        v2 = torch.full((B, n2), cfg.e_leak, device=dev, dtype=dtype)
        ref2 = torch.zeros(B, n2, device=dev, dtype=torch.int32)
        adapt2 = torch.zeros_like(v2)
        g2_exc = torch.zeros_like(v2)
        g2_inh = torch.zeros(B, 1, device=dev, dtype=dtype)
        ref_fill = torch.tensor(self.ref_steps, device=dev, dtype=torch.int32)

        if cfg.stp_enabled:
            stp_u_state = torch.full((B, n_in), cfg.stp_u, device=dev, dtype=dtype)
            stp_x_state = torch.ones(B, n_in, device=dev, dtype=dtype)

        if learn and stdp_learn:
            # triplet traces: W1 (n_in -> n1), W2 (n1 -> n2), Wfb (n2 -> n1)
            r1_w1 = torch.zeros(B, n_in, device=dev, dtype=dtype)
            r2_w1 = torch.zeros(B, n_in, device=dev, dtype=dtype)
            o1_w1 = torch.zeros(B, n1, device=dev, dtype=dtype)
            o2_w1 = torch.zeros(B, n1, device=dev, dtype=dtype)
            r1_w2 = torch.zeros(B, n1, device=dev, dtype=dtype)
            r2_w2 = torch.zeros(B, n1, device=dev, dtype=dtype)
            o1_w2 = torch.zeros(B, n2, device=dev, dtype=dtype)
            o2_w2 = torch.zeros(B, n2, device=dev, dtype=dtype)
            if cfg.feedback_enabled and cfg.feedback_plastic:
                r1_fb = torch.zeros(B, n2, device=dev, dtype=dtype)
                r2_fb = torch.zeros(B, n2, device=dev, dtype=dtype)
                o1_fb = torch.zeros(B, n1, device=dev, dtype=dtype)
                o2_fb = torch.zeros(B, n1, device=dev, dtype=dtype)

        if cfg.rpe_enabled:
            # decaying eligibility traces of both excitatory layers plus their
            # trial-integrated tags read out by the dopamine-gated decision layer
            e_in = torch.zeros(B, n_in, device=dev, dtype=dtype)
            e_l1 = torch.zeros(B, n1, device=dev, dtype=dtype)
            e_l2 = torch.zeros(B, n2, device=dev, dtype=dtype)
            acc_l1 = torch.zeros(B, n1, device=dev, dtype=dtype)
            acc_l2 = torch.zeros(B, n2, device=dev, dtype=dtype)
            fired_l1 = torch.zeros(B, n1, device=dev, dtype=torch.bool)
            fired_l2 = torch.zeros(B, n2, device=dev, dtype=torch.bool)

        count_l2 = torch.zeros(B, n2, device=dev, dtype=dtype)
        count_l1 = torch.zeros(B, n1, device=dev, dtype=dtype)
        if record_features:
            first_l1 = torch.full((B, n1), float(T), device=dev, dtype=dtype)
            first_l2 = torch.full((B, n2), float(T), device=dev, dtype=dtype)

        inv_B = 1.0 / B
        tot_l1 = torch.zeros((), device=dev, dtype=dtype)
        tot_l2 = torch.zeros((), device=dev, dtype=dtype)

        for t in range(T):
            # ---- layer 1 neuron update (conductance LIF + ALIF + refractory) ----
            g_tot = 1.0 + g1_exc + g1_inh
            v_inf = (cfg.e_leak + g1_exc * cfg.e_exc + g1_inh * cfg.e_inh) / g_tot
            decay_eff = torch.exp(-cfg.dt_ms * g_tot / cfg.tau_mem)
            v1_new = v_inf + (v1 - v_inf) * decay_eff
            adapt1.mul_(self.decay_sfa)
            thresh1 = cfg.v_thresh + adapt1
            if cfg.ip_enabled:
                thresh1 = thresh1 + self.theta1
            can1 = ref1 <= 0
            sp1 = can1 & (v1_new >= thresh1)
            v1 = torch.where(can1, v1_new, torch.full_like(v1, cfg.v_reset))
            v1 = torch.where(sp1, torch.full_like(v1, cfg.v_reset), v1)
            ref1 = (ref1 - 1).clamp_min_(0)
            if sp1.any():
                ref1 = torch.where(sp1, ref_fill, ref1)
                adapt1 = torch.where(sp1, adapt1 + cfg.sfa_inc, adapt1)
            s1 = sp1.to(dtype)

            # ---- layer 2 neuron update ----
            g_tot = 1.0 + g2_exc + g2_inh
            v_inf = (cfg.e_leak + g2_exc * cfg.e_exc + g2_inh * cfg.e_inh) / g_tot
            decay_eff = torch.exp(-cfg.dt_ms * g_tot / cfg.tau_mem)
            v2_new = v_inf + (v2 - v_inf) * decay_eff
            adapt2.mul_(self.decay_sfa)
            thresh2 = cfg.v_thresh + adapt2
            if cfg.ip_enabled:
                thresh2 = thresh2 + self.theta2
            can2 = ref2 <= 0
            sp2 = can2 & (v2_new >= thresh2)
            v2 = torch.where(can2, v2_new, torch.full_like(v2, cfg.v_reset))
            v2 = torch.where(sp2, torch.full_like(v2, cfg.v_reset), v2)
            ref2 = (ref2 - 1).clamp_min_(0)
            if sp2.any():
                ref2 = torch.where(sp2, ref_fill, ref2)
                adapt2 = torch.where(sp2, adapt2 + cfg.sfa_inc, adapt2)
            s2 = sp2.to(dtype)

            # ---- Poisson sensory input + facilitating STP ----
            s_in = (
                torch.rand((B, n_in), device=dev, generator=self._gen) < p_in
            ).to(dtype)
            if cfg.stp_enabled:
                stp_u_state.add_((cfg.stp_u - stp_u_state) * (1.0 - self.exp_fac))
                stp_x_state = 1.0 - (1.0 - stp_x_state) * self.exp_rec
                hit = s_in > 0.5
                stp_u_state = torch.where(
                    hit, stp_u_state + cfg.stp_u * (1.0 - stp_u_state), stp_u_state
                )
                release = torch.where(
                    hit, stp_u_state * stp_x_state, torch.zeros_like(s_in)
                )
                stp_x_state = torch.where(
                    hit, stp_x_state - stp_u_state * stp_x_state, stp_x_state
                )
                s_eff = release
            else:
                s_eff = s_in

            # ---- synaptic conductances (1-step synaptic delay) ----
            if cfg.feedback_enabled:
                fb_in = (s2 @ self.Wfb) * cfg.feedback_gain
            else:
                fb_in = 0.0
            g1_exc = (g1_exc + (s_eff @ self.W1) * cfg.gain + fb_in) * self.decay_exc
            g2_exc = (g2_exc + (s1 @ self.W2) * cfg.gain2) * self.decay_exc
            g1_inh = g1_inh * self.decay_inh + cfg.inh_kick * s1.sum(
                dim=1, keepdim=True
            )
            g2_inh = g2_inh * self.decay_inh + cfg.inh_kick2 * s2.sum(
                dim=1, keepdim=True
            )

            # ---- eligibility traces for dopamine three-factor plasticity ----
            if cfg.rpe_enabled:
                if cfg.rpe_feature_mode != "rate":
                    e_l1.mul_(self.decay_elig)
                    e_l2.mul_(self.decay_elig)
                    if cfg.rpe_feature_mode == "first_spike":
                        new1 = sp1 & ~fired_l1
                        new2 = sp2 & ~fired_l2
                        e_l1.add_(new1.to(dtype))
                        e_l2.add_(new2.to(dtype))
                        fired_l1 = fired_l1 | sp1
                        fired_l2 = fired_l2 | sp2
                    else:  # "trace": every spike contributes
                        e_l1.add_(s1)
                        e_l2.add_(s2)
                    # trial-integrated synaptic tag: early spikes accumulate
                    # eligibility for longer before the reward is delivered
                    acc_l1.add_(e_l1)
                    acc_l2.add_(e_l2)
                if cfg.rpe_lr_hidden > 0:
                    e_in.mul_(self.decay_elig).add_(s_in)

            # ---- local unsupervised triplet STDP ----
            if learn and stdp_learn:
                do_norm = cfg.normalize_every <= 1 or (t % cfg.normalize_every == 0)
                self._triplet_update(
                    self.W1, s_in, s1, r1_w1, r2_w1, o1_w1, o2_w1, inv_B, do_norm
                )
                self._triplet_update(
                    self.W2, s1, s2, r1_w2, r2_w2, o1_w2, o2_w2, inv_B, do_norm
                )
                if cfg.feedback_enabled and cfg.feedback_plastic:
                    self._triplet_update(
                        self.Wfb, s2, s1, r1_fb, r2_fb, o1_fb, o2_fb, inv_B, do_norm
                    )

            # ---- optional intrinsic plasticity ----
            if cfg.ip_enabled and learn and stdp_learn:
                r1_inst = s1.mean(dim=0) * (1000.0 / cfg.dt_ms)
                self._rate_ema1.mul_(self.decay_ip_rate).add_(
                    r1_inst * (cfg.dt_ms / cfg.ip_tau_rate)
                )
                self.theta1.add_(
                    cfg.ip_eta * (self._rate_ema1 - cfg.ip_r_target) * cfg.dt_ms
                )
                self.theta1.clamp_(cfg.ip_theta_min, cfg.ip_theta_max)
                r2_inst = s2.mean(dim=0) * (1000.0 / cfg.dt_ms)
                self._rate_ema2.mul_(self.decay_ip_rate).add_(
                    r2_inst * (cfg.dt_ms / cfg.ip_tau_rate)
                )
                self.theta2.add_(
                    cfg.ip_eta * (self._rate_ema2 - cfg.ip_r_target) * cfg.dt_ms
                )
                self.theta2.clamp_(cfg.ip_theta_min, cfg.ip_theta_max)

            # ---- activity bookkeeping ----
            count_l1 += s1
            count_l2 += s2
            if record_features:
                fired1 = s1 > 0.5
                new1f = fired1 & (count_l1 == 1)
                first_l1 = torch.where(
                    new1f, torch.full_like(first_l1, float(t)), first_l1
                )
                fired = s2 > 0.5
                new = fired & (count_l2 == 1)
                first_l2 = torch.where(
                    new, torch.full_like(first_l2, float(t)), first_l2
                )
            tot_l1 += s1.sum()
            tot_l2 += s2.sum()

        out: dict = {}
        if record_features:
            latency = torch.where(
                count_l2 > 0,
                (float(T) - first_l2) / float(T),
                torch.zeros_like(first_l2),
            )
            cnt_rate = count_l2 / float(T)
            fm = feature_mode or cfg.feature_mode
            if fm == "latency":
                feat = latency
            elif fm == "count":
                feat = cnt_rate
            else:
                feat = torch.cat([latency, cnt_rate], dim=1)
            out["features"] = feat
            out["first_time_l1"] = first_l1.cpu()
            out["first_time_l2"] = first_l2.cpu()

        # ---- dopamine RPE neuron + three-factor Hebbian updates ----
        if cfg.rpe_enabled:
            if cfg.rpe_feature_mode == "rate":
                layer_feats = {"l1": count_l1 / float(T), "l2": count_l2 / float(T)}
            else:
                layer_feats = {"l1": acc_l1, "l2": acc_l2}
            parts = []
            for lname in ("l1", "l2"):
                if lname not in cfg.rpe_feature_layers:
                    continue
                v = layer_feats[lname]
                if cfg.rpe_feature_layer_norm:
                    v = v / v.norm(dim=1, keepdim=True).clamp_min(1e-6)
                if lname == "l2":
                    v = v * cfg.rpe_l2_weight
                parts.append(v)
            x = torch.cat(parts, dim=1) if len(parts) > 1 else parts[0]
            if cfg.rpe_feature_norm == "l2":
                x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-6)
            x = x * cfg.rpe_feature_scale
            out["rpe_features"] = x
            logits = x @ self.W3 + self.b3  # decision neurons' value predictions
            temp = max(cfg.actor_temperature, 1e-3)
            probs = torch.softmax(logits / temp, dim=1)
            if learn and y is not None and not cfg.actor_deterministic:
                action = torch.multinomial(probs, 1, generator=self._gen).squeeze(1)
            else:
                action = logits.argmax(dim=1)
            out["logits"] = logits
            out["probs"] = probs
            out["action"] = action

            if learn and y is not None:
                reward = torch.where(
                    action == y,
                    torch.full_like(logits[:, 0], cfg.reward_correct),
                    torch.full_like(logits[:, 0], cfg.reward_wrong),
                )
                q_chosen = logits.gather(1, action[:, None]).squeeze(1)
                rpe = (reward - q_chosen).clamp(-cfg.rpe_clip, cfg.rpe_clip)
                # phasic dopamine neuron: tonic baseline + RPE-driven burst / pause
                da_rate_hz = (cfg.da_tonic_hz + cfg.da_gain_hz * rpe).clamp_min(0.0)
                onehot = F.one_hot(action, cfg.n_out).to(dtype)
                # three-factor Hebbian: only the chosen value neuron is updated
                dW3 = ((x * rpe[:, None]).transpose(0, 1) @ onehot) * inv_B
                self.W3.add_(dW3, alpha=cfg.rpe_lr_actor)
                self.b3.add_((onehot.transpose(0, 1) @ rpe) * inv_B, alpha=cfg.rpe_lr_actor)
                if cfg.actor_weight_decay > 0:
                    self.W3.mul_(1.0 - cfg.actor_weight_decay)
                    self.b3.mul_(1.0 - cfg.actor_weight_decay)
                if cfg.actor_weight_clip > 0:
                    self.W3.clamp_(-cfg.actor_weight_clip, cfg.actor_weight_clip)
                    self.b3.clamp_(-cfg.actor_weight_clip, cfg.actor_weight_clip)
                # optional reward-modulated Hebbian on hidden layers
                if cfg.rpe_lr_hidden > 0:
                    f1, f2 = layer_feats["l1"], layer_feats["l2"]
                    dW2 = ((f1 * rpe[:, None]).transpose(0, 1) @ f2) * inv_B
                    self.W2.add_(dW2, alpha=cfg.rpe_lr_hidden)
                    self._normalize_cols(self.W2)
                    dW1 = ((e_in * rpe[:, None]).transpose(0, 1) @ f1) * inv_B
                    self.W1.add_(dW1, alpha=cfg.rpe_lr_hidden)
                    self._normalize_cols(self.W1)
                    if cfg.feedback_enabled and cfg.feedback_plastic and cfg.rpe_lr_feedback > 0:
                        dWfb = ((f2 * rpe[:, None]).transpose(0, 1) @ f1) * inv_B
                        self.Wfb.add_(dWfb, alpha=cfg.rpe_lr_feedback)
                        self._normalize_cols(self.Wfb)
                out["reward_mean"] = float(reward.mean().item())
                out["batch_acc"] = float((action == y).float().mean().item())
                out["rpe_mean"] = float(rpe.mean().item())
                out["da_rate_hz_mean"] = float(da_rate_hz.mean().item())
                out["value_mean"] = float(q_chosen.mean().item())

        out.update(
            {
                "spikes_per_image": float(tot_l2.item()) * inv_B,
                "spikes_l1_per_image": float(tot_l1.item()) * inv_B,
                "spikes_l2_per_image": float(tot_l2.item()) * inv_B,
                "fraction_images_with_spike": float(
                    (count_l2.sum(dim=1) > 0).float().mean().item()
                ),
                "weight_sum_mean": float(self.W1.sum(dim=0).mean().item()),
                "theta_mean": float(
                    0.5 * (self.theta1.mean().item() + self.theta2.mean().item())
                ),
            }
        )
        return out

    # ------------------------------------------------------------------
    @torch.no_grad()
    def train_batch(
        self, x01: torch.Tensor, y: torch.Tensor | None = None, stdp: bool = True
    ) -> dict:
        """One plasticity pass.

        ``stdp`` enables the local unsupervised triplet-STDP consolidation step;
        the dopamine three-factor decision plasticity always runs when ``y`` is
        supplied (``y`` is used only by the environment to deliver a scalar
        reward).
        """
        return self._run(x01, y=y, learn=True, stdp_learn=stdp, record_features=False)

    @torch.no_grad()
    def predict_actor(
        self, x01: torch.Tensor, batch_size: int = 256
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return deterministic (argmax) actor predictions and logits."""
        preds, logits = [], []
        n = x01.shape[0]
        for start in range(0, n, batch_size):
            out = self._run(x01[start : start + batch_size], y=None, learn=False)
            preds.append(out["action"].cpu())
            logits.append(out["logits"].cpu())
        return torch.cat(preds, dim=0), torch.cat(logits, dim=0)

    @torch.no_grad()
    def extract_features(
        self, x01: torch.Tensor, batch_size: int = 256, feature_mode: str | None = None
    ) -> torch.Tensor:
        """Top-layer first-spike latency / count features (linear probe)."""
        fm = feature_mode or self.config.feature_mode
        if fm not in ("latency", "latency_count", "count"):
            raise ValueError(f"unknown feature_mode {fm!r}")
        feats = []
        n = x01.shape[0]
        for start in range(0, n, batch_size):
            out = self._run(
                x01[start : start + batch_size],
                y=None,
                learn=False,
                record_features=True,
                feature_mode=fm,
            )
            feats.append(out["features"].cpu())
        return torch.cat(feats, dim=0)

    def config_dict(self) -> dict:
        return asdict(self.config)
