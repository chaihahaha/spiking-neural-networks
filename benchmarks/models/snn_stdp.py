# -*- coding: utf-8 -*-
"""Biophysical unsupervised spiking neural network classifier.

The original repository-style unsupervised model (LIF + pairwise exponential
STDP + lateral inhibition) has been upgraded with the mechanisms implemented
in :mod:`snn.biophys` and :mod:`snn.plasticity`:

* conductance-based LIF neurons with excitatory/inhibitory reversal
  potentials, an absolute refractory period and spike-frequency adaptation
  (adaptive threshold / ALIF, Bellec et al. 2020);
* Tsodyks-Markram short-term plasticity (Tsodyks & Markram 1997): release
  probability ``u`` and available resources ``x`` have the same state for all
  synapses sharing a presynaptic input, so they are stored per input neuron;
* all-to-all triplet STDP (Pfister & Gerstner 2006) with the trace update
  order of :class:`snn.plasticity.TripletSTDP` (traces decay, plasticity is
  evaluated at ``t - eps``, then traces are incremented);
* per-neuron L1 synaptic normalisation (INCF course; Turrigiano 1998) and
  optional intrinsic threshold plasticity towards a target firing rate
  (Triesch 2005, ``ip_enabled``; disabled by default because on this benchmark
  it doubles firing and degrades accuracy/noise robustness);
* a shared lateral inhibitory conductance kicked by excitatory spikes;
* unsupervised first-spike latency / spike-count features followed by a
  logistic-regression read-out (cf. Diehl & Cook 2015).

Every image is simulated for ``T`` ms with ``dt = 1 ms``; batches run in
parallel on the GPU, with plasticity accumulated across the batch exactly in
the same average-update style as the old benchmark (online causal rules).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch


@dataclass
class STDPConfig:
    # network / simulation
    n_input: int = 784
    n_exc: int = 2000
    n_steps: int = 200  # ms, dt = 1 ms
    dt_ms: float = 1.0
    max_rate_hz: float = 63.75
    gain: float = 80.0  # scales normalised synaptic weights into conductances
    # conductance-based LIF neuron (same conventions as snn.biophys)
    tau_mem: float = 20.0
    e_leak: float = -60.0
    v_reset: float = -70.0
    v_thresh: float = -50.0
    t_ref: float = 3.0
    sfa_inc: float = 4.0
    tau_sfa: float = 100.0
    # synapses + lateral inhibition
    e_exc: float = 0.0
    tau_exc: float = 5.0
    e_inh: float = -80.0
    tau_inh: float = 10.0
    inh_kick: float = 0.12
    # Tsodyks-Markram short-term plasticity (facilitating visual-cortex regime)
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
    normalize_every: int = 1  # steps; after weight updates
    # intrinsic threshold plasticity (Triesch 2005), optional
    ip_enabled: bool = False
    ip_r_target: float = 2.0
    ip_eta: float = 1e-3
    ip_tau_rate: float = 2000.0
    ip_theta_min: float = -15.0
    ip_theta_max: float = 40.0
    # read-out features
    feature_mode: str = "latency"  # "latency" | "latency_count" | "count"
    seed: int = 0


class STDPSNN:
    """GPU-vectorised biophysical SNN with local triplet-STDP plasticity."""

    def __init__(self, config: STDPConfig, device: torch.device | str = "cpu"):
        self.config = config
        self.device = torch.device(device)
        if config.feature_mode not in ("latency", "latency_count", "count"):
            raise ValueError(f"unknown feature_mode {config.feature_mode!r}")
        gen = torch.Generator(device=self.device)
        gen.manual_seed(config.seed)
        w = torch.rand(
            config.n_input, config.n_exc, device=self.device, generator=gen
        ) * config.w_init_max
        w = w / w.sum(dim=0, keepdim=True)
        self.W = w
        self.theta = torch.zeros(config.n_exc, device=self.device)
        self._rate_ema = torch.zeros(config.n_exc, device=self.device)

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
        self.p_max = cfg.max_rate_hz * cfg.dt_ms / 1000.0
        self.ref_steps = int(round(cfg.t_ref / cfg.dt_ms)) if cfg.t_ref > 0 else 0

    @property
    def n_params(self) -> int:
        return self.config.n_input * self.config.n_exc

    @property
    def n_features(self) -> int:
        return self.config.n_exc * (2 if self.config.feature_mode == "latency_count" else 1)

    # ------------------------------------------------------------------
    @torch.no_grad()
    def train_batch(self, x01: torch.Tensor) -> dict:
        """One plasticity pass over a batch of images ``(B, 784)`` in [0, 1]."""
        cfg = self.config
        dev = self.device
        B = x01.shape[0]
        T = cfg.n_steps
        n_e = cfg.n_exc
        n_in = cfg.n_input
        dtype = self.W.dtype

        p_in = (x01 * self.p_max).clamp(0.0, 1.0)
        v = torch.full((B, n_e), cfg.e_leak, device=dev, dtype=dtype)
        ref_count = torch.zeros(B, n_e, device=dev, dtype=torch.int32)
        ref_fill = torch.tensor(self.ref_steps, device=dev, dtype=torch.int32)
        adapt = torch.zeros(B, n_e, device=dev, dtype=dtype)
        g_exc = torch.zeros(B, n_e, device=dev, dtype=dtype)
        g_inh = torch.zeros(B, 1, device=dev, dtype=dtype)

        if cfg.stp_enabled:
            stp_u_state = torch.full((B, n_in), cfg.stp_u, device=dev, dtype=dtype)
            stp_x_state = torch.ones(B, n_in, device=dev, dtype=dtype)

        r1 = torch.zeros(B, n_in, device=dev, dtype=dtype)
        r2 = torch.zeros(B, n_in, device=dev, dtype=dtype)
        o1 = torch.zeros(B, n_e, device=dev, dtype=dtype)
        o2 = torch.zeros(B, n_e, device=dev, dtype=dtype)

        total_spikes = 0.0
        image_fired = torch.zeros(B, dtype=torch.bool, device=dev)
        theta = self.theta
        W = self.W
        inv_B = 1.0 / B
        step_since_norm = 0

        for _ in range(T):
            # ---- neuron update (conductance LIF + ALIF + refractoriness) ----
            # exact exponential-Euler update for dV/dt = (E_leak - V +
            # g_exc (E_exc - V) + g_inh (E_inh - V)) / tau_mem; stable for any
            # conductance (global inhibition can be large)
            g_tot = 1.0 + g_exc + g_inh
            v_inf = (cfg.e_leak + g_exc * cfg.e_exc + g_inh * cfg.e_inh) / g_tot
            decay_eff = torch.exp(-cfg.dt_ms * g_tot / cfg.tau_mem)
            v_new = v_inf + (v - v_inf) * decay_eff

            adapt.mul_(self.decay_sfa)
            thresh = cfg.v_thresh + adapt
            if cfg.ip_enabled:
                thresh = thresh + theta
            can_spike = ref_count <= 0
            spiked = can_spike & (v_new >= thresh)
            v = torch.where(can_spike, v_new, torch.full_like(v, cfg.v_reset))
            v = torch.where(spiked, torch.full_like(v, cfg.v_reset), v)
            ref_count = (ref_count - 1).clamp_min_(0)
            if spiked.any():
                ref_count = torch.where(spiked, ref_fill, ref_count)
                adapt = torch.where(spiked, adapt + cfg.sfa_inc, adapt)

            # ---- presynaptic Poisson spikes + short-term plasticity ----
            s_in = (
                torch.rand((B, n_in), device=dev, generator=self._gen) < p_in
            ).to(dtype)
            if cfg.stp_enabled:
                stp_u_state.add_((cfg.stp_u - stp_u_state) * (1.0 - self.exp_fac))
                stp_x_state = 1.0 - (1.0 - stp_x_state) * self.exp_rec
                hit = s_in > 0.5
                stp_u_state = torch.where(
                    hit,
                    stp_u_state + cfg.stp_u * (1.0 - stp_u_state),
                    stp_u_state,
                )
                release = torch.where(hit, stp_u_state * stp_x_state, torch.zeros_like(s_in))
                stp_x_state = torch.where(
                    hit, stp_x_state - stp_u_state * stp_x_state, stp_x_state
                )
                s_eff = release  # s_in is 1 where release is non-zero
            else:
                s_eff = s_in

            # ---- synaptic conductances ----
            g_exc = (g_exc + (s_eff @ W) * cfg.gain) * self.decay_exc
            g_inh = g_inh * self.decay_inh + cfg.inh_kick * spiked.sum(
                dim=1, keepdim=True
            ).to(dtype)

            # ---- triplet STDP (Pfister & Gerstner 2006) ----
            r1.mul_(self.decay_r1)
            r2.mul_(self.decay_r2)
            o1.mul_(self.decay_o1)
            o2.mul_(self.decay_o2)
            post = spiked.to(dtype)
            pre = s_in
            updated = False
            if spiked.any():
                coef_post = post * (cfg.a2_plus + cfg.a3_plus * o2)
                dW = r1.transpose(0, 1) @ coef_post
                W.add_(dW, alpha=cfg.stdp_lr * inv_B)
                updated = True
            if s_in.any():
                coef_pre = pre * (cfg.a2_minus + cfg.a3_minus * r2)
                dW_minus = coef_pre.transpose(0, 1) @ o1
                W.add_(dW_minus, alpha=-cfg.stdp_lr * inv_B)
                updated = True
            if updated and cfg.normalize_weights:
                step_since_norm += 1
                if step_since_norm >= cfg.normalize_every:
                    step_since_norm = 0
                    W.clamp_(0.0, cfg.w_max)
                    col_sum = W.sum(dim=0, keepdim=True).clamp_min(1e-12)
                    W.div_(col_sum)
            r1.add_(pre)
            r2.add_(pre)
            o1.add_(post)
            o2.add_(post)

            # ---- intrinsic threshold plasticity (Triesch 2005) ----
            if cfg.ip_enabled:
                # average instantaneous firing rate across the batch (Hz)
                rate_inst = post.mean(dim=0) * (1000.0 / cfg.dt_ms)
                self._rate_ema.mul_(self.decay_ip_rate).add_(
                    rate_inst * (cfg.dt_ms / cfg.ip_tau_rate)
                )
                theta.add_(
                    cfg.ip_eta * (self._rate_ema - cfg.ip_r_target) * cfg.dt_ms
                )
                theta.clamp_(cfg.ip_theta_min, cfg.ip_theta_max)

            total_spikes += float(post.sum().item())
            image_fired |= spiked.any(dim=1)

        return {
            "spikes_per_image": total_spikes / B,
            "fraction_images_with_spike": float(image_fired.float().mean().item()),
            "weight_sum_mean": float(self.W.sum(dim=0).mean().item()),
            "theta_mean": float(self.theta.mean().item()),
        }

    # ------------------------------------------------------------------
    @torch.no_grad()
    def extract_features(
        self, x01: torch.Tensor, batch_size: int = 256, feature_mode: str | None = None
    ) -> torch.Tensor:
        """Read-out features from frozen dynamics (first-spike latency / count)."""
        cfg = self.config
        dev = self.device
        mode = feature_mode or cfg.feature_mode
        if mode not in ("latency", "latency_count", "count"):
            raise ValueError(f"unknown feature_mode {mode!r}")
        T = cfg.n_steps
        n_e = cfg.n_exc
        n_in = cfg.n_input
        dtype = self.W.dtype
        feats = []
        n = x01.shape[0]
        for start in range(0, n, batch_size):
            xb = x01[start : start + batch_size]
            B = xb.shape[0]
            p_in = (xb * self.p_max).clamp(0.0, 1.0)
            v = torch.full((B, n_e), cfg.e_leak, device=dev, dtype=dtype)
            ref_count = torch.zeros(B, n_e, device=dev, dtype=torch.int32)
            ref_fill = torch.tensor(self.ref_steps, device=dev, dtype=torch.int32)
            adapt = torch.zeros(B, n_e, device=dev, dtype=dtype)
            g_exc = torch.zeros(B, n_e, device=dev, dtype=dtype)
            g_inh = torch.zeros(B, 1, device=dev, dtype=dtype)
            first_time = torch.full((B, n_e), float(T), device=dev, dtype=dtype)
            spike_count = torch.zeros(B, n_e, device=dev, dtype=dtype)
            if cfg.stp_enabled:
                stp_u_state = torch.full((B, n_in), cfg.stp_u, device=dev, dtype=dtype)
                stp_x_state = torch.ones(B, n_in, device=dev, dtype=dtype)
            for t in range(T):
                g_tot = 1.0 + g_exc + g_inh
                v_inf = (cfg.e_leak + g_exc * cfg.e_exc + g_inh * cfg.e_inh) / g_tot
                decay_eff = torch.exp(-cfg.dt_ms * g_tot / cfg.tau_mem)
                v_new = v_inf + (v - v_inf) * decay_eff
                adapt.mul_(self.decay_sfa)
                thresh = cfg.v_thresh + adapt
                if cfg.ip_enabled:
                    thresh = thresh + self.theta
                can_spike = ref_count <= 0
                spiked = can_spike & (v_new >= thresh)
                v = torch.where(can_spike, v_new, torch.full_like(v, cfg.v_reset))
                v = torch.where(spiked, torch.full_like(v, cfg.v_reset), v)
                ref_count = (ref_count - 1).clamp_min_(0)
                if spiked.any():
                    ref_count = torch.where(spiked, ref_fill, ref_count)
                    adapt = torch.where(spiked, adapt + cfg.sfa_inc, adapt)

                s_in = (
                    torch.rand((B, n_in), device=dev, generator=self._gen) < p_in
                ).to(dtype)
                if cfg.stp_enabled:
                    stp_u_state.add_((cfg.stp_u - stp_u_state) * (1.0 - self.exp_fac))
                    stp_x_state = 1.0 - (1.0 - stp_x_state) * self.exp_rec
                    hit = s_in > 0.5
                    stp_u_state = torch.where(
                        hit,
                        stp_u_state + cfg.stp_u * (1.0 - stp_u_state),
                        stp_u_state,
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
                g_exc = (g_exc + (s_eff @ self.W) * cfg.gain) * self.decay_exc
                g_inh = g_inh * self.decay_inh + cfg.inh_kick * spiked.sum(
                    dim=1, keepdim=True
                ).to(dtype)

                if spiked.any():
                    first_time = torch.where(
                        spiked & (spike_count == 0),
                        torch.full_like(first_time, float(t)),
                        first_time,
                    )
                    spike_count += spiked.to(dtype)

            latency = torch.where(
                spike_count > 0,
                (float(T) - first_time) / float(T),
                torch.zeros_like(first_time),
            )
            if mode == "latency":
                feat = latency
            elif mode == "count":
                feat = spike_count / float(T)
            else:
                feat = torch.cat([latency, spike_count / float(T)], dim=1)
            feats.append(feat.cpu())
        return torch.cat(feats, dim=0)

    def config_dict(self) -> dict:
        return asdict(self.config)
