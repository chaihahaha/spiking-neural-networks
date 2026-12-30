# -*- coding: utf-8 -*-
"""Repository-style unsupervised STDP spiking neural network classifier.

This model keeps the core ingredients of the original project --
leaky integrate-and-fire neurons, conductance/current synapses and pairwise
exponential STDP -- and scales them to 28x28 images:

* input neurons emit Poisson spikes with rate ``max_rate_hz * pixel`` over
  ``T`` simulation steps (rate coding);
* an excitatory LIF population is fully connected to the input through
  plastic weights ``W`` (784 x n_exc);
* lateral inhibition is modelled by a shared inhibitory conductance
  (reversal potential ``E_i``) kicked by every excitatory spike;
* every excitatory neuron may fire at most once per image; weight updates use
  exponential pre/post traces, weights are kept non-negative and normalised
  per column (homeostasis / competition);
* classification is done by a logistic-regression read-out trained on
  first-spike latency features (as in Diehl & Cook 2015).

Everything is batched on the GPU with plain PyTorch tensors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch


@dataclass
class STDPConfig:
    n_input: int = 784
    n_exc: int = 2000
    n_steps: int = 200  # ms, dt = 1 ms
    dt_ms: float = 1.0
    max_rate_hz: float = 63.75
    gain: float = 500.0
    tau_mem: float = 100.0
    tau_syn_e: float = 5.0
    tau_syn_inh: float = 10.0
    tau_pre: float = 20.0
    tau_post: float = 20.0
    v_rest: float = -65.0
    v_thresh: float = -52.0
    e_inh: float = -80.0
    inh_kick: float = 0.12
    a_plus: float = 0.1
    a_minus: float = -0.05
    w_init_max: float = 0.3
    seed: int = 0


class STDPSNN:
    def __init__(self, config: STDPConfig, device: torch.device | str = "cpu"):
        self.config = config
        self.device = torch.device(device)
        gen = torch.Generator(device=self.device)
        gen.manual_seed(config.seed)
        w = torch.rand(
            config.n_input, config.n_exc, device=self.device, generator=gen
        ) * config.w_init_max
        w = w / w.sum(dim=0, keepdim=True)
        self.W = w
        self._gen = torch.Generator(device=self.device)
        self._gen.manual_seed(config.seed + 12345)

        self.decay_e = math.exp(-config.dt_ms / config.tau_syn_e)
        self.decay_i = math.exp(-config.dt_ms / config.tau_syn_inh)
        self.decay_m = math.exp(-config.dt_ms / config.tau_mem)
        self.decay_pre = math.exp(-config.dt_ms / config.tau_pre)
        self.decay_post = math.exp(-config.dt_ms / config.tau_post)
        self.p_max = config.max_rate_hz * config.dt_ms / 1000.0

    @property
    def n_params(self) -> int:
        return self.config.n_input * self.config.n_exc

    # ------------------------------------------------------------------
    @torch.no_grad()
    def train_batch(self, x01: torch.Tensor) -> dict:
        """One plasticity pass over a batch of images ``(B, 784)`` in [0, 1]."""
        cfg = self.config
        B = x01.shape[0]
        dev = self.device
        T = cfg.n_steps
        n_e = cfg.n_exc

        p_in = (x01 * self.p_max).clamp(0.0, 1.0)
        I_e = torch.zeros(B, n_e, device=dev)
        g_inh = torch.zeros(B, 1, device=dev)
        V = torch.full((B, n_e), cfg.v_rest, device=dev)
        fired = torch.zeros(B, n_e, dtype=torch.bool, device=dev)
        pre_trace = torch.zeros(B, cfg.n_input, device=dev)
        post_trace = torch.zeros(B, n_e, device=dev)

        total_spikes = 0.0
        image_fired = torch.zeros(B, dtype=torch.bool, device=dev)
        for _ in range(T):
            s_in = (torch.rand((B, cfg.n_input), device=dev, generator=self._gen) < p_in).float()
            pre_trace = pre_trace * self.decay_pre + s_in

            # neuron dynamics
            I_e = I_e * self.decay_e + (s_in @ self.W) * cfg.gain
            g_inh = g_inh * self.decay_i
            drive = I_e + g_inh * (cfg.e_inh - V)
            V = cfg.v_rest + (V - cfg.v_rest) * self.decay_m + drive * (1.0 - self.decay_m)

            eligible = (~fired) & (V >= cfg.v_thresh)
            if eligible.any():
                spk = eligible.float()
                fired |= eligible
                # STDP: LTP for pre-before-post (pre trace at post spike time),
                #       LTD for pre-after-post (post trace at pre spike time)
                dW_plus = pre_trace.T @ spk
                dW_minus = s_in.T @ post_trace
                self.W.add_((cfg.a_plus * dW_plus + cfg.a_minus * dW_minus) / B)
                self.W.clamp_(min=0.0)
                col_sum = self.W.sum(dim=0, keepdim=True).clamp_min(1e-12)
                self.W.div_(col_sum)

                V = torch.where(eligible, torch.full_like(V, cfg.v_rest), V)
                g_inh = g_inh + cfg.inh_kick * spk.sum(dim=1, keepdim=True)
                post_trace = post_trace * self.decay_post + spk

                total_spikes += float(spk.sum().item())
                image_fired |= spk.sum(dim=1) > 0
            else:
                post_trace = post_trace * self.decay_post

        return {
            "spikes_per_image": total_spikes / B,
            "fraction_images_with_spike": float(image_fired.float().mean().item()),
            "weight_sum_mean": float(self.W.sum(dim=0).mean().item()),
        }

    @torch.no_grad()
    def extract_features(self, x01: torch.Tensor, batch_size: int = 256) -> torch.Tensor:
        """First-spike latency features: ``(T - t_first) / T`` if fired else 0."""
        cfg = self.config
        dev = self.device
        T = cfg.n_steps
        n_e = cfg.n_exc
        feats = []
        n = x01.shape[0]
        for start in range(0, n, batch_size):
            xb = x01[start : start + batch_size]
            B = xb.shape[0]
            p_in = (xb * self.p_max).clamp(0.0, 1.0)
            I_e = torch.zeros(B, n_e, device=dev)
            g_inh = torch.zeros(B, 1, device=dev)
            V = torch.full((B, n_e), cfg.v_rest, device=dev)
            fired = torch.zeros(B, n_e, dtype=torch.bool, device=dev)
            first_time = torch.full((B, n_e), T, dtype=torch.float32, device=dev)
            for t in range(T):
                s_in = (
                    torch.rand((B, cfg.n_input), device=dev, generator=self._gen) < p_in
                ).float()
                I_e = I_e * self.decay_e + (s_in @ self.W) * cfg.gain
                g_inh = g_inh * self.decay_i
                drive = I_e + g_inh * (cfg.e_inh - V)
                V = (
                    cfg.v_rest
                    + (V - cfg.v_rest) * self.decay_m
                    + drive * (1.0 - self.decay_m)
                )
                eligible = (~fired) & (V >= cfg.v_thresh)
                if eligible.any():
                    first_time = torch.where(eligible, torch.full_like(first_time, float(t)), first_time)
                    fired |= eligible
                    V = torch.where(eligible, torch.full_like(V, cfg.v_rest), V)
                    g_inh = g_inh + cfg.inh_kick * eligible.float().sum(dim=1, keepdim=True)
            feat = torch.where(fired, (T - first_time) / T, torch.zeros_like(first_time))
            feats.append(feat.cpu())
        return torch.cat(feats, dim=0)

    def config_dict(self) -> dict:
        return asdict(self.config)
