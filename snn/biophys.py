# -*- coding: utf-8 -*-
"""Biophysically grounded spiking network simulator.

This module provides :class:`BiophysicalSNN`, a small dense NumPy
conductance-based LIF simulator used by the neuro-science experiments
(``snn/neuro_experiments.py``) and tests.  It is intentionally separate from
:class:`snn.simulator.VectorizedSNNSimulator` so that the legacy-equivalence
guarantees of the original simulator are never disturbed.

Features beyond the legacy simulator
-----------------------------------
* absolute refractory period ``t_ref`` (ms);
* adaptive threshold / spike-frequency adaptation (ALIF, Bellec et al. 2020):
  each spike raises the firing threshold by ``sfa_inc`` (mV) and the offset
  relaxes back with ``tau_sfa``;
* conductance based E/I synapses: signed weights (``W > 0`` excitatory with
  reversal ``e_exc`` / ``tau_exc``; ``W < 0`` inhibitory with ``e_inh`` /
  ``tau_inh``), using the same exponential conductance update as the legacy
  model (``I_syn = g (e_syn - V)``);
* optional Tsodyks-Markram short-term plasticity (Tsodyks & Markram 1998) on
  excitatory synapses: release probability ``u`` recovers towards ``U`` with
  ``tau_fac`` and available resources ``x`` recover towards 1 with
  ``tau_rec``; on a presynaptic spike ``u <- u + U (1 - u)``, the released
  fraction is ``u * x`` and ``x <- x - u * x``.  ``tau_fac > tau_rec`` gives
  facilitation dominated synapses, the reverse gives depression dominated;
* pluggable local plasticity rules (:class:`snn.plasticity.PlasticityRule`)
  applied to the dense weight matrix with an optional ``plastic_mask``;
* optional intrinsic plasticity (:class:`snn.plasticity.IntrinsicPlasticity`)
  adjusting each neuron's threshold towards a target firing rate (Triesch
  2005);
* external per-step plateau events (dendritic plateau potentials used by
  BTSP) and a scalar / per-neuron neuromodulator signal (three-factor
  learning, burst-dependent plasticity).
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Optional, Sequence

import numpy as np

from .plasticity import IntrinsicPlasticity, PlasticityRule, StepContext


@dataclass(frozen=True)
class BioNeuronParams:
    """Conductance-based LIF neuron with refractoriness and adaptation."""

    tau_mem: float = 20.0  # membrane time constant (ms)
    e_leak: float = -60.0  # leak reversal potential (mV)
    v_reset: float = -70.0  # reset voltage after a spike (mV)
    v_thresh: float = -50.0  # spike threshold (mV)
    t_ref: float = 0.0  # absolute refractory period (ms)
    sfa_inc: float = 0.0  # threshold increment per spike (mV, ALIF)
    tau_sfa: float = 100.0  # adaptation decay time constant (ms)


@dataclass(frozen=True)
class BioSynapseParams:
    """Conductance synapses + optional Tsodyks-Markram short-term plasticity."""

    e_exc: float = 0.0  # excitatory reversal potential (mV)
    tau_exc: float = 3.0  # excitatory conductance decay (ms)
    e_inh: float = -80.0  # inhibitory reversal potential (mV)
    tau_inh: float = 5.0  # inhibitory conductance decay (ms)
    stp_enabled: bool = False
    stp_u: float = 0.2  # baseline release probability U
    stp_tau_fac: float = 100.0  # facilitation time constant (ms)
    stp_tau_rec: float = 800.0  # recovery time constant (ms)


@dataclass
class BioSimulationResult:
    time_ms: np.ndarray  # (T,) step start times (ms)
    spike_raster: np.ndarray  # (T, n_post) bool
    weight_history: Optional[np.ndarray]  # (T + 1, n_post, n_pre)
    voltage_history: Optional[np.ndarray]  # (T, n_post)
    final_voltages: np.ndarray  # (n_post,)
    final_weights: np.ndarray  # (n_post, n_pre)
    elapsed_s: float

    @property
    def mean_firing_rate_hz(self) -> np.ndarray:
        if self.time_ms.size == 0:
            return np.zeros(self.spike_raster.shape[1])
        duration_s = max(self.time_ms[-1] - self.time_ms[0], 1e-9) / 1000.0
        return self.spike_raster.sum(axis=0) / duration_s


class BiophysicalSNN:
    """Dense conductance-based LIF network with pluggable local plasticity.

    Parameters
    ----------
    n_pre, n_post:
        Numbers of presynaptic (input) and postsynaptic (output) neurons.
        Each simulation step receives an external presynaptic spike vector of
        shape ``(n_pre,)``; this feed-forward formulation keeps the focus on
        the plasticity rules rather than on network wiring.
    weights:
        Dense ``(n_post, n_pre)`` weight matrix.  Positive entries are
        excitatory synapses, negative entries inhibitory ones.  Modified in
        place by the plasticity rules.
    neuron, synapse:
        Biophysical parameters (see :class:`BioNeuronParams` and
        :class:`BioSynapseParams`).
    plastic_rules:
        Ordered list of :class:`PlasticityRule` instances.  ``reset`` is
        called on each of them for every run (unless ``reset_rules=False``).
    plastic_mask:
        Optional boolean ``(n_post, n_pre)`` mask selecting weights that rules
        are allowed to change.
    intrinsic_plasticity:
        Optional :class:`IntrinsicPlasticity` controller for threshold
        homeostasis.
    """

    def __init__(
        self,
        n_pre: int,
        n_post: int,
        weights: np.ndarray | None = None,
        *,
        neuron: BioNeuronParams | None = None,
        synapse: BioSynapseParams | None = None,
        dt: float = 1.0,
        v_init: float | None = None,
        plastic_rules: Sequence[PlasticityRule] | None = None,
        plastic_mask: np.ndarray | None = None,
        intrinsic_plasticity: IntrinsicPlasticity | None = None,
    ):
        if n_pre <= 0 or n_post <= 0:
            raise ValueError("n_pre and n_post must be positive")
        if dt <= 0:
            raise ValueError("dt must be positive")
        self.n_pre = int(n_pre)
        self.n_post = int(n_post)
        self.dt = float(dt)
        self.neuron = neuron or BioNeuronParams()
        self.synapse = synapse or BioSynapseParams()

        if weights is None:
            self.weights = np.zeros((self.n_post, self.n_pre), dtype=np.float64)
        else:
            w = np.array(weights, dtype=np.float64, copy=True)
            if w.shape != (self.n_post, self.n_pre):
                raise ValueError(
                    f"weights must have shape {(self.n_post, self.n_pre)}, got {w.shape}"
                )
            self.weights = w

        self.v_init = self.neuron.e_leak if v_init is None else float(v_init)

        self.rules: list[PlasticityRule] = list(plastic_rules or [])
        for rule in self.rules:
            rule.reset(self.n_post, self.n_pre)

        if plastic_mask is not None:
            mask = np.asarray(plastic_mask, dtype=bool)
            if mask.shape != (self.n_post, self.n_pre):
                raise ValueError(
                    f"plastic_mask must have shape {(self.n_post, self.n_pre)}, got {mask.shape}"
                )
            self.plastic_mask: np.ndarray | None = mask
        else:
            self.plastic_mask = None

        self.intrinsic_plasticity = intrinsic_plasticity
        if intrinsic_plasticity is not None:
            intrinsic_plasticity.reset(self.n_post)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _prepare_modulator(
        self, neuromodulator: np.ndarray | float | None, n_steps: int
    ) -> tuple[str, np.ndarray | float | None]:
        if neuromodulator is None:
            return "none", None
        arr = np.asarray(neuromodulator, dtype=np.float64)
        if arr.ndim == 0:
            return "scalar", float(arr)
        if arr.ndim == 1:
            if arr.shape[0] != n_steps:
                raise ValueError(
                    f"neuromodulator time series must have length {n_steps}, got {arr.shape}"
                )
            return "time", arr
        if arr.ndim == 2 and arr.shape == (n_steps, self.n_post):
            return "time_post", arr
        raise ValueError(
            "neuromodulator must be a scalar, a (T,) array or a (T, n_post) array, "
            f"got shape {arr.shape}"
        )

    # ------------------------------------------------------------------
    # simulation
    # ------------------------------------------------------------------
    def run(
        self,
        pre_spikes: np.ndarray,
        *,
        plateau: np.ndarray | None = None,
        neuromodulator: np.ndarray | float | None = None,
        record_weights: bool = True,
        record_voltage: bool = False,
        reset_rules: bool = True,
    ) -> BioSimulationResult:
        """Simulate the network over ``T = len(pre_spikes)`` steps of ``dt`` ms.

        Parameters
        ----------
        pre_spikes:
            Boolean ``(T, n_pre)`` array of presynaptic spikes.
        plateau:
            Optional boolean ``(T, n_post)`` array of dendritic plateau events
            (used by :class:`snn.plasticity.BTSPRule`).
        neuromodulator:
            Optional third factor: scalar, ``(T,)`` per-step values or
            ``(T, n_post)`` per-neuron per-step values.
        record_weights, record_voltage:
            Whether to store weight / membrane trajectories.
        reset_rules:
            Reset all plasticity rule and intrinsic plasticity states before
            running (weights themselves are kept).
        """
        pre = np.asarray(pre_spikes, dtype=bool)
        if pre.ndim != 2 or pre.shape[1] != self.n_pre:
            raise ValueError(
                f"pre_spikes must have shape (T, {self.n_pre}), got {pre.shape}"
            )
        n_steps = pre.shape[0]
        if plateau is not None:
            plateau = np.asarray(plateau, dtype=bool)
            if plateau.shape != (n_steps, self.n_post):
                raise ValueError(
                    f"plateau must have shape ({n_steps}, {self.n_post}), got {plateau.shape}"
                )
        mod_mode, mod_data = self._prepare_modulator(neuromodulator, n_steps)

        if reset_rules:
            for rule in self.rules:
                rule.reset(self.n_post, self.n_pre)
            if self.intrinsic_plasticity is not None:
                self.intrinsic_plasticity.reset(self.n_post)

        dt = self.dt
        neuron = self.neuron
        synapse = self.synapse
        n_post, n_pre = self.n_post, self.n_pre
        weights = self.weights

        exp_mem = float(np.exp(-dt / neuron.tau_mem))
        exp_exc = float(np.exp(-dt / synapse.tau_exc))
        exp_inh = float(np.exp(-dt / synapse.tau_inh))
        exp_sfa = float(np.exp(-dt / neuron.tau_sfa)) if neuron.tau_sfa > 0 else 0.0
        ref_steps = int(round(neuron.t_ref / dt)) if neuron.t_ref > 0 else 0

        stp_on = synapse.stp_enabled
        if stp_on:
            if not (0.0 < synapse.stp_u <= 1.0):
                raise ValueError("stp_u must be in (0, 1]")
            exp_fac = (
                float(np.exp(-dt / synapse.stp_tau_fac))
                if synapse.stp_tau_fac > 0
                else 0.0
            )
            exp_rec = float(np.exp(-dt / synapse.stp_tau_rec))
            stp_u_state = np.full((n_post, n_pre), synapse.stp_u, dtype=np.float64)
            stp_x_state = np.ones((n_post, n_pre), dtype=np.float64)

        V = np.full(n_post, self.v_init, dtype=np.float64)
        ref_count = np.zeros(n_post, dtype=np.int64)
        adapt = np.zeros(n_post, dtype=np.float64)
        g_exc = np.zeros((n_post, n_pre), dtype=np.float64)
        g_inh = np.zeros((n_post, n_pre), dtype=np.float64)

        spike_raster = np.zeros((n_steps, n_post), dtype=bool)
        weight_history = None
        if record_weights:
            weight_history = np.empty((n_steps + 1, n_post, n_pre), dtype=np.float64)
            weight_history[0] = weights
        voltage_history = None
        if record_voltage:
            voltage_history = np.empty((n_steps, n_post), dtype=np.float64)

        times = np.arange(n_steps, dtype=np.float64) * dt
        start = perf_counter()

        for k in range(n_steps):
            t = float(times[k])

            # ---------------- neuron update ----------------
            i_syn = (
                g_exc.sum(axis=1) * (synapse.e_exc - V)
                + g_inh.sum(axis=1) * (synapse.e_inh - V)
            )
            v_new = (V - neuron.e_leak - i_syn) * exp_mem + neuron.e_leak + i_syn

            adapt *= exp_sfa
            thresh = neuron.v_thresh + adapt
            if self.intrinsic_plasticity is not None:
                thresh = thresh + self.intrinsic_plasticity.theta

            can_spike = ref_count <= 0
            spiked = can_spike & (v_new >= thresh)
            V = np.where(can_spike, v_new, neuron.v_reset)
            V = np.where(spiked, neuron.v_reset, V)

            ref_count = np.maximum(ref_count - 1, 0)
            if spiked.any():
                ref_count = np.where(spiked, ref_steps, ref_count)
                adapt = np.where(spiked, adapt + neuron.sfa_inc, adapt)
            spike_raster[k] = spiked

            # ---------------- synapse update ----------------
            pre_now = pre[k]
            w_pos = np.maximum(weights, 0.0)
            w_neg = np.maximum(-weights, 0.0)

            if stp_on:
                stp_u_state += (synapse.stp_u - stp_u_state) * (1.0 - exp_fac)
                stp_x_state = 1.0 - (1.0 - stp_x_state) * exp_rec
                if pre_now.any():
                    stp_u_state[:, pre_now] += synapse.stp_u * (
                        1.0 - stp_u_state[:, pre_now]
                    )
                    release = stp_u_state[:, pre_now] * stp_x_state[:, pre_now]
                    g_exc[:, pre_now] += w_pos[:, pre_now] * release
                    g_inh[:, pre_now] += w_neg[:, pre_now]
                    stp_x_state[:, pre_now] -= (
                        stp_u_state[:, pre_now] * stp_x_state[:, pre_now]
                    )
            elif pre_now.any():
                g_exc[:, pre_now] += w_pos[:, pre_now]
                g_inh[:, pre_now] += w_neg[:, pre_now]

            g_exc *= exp_exc
            g_inh *= exp_inh

            # ---------------- local plasticity ----------------
            if self.rules:
                plateau_now = None if plateau is None else plateau[k]
                if mod_mode == "none":
                    mod_now = None
                elif mod_mode == "scalar":
                    mod_now = mod_data
                elif mod_mode == "time":
                    mod_now = float(mod_data[k])  # type: ignore[index]
                else:  # "time_post"
                    mod_now = mod_data[k]  # type: ignore[index]
                for rule in self.rules:
                    ctx = StepContext(
                        t=t,
                        dt=dt,
                        pre_spike=pre_now,
                        post_spike=spiked,
                        plateau=plateau_now,
                        neuromodulator=mod_now,
                        weights=weights,
                    )
                    delta = rule.step(ctx)
                    if delta is not None:
                        rule.apply(weights, delta, self.plastic_mask)

            # ---------------- intrinsic plasticity / recording ----------------
            if self.intrinsic_plasticity is not None:
                self.intrinsic_plasticity.step(spiked, dt)
            if voltage_history is not None:
                voltage_history[k] = V
            if weight_history is not None:
                weight_history[k + 1] = weights

        elapsed = perf_counter() - start
        return BioSimulationResult(
            time_ms=times,
            spike_raster=spike_raster,
            weight_history=weight_history,
            voltage_history=voltage_history,
            final_voltages=V.copy(),
            final_weights=weights.copy(),
            elapsed_s=elapsed,
        )
