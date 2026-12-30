# -*- coding: utf-8 -*-
"""Vectorised NumPy implementation of the legacy LIF + STDP simulator.

It reproduces the event semantics of ``legacy/run_sim.py`` (same update order,
same spike-window conditions, same STDP rule) but runs one to two orders of
magnitude faster because all neurons and synapses are updated with array
operations instead of Python objects.

Known deviations from the legacy code (intentional bug fixes):

* dead Euler-integration code (``delta_t``) is removed -- the legacy
  ``Neuron.tick`` / ``Synapse.tick`` already used the exact exponential
  solution, the Euler helpers were never called;
* firing-rate bins are contiguous 1000 ms windows counted from ``t_0``
  instead of the legacy off-by-one bookkeeping;
* empty spike trains are supported (the legacy ``InputNeuron`` raised
  ``IndexError``);
* spike recording does not rely on the float comparison ``V == V_reset`` but
  uses the threshold-crossing event directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Optional

import numpy as np

from .config import SimulationConfig
from .topology import NetworkSpec


@dataclass
class SimulationResult:
    config: SimulationConfig
    time_ticks: np.ndarray  # (n_steps,) simulation time of each tick (ms)
    weight_history: Optional[np.ndarray]  # (n_steps + 1, n_synapses)
    spike_raster: np.ndarray  # (n_steps, n_outputs) bool, hidden spiking
    firing_rate_bins: np.ndarray  # (n_bins, n_outputs) spike count per bin
    bin_ms: float
    final_voltages: np.ndarray  # (n_outputs,)
    pre_idx: np.ndarray
    post_idx: np.ndarray
    is_excitatory: np.ndarray
    source_kind: np.ndarray
    n_input: int
    elapsed_s: float

    @property
    def n_outputs(self) -> int:
        return int(self.spike_raster.shape[1])

    @property
    def total_spikes(self) -> np.ndarray:
        return self.spike_raster.sum(axis=0)

    @property
    def mean_firing_rate_hz(self) -> np.ndarray:
        duration_s = (self.time_ticks[-1] - self.time_ticks[0] + self.config.time_step_sim) / 1000.0
        if duration_s <= 0:
            return np.zeros(self.n_outputs)
        return self.total_spikes / duration_s


class VectorizedSNNSimulator:
    """Simulate a :class:`NetworkSpec` under ``config``."""

    def __init__(
        self,
        config: SimulationConfig,
        network: NetworkSpec,
        bin_ms: float = 1000.0,
    ):
        if config.n_steps <= 0:
            raise ValueError("Simulation must have at least one time step")
        self.config = config
        self.network = network
        self.bin_ms = float(bin_ms)

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def _input_last_spike_series(self, n_steps: int, ticks: np.ndarray) -> np.ndarray:
        """Last-spike time of every input neuron after each tick.

        Mirrors ``InputNeuron.tick``: the neuron remembers the most recent
        spike that fell into a simulation window ``[tt, tt + dt)``.  Spikes
        before the first tick are never recorded.
        """
        config = self.config
        dt = config.time_step_sim
        init_ls = config.t_0 + dt
        net = self.network
        trains = list(net.exc_trains) + list(net.inh_trains)
        if len(trains) != net.n_input:
            raise ValueError(
                f"expected {net.n_input} input spike trains, got {len(trains)}"
            )

        series = np.full((net.n_input, n_steps), init_ls, dtype=np.float64)
        window_end = ticks + dt
        for i, train in enumerate(trains):
            train = np.sort(np.unique(np.asarray(train, dtype=np.float64)))
            train = train[train >= init_ls]  # spikes before first tick are ignored
            if train.size == 0:
                continue
            pos = np.searchsorted(train, window_end, side="left") - 1
            valid = pos >= 0
            series[i, valid] = train[pos[valid]]
        return series

    # ------------------------------------------------------------------
    # main entry point
    # ------------------------------------------------------------------
    def run(self, record_weights: bool = True) -> SimulationResult:
        config = self.config
        net = self.network
        dt = config.time_step_sim
        n_steps = config.n_steps
        n_out = net.n_outputs
        n_syn = net.n_synapses

        ticks = config.t_0 + dt * np.arange(1, n_steps + 1, dtype=np.float64)

        # constant factors / parameters
        neuron = config.neuron
        stdp = config.stdp
        exp_mem = np.exp(-dt / neuron.tau_mem)
        exp_syn = np.exp(-dt / net.tau_syn)
        e_syn = net.e_syn
        pre_idx = net.pre_idx
        post_idx = net.post_idx
        is_exc = net.is_excitatory
        pre_is_input = pre_idx < net.n_input
        pre_input_idx = np.where(pre_is_input, pre_idx, 0)
        pre_hidden_idx = np.where(pre_is_input, 0, pre_idx - net.n_input)

        # input spike timing precomputed once
        input_series = self._input_last_spike_series(n_steps, ticks)

        # state
        V = np.full(n_out, neuron.v_reset, dtype=np.float64)
        hidden_last_spike = np.full(n_out, config.t_0 + dt, dtype=np.float64)
        g = np.zeros(n_syn, dtype=np.float64)
        w = net.init_weight.astype(np.float64).copy()

        spike_raster = np.zeros((n_steps, n_out), dtype=bool)
        weight_history = (
            np.empty((n_steps + 1, n_syn), dtype=np.float64) if record_weights else None
        )
        if weight_history is not None:
            weight_history[0] = w

        start = perf_counter()
        for k in range(n_steps):
            tt = ticks[k]

            # ---------------- neuron tick ----------------
            syn_current = np.bincount(
                post_idx,
                weights=g * (e_syn - V[post_idx]),
                minlength=n_out,
            )
            V_new = (
                (V - neuron.e_leak - syn_current) * exp_mem
                + neuron.e_leak
                + syn_current
            )
            spiked = V_new >= neuron.v_thresh
            V = np.where(spiked, neuron.v_reset, V_new)
            hidden_last_spike = np.where(spiked, tt, hidden_last_spike)
            spike_raster[k] = spiked

            # ---------------- synapse tick ---------------
            pre_ls = np.where(
                pre_is_input,
                input_series[pre_input_idx, k],
                hidden_last_spike[pre_hidden_idx],
            )
            post_ls = hidden_last_spike[post_idx]

            pre_spiked = (tt - dt <= pre_ls) & (pre_ls < tt + dt)
            post_spiked = (tt - dt <= post_ls) & (post_ls < tt + dt)

            g += np.where(pre_spiked, w, 0.0)
            g *= exp_syn

            stdp_mask = is_exc & (pre_spiked | post_spiked)
            if stdp_mask.any():
                affected = np.flatnonzero(stdp_mask)
                delta_t = pre_ls[affected] - post_ls[affected]
                # np.where evaluates both branches; the exponential that is
                # later discarded can overflow for large |delta_t| -- ignore it.
                with np.errstate(over="ignore", under="ignore"):
                    dw = np.where(
                        delta_t > 0,
                        stdp.a_ltd * np.exp(-delta_t / stdp.tau_ltd),
                        np.where(
                            delta_t < 0,
                            stdp.a_ltp * np.exp(delta_t / stdp.tau_ltp),
                            0.0,
                        ),
                    )
                w[affected] = np.clip(
                    w[affected] + dw, stdp.w_min, stdp.w_max
                )

            if weight_history is not None:
                weight_history[k + 1] = w

        elapsed = perf_counter() - start

        # firing-rate binning (contiguous windows [t0 + n*bin, t0 + (n+1)*bin))
        bin_steps = max(int(round(self.bin_ms / dt)), 1)
        n_full, rem = divmod(n_steps, bin_steps)
        chunks = [
            spike_raster[i * bin_steps : (i + 1) * bin_steps].sum(axis=0)
            for i in range(n_full)
        ]
        if rem:
            chunks.append(spike_raster[n_full * bin_steps :].sum(axis=0))
        firing_rate_bins = (
            np.stack(chunks, axis=0)
            if chunks
            else np.zeros((0, n_out), dtype=np.int64)
        )

        return SimulationResult(
            config=config,
            time_ticks=ticks,
            weight_history=weight_history,
            spike_raster=spike_raster,
            firing_rate_bins=firing_rate_bins.astype(np.int64),
            bin_ms=self.bin_ms,
            final_voltages=V,
            pre_idx=pre_idx,
            post_idx=post_idx,
            is_excitatory=is_exc,
            source_kind=net.source_kind,
            n_input=net.n_input,
            elapsed_s=elapsed,
        )
