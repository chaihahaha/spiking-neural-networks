# -*- coding: utf-8 -*-
"""Reproducible runners for the two experiments of the original project."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import SimulationConfig, default_config
from .plotting import (
    plot_firing_rate,
    plot_network_topology,
    plot_stdp_all_weights,
    plot_stdp_correlated_weights,
)
from .simulator import SimulationResult, VectorizedSNNSimulator
from .spike_trains import generate_input_spike_trains
from .topology import build_ego_network, build_random_network


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    return value


def _save_summary(path: Path, summary: dict) -> None:
    path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def run_experiment_1(
    config: SimulationConfig | None = None,
    seed: int = 0,
    outdir: str | Path = "results",
) -> SimulationResult:
    """Single read-out neuron receiving two correlated + one Poisson group."""
    config = config or default_config()
    outdir = Path(outdir) / "experiment1_ego"
    outdir.mkdir(parents=True, exist_ok=True)

    exc_trains, inh_trains = generate_input_spike_trains(config, seed=seed)
    network = build_ego_network(config, exc_trains, inh_trains)
    result = VectorizedSNNSimulator(config, network).run()

    plot_firing_rate(
        result, outdir / "firing_rate.png", title="Experiment 1: read-out neuron"
    )
    plot_stdp_correlated_weights(result, outdir / "stdp_correlated_weights.png")

    w = result.weight_history
    n_exc = config.num_exc_syn
    half = n_exc // 2
    summary = {
        "experiment": "ego_neuron_with_correlated_inputs",
        "seed": seed,
        "config": {
            "t_0": config.t_0,
            "t_max": config.t_max,
            "time_step_sim": config.time_step_sim,
            "num_exc_syn": n_exc,
            "num_inh_syn": config.num_inh_syn,
            "firing_rate_e_hz": config.firing_rate_e,
            "firing_rate_i_hz": config.firing_rate_i,
            "c1": config.correlation.c1,
            "c2": config.correlation.c2,
        },
        "elapsed_s": result.elapsed_s,
        "total_spikes_readout": int(result.total_spikes[0]),
        "mean_firing_rate_hz": float(result.mean_firing_rate_hz[0]),
        "initial_mean_weight_group1": float(w[0, :half].mean()),
        "initial_mean_weight_group2": float(w[0, half:n_exc].mean()),
        "final_mean_weight_group1": float(w[-1, :half].mean()),
        "final_mean_weight_group2": float(w[-1, half:n_exc].mean()),
        "final_max_weight": float(w[-1, :n_exc].max()),
    }
    _save_summary(outdir / "summary.json", summary)
    return result


def run_experiment_2(
    config: SimulationConfig | None = None,
    seed: int = 0,
    outdir: str | Path = "results",
) -> SimulationResult:
    """Random recurrent network of LIF neurons with STDP synapses."""
    config = config or default_config()
    outdir = Path(outdir) / "experiment2_network"
    outdir.mkdir(parents=True, exist_ok=True)

    exc_trains, inh_trains = generate_input_spike_trains(config, seed=seed)
    network = build_random_network(config, exc_trains, inh_trains, seed=seed + 1)
    result = VectorizedSNNSimulator(config, network).run()

    plot_firing_rate(
        result, outdir / "firing_rate.png", title="Experiment 2: hidden neurons"
    )
    plot_stdp_all_weights(result, outdir / "stdp_all_weights.png")
    try:
        plot_network_topology(network, outdir / "network_topology.png")
    except Exception:  # pragma: no cover - drawing is optional
        pass

    summary = {
        "experiment": "random_recurrent_network",
        "seed": seed,
        "config": {
            "n_hidden": config.n_hidden,
            "n_hidden_syns": config.n_hidden_syns,
            "n_synapses_effective": int(network.n_synapses),
            "t_max": config.t_max,
            "time_step_sim": config.time_step_sim,
        },
        "elapsed_s": result.elapsed_s,
        "total_spikes_per_hidden": result.total_spikes.tolist(),
        "mean_firing_rate_hz": result.mean_firing_rate_hz.tolist(),
        "mean_weight_initial": float(result.weight_history[0].mean()),
        "mean_weight_final": float(result.weight_history[-1].mean()),
        "n_excitatory_synapses": int(result.is_excitatory.sum()),
    }
    _save_summary(outdir / "summary.json", summary)
    return result
