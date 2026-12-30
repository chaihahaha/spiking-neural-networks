# -*- coding: utf-8 -*-
"""Headless plotting helpers (Agg backend, files only, no ``plt.show``)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .simulator import SimulationResult  # noqa: E402


def _weight_time_axis(result: SimulationResult) -> np.ndarray:
    """Time axis for ``weight_history`` rows (includes the t = t_0 initial row)."""
    return np.concatenate([[result.config.t_0], result.time_ticks])


def plot_firing_rate(
    result: SimulationResult, path: str | Path, title: str | None = None
) -> Path:
    """Spike count per bin for every output neuron."""
    path = Path(path)
    bins = result.firing_rate_bins
    t_edges = result.config.t_0 + np.arange(bins.shape[0]) * result.bin_ms / 1000.0

    fig, ax = plt.subplots(figsize=(7, 4))
    if bins.shape[1] == 1:
        ax.plot(t_edges, bins[:, 0], marker="o", ms=3, lw=1.2)
    else:
        for j in range(bins.shape[1]):
            ax.plot(t_edges, bins[:, j], lw=1.0, alpha=0.7, label=f"neuron {j}")
        ax.legend(fontsize=7, ncol=2, frameon=False)
    ax.set_xlabel(f"Time (s), bin = {result.bin_ms:.0f} ms")
    ax.set_ylabel("Spikes per bin")
    if title:
        ax.set_title(title)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_stdp_correlated_weights(
    result: SimulationResult,
    path: str | Path,
    group_size: int | None = None,
) -> Path:
    """Experiment 1 weight evolution: correlated group means + individuals."""
    if result.weight_history is None:
        raise ValueError("weight_history was not recorded")
    config = result.config
    n_exc = config.num_exc_syn
    if group_size is None:
        group_size = n_exc // 2

    t = _weight_time_axis(result)
    w_exc = result.weight_history[:, :n_exc]

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(
        t,
        w_exc[:, :group_size],
        lw=0.5,
        color="m",
        alpha=0.35,
        label=f"Corr: {config.correlation.c1} (individual)",
    )
    ax.plot(
        t,
        w_exc[:, group_size:],
        lw=0.5,
        color="g",
        alpha=0.35,
        label=f"Corr: {config.correlation.c2} (individual)",
    )
    ax.plot(
        t,
        w_exc[:, :group_size].mean(axis=1),
        lw=3,
        color="m",
        label=f"Corr: {config.correlation.c1} (mean)",
    )
    ax.plot(
        t,
        w_exc[:, group_size:].mean(axis=1),
        lw=3,
        color="g",
        label=f"Corr: {config.correlation.c2} (mean)",
    )
    ax.set_xticks([config.t_0, config.t_0 + config.t_max * 0.5, config.t_max])
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Syn. Weight")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_stdp_all_weights(result: SimulationResult, path: str | Path) -> Path:
    """Experiment 2 weight evolution for every synapse."""
    if result.weight_history is None:
        raise ValueError("weight_history was not recorded")
    config = result.config
    t = _weight_time_axis(result)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(t, result.weight_history, lw=0.7, alpha=0.8)
    ax.set_xticks([config.t_0, config.t_0 + config.t_max * 0.5, config.t_max])
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Syn. Weight")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_network_topology(network, path: str | Path) -> Path:
    """Draw the input/hidden connectivity graph of a :class:`NetworkSpec`."""
    import networkx as nx

    path = Path(path)
    G = nx.DiGraph()
    for i in range(network.n_input):
        G.add_node(i, input=True)
    for j in range(network.n_outputs):
        G.add_node(network.n_input + j, input=False)
    for s in range(network.n_synapses):
        pre = int(network.pre_idx[s])
        post = network.n_input + int(network.post_idx[s])
        G.add_edge(pre, post)

    fig, ax = plt.subplots(figsize=(7, 6))
    pos = nx.spring_layout(G, seed=0)
    colors = ["r" if G.nodes[n]["input"] else "k" for n in G.nodes]
    nx.draw_networkx(
        G,
        pos=pos,
        ax=ax,
        arrows=True,
        node_color=colors,
        node_size=60,
        with_labels=False,
        arrowsize=8,
        width=0.6,
    )
    ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
