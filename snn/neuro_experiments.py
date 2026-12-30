# -*- coding: utf-8 -*-
"""Reproducible demonstrations of biophysical and local-learning SNN mechanisms.

Each experiment maps onto a lesson of the INCF course *Computational Modeling
of Neuronal Plasticity* (Kleberg & Triesch) and/or onto a post-course
development in the neuroscience literature (see ``docs/neuro_plasticity.md``
for the full review and references).

Run all experiments::

    python -m snn.neuro_experiments

Run a subset::

    python -m snn.neuro_experiments --only triplet calcium

Outputs are written to ``results/neuro/`` by default: one PNG figure per
experiment plus ``summary.json`` with the numerical results.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .biophys import BioNeuronParams, BioSynapseParams, BiophysicalSNN  # noqa: E402
from .plasticity import (  # noqa: E402
    BTSPRule,
    BurstDependentPlasticity,
    CalciumPlasticity,
    IntrinsicPlasticity,
    PairwiseSTDP,
    StepContext,
    SynapticScaling,
    ThreeFactorRule,
    TripletSTDP,
    run_protocol,
)

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "results" / "neuro"

# Color-blind friendly palette (Okabe-Ito).
BLUE = "#0072B2"
ORANGE = "#E69F00"
GREEN = "#009E73"
RED = "#D55E00"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
GREY = "#555555"


def _style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 160,
            "font.size": 9.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "legend.frameon": False,
        }
    )


# ----------------------------------------------------------------------
# Small shared helpers
# ----------------------------------------------------------------------
def _pairing_times(
    freq_hz: float,
    dt_pair_ms: float = 10.0,
    n_pairs: int = 60,
    t_start: float = 100.0,
) -> tuple[list[float], list[float], float]:
    """Paired pre/post spike times (post = pre + dt_pair) at ``freq_hz``."""
    period = 1000.0 / float(freq_hz)
    pre = [t_start + k * period for k in range(n_pairs)]
    post = [t + dt_pair_ms for t in pre]
    t_max = t_start + n_pairs * period + 200.0
    return pre, post, t_max


def _event_bool(times: list[float], n_steps: int, dt: float) -> np.ndarray:
    vec = np.zeros(n_steps, dtype=bool)
    if times:
        idx = np.rint(np.asarray(times, dtype=np.float64) / dt).astype(int)
        idx = idx[(idx >= 0) & (idx < n_steps)]
        vec[idx] = True
    return vec


def _calcium_trace(
    pre_times: list[float],
    post_times: list[float],
    t_max: float,
    dt: float = 1.0,
    c_pre: float = 1.0,
    c_post: float = 0.2758,
    tau_ca: float = 48.8,
) -> tuple[np.ndarray, np.ndarray]:
    """Calcium concentration trace using the exact recurrence of the rule."""
    n_steps = int(round(t_max / dt))
    pre = _event_bool(pre_times, n_steps, dt)
    post = _event_bool(post_times, n_steps, dt)
    decay = float(np.exp(-dt / tau_ca))
    ca_pre = 0.0
    ca_post = 0.0
    out = np.empty(n_steps, dtype=np.float64)
    for k in range(n_steps):
        ca_pre *= decay
        ca_post *= decay
        if pre[k]:
            ca_pre += c_pre
        if post[k]:
            ca_post += c_post
        out[k] = ca_pre + ca_post
    return np.arange(n_steps, dtype=np.float64) * dt, out


def _slow_calcium_trace(
    pre_times: list[float],
    post_times: list[float],
    t_max: float,
    dt: float = 1.0,
    slow_tau_ms: float = 70000.0,
    **calcium_kw,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(times, c, c_star)`` with dc*/dt = -c*/tau* + c(t)."""
    t, c = _calcium_trace(pre_times, post_times, t_max, dt=dt, **calcium_kw)
    decay = float(np.exp(-dt / slow_tau_ms))
    c_star = np.empty_like(c)
    s = 0.0
    for k in range(c.size):
        s *= decay
        s += c[k] * dt
        c_star[k] = s
    return t, c, c_star


def _epsp_pair(
    synapse: BioSynapseParams,
    delta_ms: float,
    weight: float = 0.05,
    t1: float = 20.0,
    dt: float = 1.0,
) -> tuple[float, float, float]:
    """Paired-pulse EPSP amplitudes (with control subtraction).

    A control run with only the first spike is subtracted so that the tail of
    the first EPSP does not contaminate the second peak.
    """
    t2 = t1 + delta_ms
    t_max = t2 + 300.0
    n_steps = int(round(t_max / dt))
    idx1 = int(round(t1 / dt))
    idx2 = int(round(t2 / dt))

    both = np.zeros((n_steps, 1), dtype=bool)
    both[idx1, 0] = True
    both[idx2, 0] = True
    only = np.zeros((n_steps, 1), dtype=bool)
    only[idx1, 0] = True

    sim_both = BiophysicalSNN(
        1, 1, weights=np.array([[weight]]), synapse=synapse, dt=dt
    )
    res_both = sim_both.run(both, record_weights=False, record_voltage=True)
    sim_only = BiophysicalSNN(
        1, 1, weights=np.array([[weight]]), synapse=synapse, dt=dt
    )
    res_only = sim_only.run(only, record_weights=False, record_voltage=True)

    v_both = res_both.voltage_history[:, 0] - (-60.0)
    v_only = res_only.voltage_history[:, 0] - (-60.0)
    epsp1 = float(v_both[idx1 + 1 : idx2 + 1].max() - v_both[idx1])
    diff = v_both[idx2 + 1 :] - v_only[idx2 + 1 :]
    epsp2 = float(diff.max())
    ratio = epsp2 / epsp1 if epsp1 > 0 else float("nan")
    return epsp1, epsp2, ratio


def _stp_train_voltage(
    synapse: BioSynapseParams,
    spike_times_ms: list[float],
    weight: float = 0.05,
    t_max: float = 500.0,
    dt: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    n_steps = int(round(t_max / dt))
    pre = np.zeros((n_steps, 1), dtype=bool)
    for t in spike_times_ms:
        pre[int(round(t / dt)), 0] = True
    sim = BiophysicalSNN(
        1, 1, weights=np.array([[weight]]), synapse=synapse, dt=dt
    )
    res = sim.run(pre, record_weights=False, record_voltage=True)
    return res.time_ms, res.voltage_history[:, 0]


# ----------------------------------------------------------------------
# 1. Pairwise vs triplet STDP: pairing-frequency dependence
# ----------------------------------------------------------------------
def exp_triplet_vs_pairwise(out_dir: Path) -> dict:
    """Sjöström et al. (2001) pairing protocol: pair vs triplet rule."""
    freqs = [1.0, 5.0, 10.0, 20.0, 40.0, 50.0]
    n_pairs = 60
    w0 = 0.5
    traj_freqs = {1.0, 10.0, 40.0}

    pair_rule = PairwiseSTDP(w_bounds=None)
    trip_rule = TripletSTDP(w_bounds=None)
    pair_dw: list[float] = []
    trip_dw: list[float] = []
    trip_traj: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    pair_traj: dict[float, tuple[np.ndarray, np.ndarray]] = {}

    for f in freqs:
        pre, post, t_max = _pairing_times(f, dt_pair_ms=10.0, n_pairs=n_pairs)
        t, h = run_protocol(pair_rule, pre, post, t_max, dt=1.0, w0=w0)
        pair_dw.append(float(h[-1] - w0))
        if f in traj_freqs:
            pair_traj[f] = (t / 1000.0, h - w0)
        t, h = run_protocol(trip_rule, pre, post, t_max, dt=1.0, w0=w0)
        trip_dw.append(float(h[-1] - w0))
        if f in traj_freqs:
            # sample the weight right after each pair's postsynaptic spike
            idx = np.array(
                [int(round((t_pre + 10.0) / 1.0)) + 1 for t_pre in pre], dtype=int
            )
            idx = idx[idx < h.size]
            trip_traj[f] = (
                np.arange(1, idx.size + 1, dtype=np.float64),
                h[idx] - w0,
            )

    # Visual cortex experimental data, Table 1 of Pfister & Gerstner (2006)
    # (originally Sjöström et al. 2001), Delta t = +10 ms.
    exp_freq = np.array([0.1, 10.0, 20.0, 40.0, 50.0])
    exp_dw = np.array([-0.04, 0.14, 0.29, 0.53, 0.56])
    exp_sem = np.array([0.05, 0.10, 0.14, 0.11, 0.26])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.semilogx(
        freqs, pair_dw, "o-", color=BLUE, label="Pairwise STDP (all-to-all)"
    )
    ax1.semilogx(
        freqs, trip_dw, "s-", color=RED, label="Triplet STDP (visual cortex fit)"
    )
    ax1.errorbar(
        exp_freq,
        exp_dw,
        yerr=exp_sem,
        fmt="ko",
        capsize=3,
        markersize=5,
        label="Sjöström et al. 2001 (visual cortex)",
    )
    ax1.axhline(0.0, color=GREY, lw=0.8)
    ax1.set_xlim(0.07, 120)
    ax1.set_xlabel("Pairing frequency (Hz)")
    ax1.set_ylabel(r"$\Delta w$ after 60 pairs ($\Delta t = +10$ ms)")
    ax1.set_title("Pairing-frequency dependence")
    ax1.legend(fontsize=8, loc="upper left")

    colors = {1.0: BLUE, 10.0: ORANGE, 40.0: RED}
    for f, (pair_idx, dw) in trip_traj.items():
        ax2.plot(pair_idx, dw, color=colors[f], lw=1.8, label=f"{f:g} Hz")
    ax2.axhline(0.0, color=GREY, lw=0.8)
    ax2.set_xlabel("Pair index")
    ax2.set_ylabel(r"Triplet rule $\Delta w$ after each pair")
    ax2.set_title("Triplet weight trajectories (60 pairs)")
    ax2.legend(loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "triplet_vs_pairwise.png")
    plt.close(fig)

    return {
        "description": (
            "Pairing protocol (pre then post, 10 ms delay, 60 pairs) at "
            "1-50 Hz comparing pairwise STDP with the Pfister & Gerstner "
            "(2006) triplet rule; experimental markers from Sjostrom et al. "
            "(2001) as tabulated by Pfister & Gerstner Table 1."
        ),
        "frequencies_hz": freqs,
        "pairwise_delta_w": pair_dw,
        "triplet_delta_w": trip_dw,
        "experimental_frequencies_hz": exp_freq.tolist(),
        "experimental_delta_w": exp_dw.tolist(),
        "experimental_sem": exp_sem.tolist(),
    }


# ----------------------------------------------------------------------
# 2. Calcium-based plasticity: BCM-like frequency dependence
# ----------------------------------------------------------------------
def exp_calcium_bcm(out_dir: Path) -> dict:
    """Graupner & Brunel (2012) calcium model + Chindemi et al. (2022) c*."""
    freqs = [1.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0]
    dt = 1.0
    pair_start = 100.0
    duration = 2000.0
    t_max = pair_start + duration
    w0 = 0.5
    dw: list[float] = []

    for f in freqs:
        period = 1000.0 / f
        pre = list(np.arange(pair_start, t_max, period))
        post = [t + 10.0 for t in pre if t + 10.0 < t_max]
        rule = CalciumPlasticity(w_bounds=None)
        _, h = run_protocol(rule, pre, post, t_max, dt=dt, w0=w0)
        dw.append(float(h[-1] - w0))

    # Trace examples (first 600 ms) for 20 Hz (LTD regime) and 60 Hz (LTP).
    trace_data: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for f in (20.0, 60.0):
        period = 1000.0 / f
        pre = list(np.arange(pair_start, 600.0, period))
        post = [t + 10.0 for t in pre if t + 10.0 < 600.0]
        t_ca, c = _calcium_trace(pre, post, t_max=600.0, dt=dt)
        trace_data[f] = (t_ca, c)

    # Slow calcium integrator (Chindemi et al. 2022): thresholds rescaled for
    # the c* units (see CalciumPlasticity docstring).
    slow_tau = 70000.0
    theta_d_slow = 1500.0
    theta_p_slow = 5000.0
    slow_freqs = [5.0, 20.0, 60.0]
    slow_dw: list[float] = []
    slow_cstar_end: list[float] = []
    slow_traces: dict[float, tuple[np.ndarray, np.ndarray]] = {}
    for f in slow_freqs:
        period = 1000.0 / f
        pre = list(np.arange(pair_start, t_max, period))
        post = [t + 10.0 for t in pre if t + 10.0 < t_max]
        rule = CalciumPlasticity(
            w_bounds=None,
            slow_tau_ms=slow_tau,
            theta_d=theta_d_slow,
            theta_p=theta_p_slow,
        )
        _, h = run_protocol(rule, pre, post, t_max, dt=dt, w0=w0)
        slow_dw.append(float(h[-1] - w0))
        t_cs, c_cs, c_star = _slow_calcium_trace(
            pre, post, t_max, dt=dt, slow_tau_ms=slow_tau
        )
        slow_cstar_end.append(float(c_star[-1]))
        slow_traces[f] = (t_cs / 1000.0, c_star)

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.3))
    ax = axes[0]
    ax.axhline(0.0, color=GREY, lw=0.8)
    ax.plot(
        freqs,
        dw,
        "o-",
        color=PURPLE,
        lw=1.8,
        label=r"$\Delta w$ (2 s pairing)",
    )
    ax.set_xscale("log")
    ax.set_xlabel("Pairing frequency (Hz)")
    ax.set_ylabel(r"$\Delta w$")
    ax.set_title("Calcium-based BCM-like plasticity")
    ax.legend(loc="upper left", fontsize=8)
    ax.text(0.03, 0.06, "LTD", transform=ax.transAxes, color=RED, fontsize=9)
    ax.text(0.80, 0.90, "LTP", transform=ax.transAxes, color=GREEN, fontsize=9)

    ax = axes[1]
    for f, col in ((20.0, BLUE), (60.0, RED)):
        t_ca, c = trace_data[f]
        ax.plot(t_ca / 1000.0, c, color=col, lw=1.6, label=f"{f:g} Hz")
    ax.axhline(3.0, color=GREEN, ls="--", lw=1.1, label=r"$\theta_p = 3.0$")
    ax.axhline(1.2, color=RED, ls="--", lw=1.1, label=r"$\theta_d = 1.2$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Calcium c(t)")
    ax.set_title("Calcium transients and thresholds")
    ax.set_ylim(0.0, 5.3)
    ax.legend(fontsize=7.5, loc="upper left")

    ax = axes[2]
    for f, col in zip(slow_freqs, (BLUE, ORANGE, RED)):
        t_s, c_star = slow_traces[f]
        ax.plot(t_s, c_star, color=col, lw=1.6, label=f"{f:g} Hz")
    ax.axhline(theta_p_slow, color=GREEN, ls="--", lw=1.1, label=r"$\theta_p^*$")
    ax.axhline(theta_d_slow, color=RED, ls="--", lw=1.1, label=r"$\theta_d^*$")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(r"Slow calcium integrator $c^*(t)$")
    ax.set_title("Slow integrator (Chindemi et al. 2022)")
    ax.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "calcium_bcm.png")
    plt.close(fig)

    return {
        "description": (
            "Graupner & Brunel (2012) calcium-controlled plasticity (parameter "
            "set of Luboeinski & Tetzlaff 2021, Table 2) under 2 s of pairing "
            "at 1-80 Hz, with calcium traces and the optional slow calcium "
            "integrator c* of Chindemi et al. (2022)."
        ),
        "frequencies_hz": freqs,
        "delta_w": dw,
        "slow_integrator": {
            "tau_ms": slow_tau,
            "theta_d": theta_d_slow,
            "theta_p": theta_p_slow,
            "frequencies_hz": slow_freqs,
            "c_star_end": slow_cstar_end,
            "delta_w": slow_dw,
        },
    }


# ----------------------------------------------------------------------
# 3. BTSP: behavioral-timescale plasticity window and place field
# ----------------------------------------------------------------------
def exp_btsp(out_dir: Path) -> dict:
    """BTSP window scan and one-shot place field (Bittner 2017; Wu & Maass 2025)."""
    dt_sweep = 5.0
    deltas = np.arange(-6000.0, 4250.0, 250.0)
    plateau_t = 7000.0
    t_max_sweep = 11200.0

    ltp_curve: list[float] = []
    ltd_curve: list[float] = []
    for d in deltas:
        rule_lo = BTSPRule(p_flip=1.0, seed=0)
        _, h_lo = run_protocol(
            rule_lo,
            [plateau_t + float(d)],
            [],
            t_max_sweep,
            dt=dt_sweep,
            w0=0.0,
            plateau_times=[plateau_t],
        )
        ltp_curve.append(float(h_lo[-1]))
        rule_hi = BTSPRule(p_flip=1.0, seed=0)
        _, h_hi = run_protocol(
            rule_hi,
            [plateau_t + float(d)],
            [],
            t_max_sweep,
            dt=dt_sweep,
            w0=1.0,
            plateau_times=[plateau_t],
        )
        ltd_curve.append(float(h_hi[-1] - 1.0))

    # Place field: 40 place cells on a circular track, 2 laps of 20 s, one
    # plateau on lap 2 at position pi (t = 30 s).
    lap_s = 20.0
    n_laps = 2
    n_pre = 40
    sigma = 0.2
    peak_hz = 15.0
    t_plat = 30.0
    T = int(round(lap_s * n_laps * 1000.0))
    centers = np.linspace(0.0, 2.0 * np.pi, n_pre, endpoint=False)
    rng = np.random.default_rng(3)
    t_s = np.arange(T, dtype=np.float64) / 1000.0
    pos = (t_s / lap_s) * (2.0 * np.pi)
    pre = np.zeros((T, n_pre), dtype=bool)
    for j, c in enumerate(centers):
        tuning = np.exp((np.cos(pos - c) - 1.0) / (2.0 * sigma**2))
        pre[:, j] = rng.random(T) < (peak_hz * tuning) / 1000.0
    plateau = np.zeros((T, 1), dtype=bool)
    plateau[int(round(t_plat * 1000.0)), 0] = True
    rule = BTSPRule(p_flip=1.0, seed=0)
    sim = BiophysicalSNN(
        n_pre, 1, weights=np.zeros((1, n_pre)), plastic_rules=[rule], dt=1.0
    )
    res = sim.run(pre, plateau=plateau, record_voltage=False)
    w_final = res.final_weights[0]

    speed = 2.0 * np.pi / lap_s
    plateau_pos = float((t_plat / lap_s * 2.0 * np.pi) % (2.0 * np.pi))
    inner_lo = plateau_pos - 3.0 * speed
    inner_hi = plateau_pos + 2.0 * speed

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.axvspan(-6.0, -3.0, color=RED, alpha=0.08)
    ax1.axvspan(-3.0, 2.0, color=GREEN, alpha=0.10)
    ax1.axvspan(2.0, 4.0, color=RED, alpha=0.08)
    ax1.step(
        deltas / 1000.0,
        ltp_curve,
        where="mid",
        color=GREEN,
        lw=1.8,
        label="LTP: start w = 0 (flip 0 -> 1)",
    )
    ax1.step(
        deltas / 1000.0,
        ltd_curve,
        where="mid",
        color=RED,
        lw=1.8,
        label="LTD: start w = 1 (flip 1 -> 0)",
    )
    ax1.axvline(0.0, color=GREY, ls=":", lw=1.0)
    ax1.set_xlim(-6.2, 4.2)
    ax1.set_ylim(-1.15, 1.15)
    ax1.set_xlabel(r"Presynaptic spike time relative to plateau onset (s)")
    ax1.set_ylabel(r"$\Delta w$ (single plateau)")
    ax1.set_title("BTSP temporal window (binary rule)")
    ax1.legend(fontsize=7.5, loc="lower left")

    bar_width = (2.0 * np.pi / n_pre) * 0.8
    ax2.axvspan(inner_lo, inner_hi, color=GREEN, alpha=0.10, label="LTP window")
    ax2.bar(centers, w_final, width=bar_width, color=BLUE, alpha=0.85)
    ax2.axvline(plateau_pos, color=RED, ls="--", lw=1.2, label="Plateau position")
    ax2.set_xlim(0.0, 2.0 * np.pi)
    ax2.set_ylim(0.0, 1.25)
    ax2.set_xlabel("Preferred position on circular track (rad)")
    ax2.set_ylabel("Final synaptic weight")
    ax2.set_title("One-shot place field induced by a single plateau")
    ax2.legend(fontsize=7.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "btsp.png")
    plt.close(fig)

    return {
        "description": (
            "BTSP binary rule of Wu & Maass (2025): single-plateau temporal "
            "window scan (inner [-3, +2] s LTP, outer [-6, +4] s LTD) and a "
            "one-shot place field formed in a 40-cell circular place-cell "
            "population (2 laps x 20 s, plateau on lap 2 at position pi)."
        ),
        "sweep_deltas_ms": deltas.tolist(),
        "ltp_curve_from_low": ltp_curve,
        "ltd_curve_from_high": ltd_curve,
        "place_field": {
            "centers_rad": centers.tolist(),
            "final_weights": w_final.tolist(),
            "plateau_position_rad": plateau_pos,
            "inner_window_rad": [inner_lo, inner_hi],
            "n_high": int((w_final > 0.5).sum()),
            "high_centers_rad": centers[w_final > 0.5].tolist(),
        },
    }


# ----------------------------------------------------------------------
# 4. Three-factor rule: delayed reward credit assignment
# ----------------------------------------------------------------------
def _run_three_factor_two_cue(
    reward_mode: str,
    n_trials: int = 10,
    trial_ms: float = 2500.0,
    eta: float = 0.02,
    tau_e: float = 600.0,
    reward_delay: float = 600.0,
    reward_pulse: float = 60.0,
    dt: float = 1.0,
    w0: float = 0.5,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Two input cues -> one output; reward (+1) for cue A, punishment (-1)
    for cue B, delivered ``reward_delay`` ms after the post spike."""
    n_steps = int(round(n_trials * trial_ms / dt))
    pre = np.zeros((n_steps, 2), dtype=bool)
    post = np.zeros((n_steps, 1), dtype=bool)
    mod = np.zeros(n_steps, dtype=np.float64)
    for k in range(n_trials):
        t_cue = 500.0 + k * trial_ms
        cue = k % 2  # 0 = A (rewarded), 1 = B (punished)
        pre[int(round(t_cue / dt)), cue] = True
        post[int(round((t_cue + 10.0) / dt)), 0] = True
        if reward_mode == "reward_punish":
            sign = 1.0 if cue == 0 else -1.0
            a = int(round((t_cue + reward_delay) / dt))
            b = int(round((t_cue + reward_delay + reward_pulse) / dt))
            mod[a:b] = sign

    rule = ThreeFactorRule(tau_e=tau_e, eta=eta, w_bounds=(0.0, 1.0))
    rule.reset(1, 2)
    weights = np.array([[w0, w0]], dtype=np.float64)
    w_hist = np.empty((n_steps + 1, 2), dtype=np.float64)
    e_hist = np.empty((n_steps + 1, 2), dtype=np.float64)
    w_hist[0] = weights[0]
    e_hist[0] = rule.eligibility[0].copy()
    for k in range(n_steps):
        neu = float(mod[k]) if reward_mode == "reward_punish" else 0.0
        ctx = StepContext(
            t=k * dt,
            dt=dt,
            pre_spike=pre[k],
            post_spike=post[k],
            neuromodulator=neu,
            weights=weights,
        )
        delta = rule.step(ctx)
        rule.apply(weights, delta)
        w_hist[k + 1] = weights[0]
        e_hist[k + 1] = rule.eligibility[0]
    times_s = np.arange(n_steps + 1, dtype=np.float64) * dt / 1000.0
    return times_s, w_hist, e_hist, mod


def exp_three_factor(out_dir: Path) -> dict:
    """Eligibility trace + delayed neuromodulator (Frémaux & Gerstner 2016)."""
    eta = 0.02
    w0 = 0.5
    times_rp, w_rp, e_rp, mod_rp = _run_three_factor_two_cue(
        "reward_punish", eta=eta, w0=w0
    )
    times_no, w_no, e_no, _ = _run_three_factor_two_cue("none", eta=eta, w0=w0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.plot(
        times_rp,
        w_rp[:, 0],
        color=GREEN,
        lw=1.8,
        label="Cue A (reward +1 at +600 ms)",
    )
    ax1.plot(
        times_rp,
        w_rp[:, 1],
        color=RED,
        lw=1.8,
        label="Cue B (punishment -1 at +600 ms)",
    )
    ax1.plot(
        times_no,
        w_no[:, 0],
        color=GREY,
        ls="--",
        lw=1.2,
        label="No neuromodulator (cue A)",
    )
    ax1.plot(times_no, w_no[:, 1], color=GREY, ls=":", lw=1.2)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Synaptic weight")
    ax1.set_title("Delayed reward/punishment via eligibility traces")
    ax1.legend(fontsize=7.5, loc="upper left")

    zoom = times_rp <= 5.5
    ax2.plot(
        times_rp[zoom],
        e_rp[zoom, 0],
        color=GREEN,
        lw=1.6,
        label="Eligibility e (cue A)",
    )
    ax2.plot(
        times_rp[zoom],
        e_rp[zoom, 1],
        color=RED,
        lw=1.6,
        label="Eligibility e (cue B)",
    )
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel("Eligibility trace (a.u.)")
    ax2.set_title("Eligibility trace decay and delayed teaching signal")
    ax2.legend(fontsize=7.5, loc="upper right")
    ax2_mod = ax2.twinx()
    ax2_mod.plot(
        times_rp[zoom],
        mod_rp[: int(zoom.sum())],
        color=GREY,
        lw=1.0,
        alpha=0.7,
    )
    ax2_mod.set_ylabel("Neuromodulator M(t)", color=GREY)
    ax2_mod.set_ylim(-1.4, 1.4)
    ax2_mod.tick_params(axis="y", colors=GREY)
    ax2_mod.spines["right"].set_visible(True)

    fig.tight_layout()
    fig.savefig(out_dir / "three_factor.png")
    plt.close(fig)

    return {
        "description": (
            "Two-cue three-factor protocol: an output neuron fires 10 ms after "
            "each cue (A or B); a delayed teaching signal arrives 600 ms later "
            "(+1 for A, -1 for B). Only the eligibility trace at the time of "
            "the teaching signal changes the weight. Control: M = 0."
        ),
        "eta": eta,
        "tau_e_ms": 600.0,
        "reward_delay_ms": 600.0,
        "n_trials": 10,
        "delta_w_A": float(w_rp[-1, 0] - w0),
        "delta_w_B": float(w_rp[-1, 1] - w0),
        "delta_w_no_modulator": [float(w_no[-1, 0] - w0), float(w_no[-1, 1] - w0)],
        "max_eligibility": float(e_rp.max()),
    }


# ----------------------------------------------------------------------
# 5. Burst-dependent plasticity (Payeur et al. 2021)
# ----------------------------------------------------------------------
def _run_bdsp_protocol(
    burst_trials: int,
    iso_trials: int,
    teaching: float | None = 1.0,
    w0: float = 0.5,
    dt: float = 1.0,
    trial_ms: float = 100.0,
    isi_burst: float = 8.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_trials = burst_trials + iso_trials
    n_steps = int(round((100.0 + n_trials * trial_ms + 200.0) / dt))
    pre = np.zeros((n_steps, 1), dtype=bool)
    post = np.zeros((n_steps, 1), dtype=bool)
    for k in range(n_trials):
        t_pre = 100.0 + k * trial_ms
        pre[int(round(t_pre / dt)), 0] = True
        post[int(round((t_pre + 10.0) / dt)), 0] = True
        if k < burst_trials:
            post[int(round((t_pre + 10.0 + isi_burst) / dt)), 0] = True
    rule = BurstDependentPlasticity(w_bounds=(0.0, 1.0))
    rule.reset(1, 1)
    weights = np.array([[w0]], dtype=np.float64)
    w_hist = np.empty(n_steps + 1, dtype=np.float64)
    p_hist = np.empty(n_steps + 1, dtype=np.float64)
    w_hist[0] = w0
    p_hist[0] = 0.0
    for k in range(n_steps):
        ctx = StepContext(
            t=k * dt,
            dt=dt,
            pre_spike=pre[k],
            post_spike=post[k],
            neuromodulator=teaching,
            weights=weights,
        )
        delta = rule.step(ctx)
        rule.apply(weights, delta)
        w_hist[k + 1] = weights[0, 0]
        p_hist[k + 1] = float(rule.burst_probability[0])
    times_s = np.arange(n_steps + 1, dtype=np.float64) * dt / 1000.0
    return times_s, w_hist, p_hist


def exp_burst_dependent(out_dir: Path) -> dict:
    """Payeur et al. (2021): burst-triggered LTP gated by average bursting."""
    w0 = 0.5
    conditions = {
        "burst_only_20": _run_bdsp_protocol(20, 0, teaching=1.0, w0=w0),
        "burst10_then_isolated10": _run_bdsp_protocol(10, 10, teaching=1.0, w0=w0),
        "isolated_only_10": _run_bdsp_protocol(0, 10, teaching=1.0, w0=w0),
        "burst_no_teaching": _run_bdsp_protocol(10, 0, teaching=None, w0=w0),
    }
    labels = {
        "burst_only_20": "20 burst trials",
        "burst10_then_isolated10": "10 burst -> 10 isolated",
        "isolated_only_10": "10 isolated spikes",
        "burst_no_teaching": "10 burst, M = 0",
    }
    colors = {
        "burst_only_20": GREEN,
        "burst10_then_isolated10": ORANGE,
        "isolated_only_10": BLUE,
        "burst_no_teaching": GREY,
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    for name, (t_s, w_hist, _) in conditions.items():
        ls = "--" if name == "burst_no_teaching" else "-"
        ax1.plot(t_s, w_hist, color=colors[name], lw=1.7, ls=ls, label=labels[name])
    ax1.axvline(1.1, color=GREY, ls=":", lw=1.0)
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Synaptic weight")
    ax1.set_title("Burst-dependent plasticity (protocol)")
    ax1.legend(fontsize=7.5, loc="lower left")

    t_s, _, p_hist = conditions["burst10_then_isolated10"]
    ax2.plot(t_s, p_hist, color=ORANGE, lw=1.8, label=r"$\bar{P}_i$ burst->isolated")
    t_s2, _, p_hist2 = conditions["burst_only_20"]
    ax2.plot(t_s2, p_hist2, color=GREEN, lw=1.5, label=r"$\bar{P}_i$ burst only")
    ax2.axvline(1.1, color=GREY, ls=":", lw=1.0)
    ax2.set_ylim(-0.05, 1.08)
    ax2.set_xlabel("Time (s)")
    ax2.set_ylabel(r"Average burst probability $\bar{P}_i$")
    ax2.set_title("Homeostatic burst-probability gate")
    ax2.legend(fontsize=7.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(out_dir / "burst_dependent.png")
    plt.close(fig)

    summary = {
        "description": (
            "Payeur et al. (2021) burst-dependent plasticity: postsynaptic "
            "doublets (ISI 8 ms < 16 ms) trigger LTP, isolated spikes after a "
            "burst history trigger LTD, and the moving-average burst "
            "probability Pbar gates the net weight change."
        ),
        "w0": w0,
        "conditions": {},
    }
    for name, (_, w_hist, p_hist) in conditions.items():
        summary["conditions"][name] = {
            "final_weight": float(w_hist[-1]),
            "delta_w": float(w_hist[-1] - w0),
            "final_burst_probability": float(p_hist[-1]),
        }
    return summary


# ----------------------------------------------------------------------
# 6. Biophysical dynamics: refractoriness, adaptation, short-term plasticity
# ----------------------------------------------------------------------
def exp_biophys_dynamics(out_dir: Path) -> dict:
    """INCF lessons: refractory period, spike-frequency adaptation, STP."""
    T = 3000
    pre = np.zeros((T, 1), dtype=bool)
    pre[::10, 0] = True  # 100 Hz excitatory input train
    weight = np.array([[3.0]])

    t_refs = [0.0, 2.0, 5.0, 10.0]
    rates_tref: list[float] = []
    for t_ref in t_refs:
        sim = BiophysicalSNN(
            1, 1, weights=weight, neuron=BioNeuronParams(t_ref=t_ref)
        )
        res = sim.run(pre, record_weights=False)
        rates_tref.append(float(res.mean_firing_rate_hz[0]))

    sfa_incs = [0.0, 2.0, 4.0, 6.0]
    rates_sfa: list[float] = []
    for sfa in sfa_incs:
        sim = BiophysicalSNN(
            1,
            1,
            weights=weight,
            neuron=BioNeuronParams(sfa_inc=sfa, tau_sfa=100.0),
        )
        res = sim.run(pre, record_weights=False)
        rates_sfa.append(float(res.mean_firing_rate_hz[0]))

    fac = BioSynapseParams(
        stp_enabled=True, stp_u=0.1, stp_tau_fac=100.0, stp_tau_rec=50.0
    )
    dep = BioSynapseParams(
        stp_enabled=True, stp_u=0.5, stp_tau_fac=1.0, stp_tau_rec=800.0
    )
    deltas = [10.0, 20.0, 50.0, 100.0, 200.0]
    ppr_fac = [_epsp_pair(fac, d)[2] for d in deltas]
    ppr_dep = [_epsp_pair(dep, d)[2] for d in deltas]

    train_times = [20.0, 70.0, 120.0, 170.0, 220.0, 270.0]  # 20 Hz, 6 spikes
    t_fac, v_fac = _stp_train_voltage(fac, train_times)
    t_dep, v_dep = _stp_train_voltage(dep, train_times)

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
    ax = axes[0, 0]
    ax.plot(t_refs, rates_tref, "o-", color=BLUE, lw=1.8)
    for x, y in zip(t_refs, rates_tref):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xlabel("Refractory period t_ref (ms)")
    ax.set_ylabel("Mean firing rate (Hz)")
    ax.set_title("Absolute refractory period (100 Hz input)")
    ax.set_ylim(0, max(rates_tref) * 1.18)

    ax = axes[0, 1]
    ax.plot(sfa_incs, rates_sfa, "s-", color=ORANGE, lw=1.8)
    for x, y in zip(sfa_incs, rates_sfa):
        ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8)
    ax.set_xlabel("Threshold increment per spike sfa_inc (mV)")
    ax.set_ylabel("Mean firing rate (Hz)")
    ax.set_title("Spike-frequency adaptation (ALIF)")
    ax.set_ylim(0, max(rates_sfa) * 1.18)

    ax = axes[1, 0]
    ax.plot(t_fac, v_fac - (-60.0), color=GREEN, lw=1.5, label="Facilitating (U=0.1, tau_fac=100)")
    ax.plot(t_dep, v_dep - (-60.0), color=RED, lw=1.5, label="Depressing (U=0.5, tau_rec=800)")
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("EPSP above rest (mV)")
    ax.set_title("Tsodyks-Markram STP during a 20 Hz train")
    ax.legend(fontsize=7.5, loc="upper right")

    ax = axes[1, 1]
    ax.plot(deltas, ppr_fac, "o-", color=GREEN, lw=1.8, label="Facilitating")
    ax.plot(deltas, ppr_dep, "s-", color=RED, lw=1.8, label="Depressing")
    ax.axhline(1.0, color=GREY, ls="--", lw=0.9)
    ax.set_xscale("log")
    ax.set_xlabel("Inter-spike interval (ms)")
    ax.set_ylabel("Paired-pulse EPSP ratio (EPSP2 / EPSP1)")
    ax.set_title("Paired-pulse plasticity")
    ax.legend(fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_dir / "biophys_dynamics.png")
    plt.close(fig)

    return {
        "description": (
            "Biophysical building blocks from the INCF course: absolute "
            "refractory period, spike-frequency adaptation (ALIF), and "
            "Tsodyks-Markram short-term facilitation/depression in the "
            "conductance-based BiophysicalSNN."
        ),
        "input_rate_hz": 100.0,
        "t_ref_ms": t_refs,
        "rates_t_ref_hz": rates_tref,
        "sfa_inc_mv": sfa_incs,
        "rates_sfa_hz": rates_sfa,
        "stp_isi_ms": deltas,
        "ppr_facilitating": ppr_fac,
        "ppr_depressing": ppr_dep,
    }


# ----------------------------------------------------------------------
# 7. Homeostatic regulation: scaling + intrinsic plasticity
# ----------------------------------------------------------------------
def exp_homeostasis(out_dir: Path) -> dict:
    """Turrigiano (1998) synaptic scaling and Triesch (2005) intrinsic plasticity."""
    rng = np.random.default_rng(0)
    n_pre = 20
    T_phase = 20000  # 20 s per phase
    T = 2 * T_phase
    pre = np.zeros((T, n_pre), dtype=bool)
    pre[:T_phase] = rng.random((T_phase, n_pre)) < (8.0 / 1000.0)
    pre[T_phase:] = rng.random((T_phase, n_pre)) < (30.0 / 1000.0)
    w0 = np.full((1, n_pre), 0.12)
    target_hz = 5.0
    dt = 1.0

    conditions: dict[str, dict] = {
        "control": {},
        "synaptic_scaling": {
            "plastic_rules": [
                SynapticScaling(
                    r_target=target_hz,
                    tau_scale=15000.0,
                    tau_rate=2000.0,
                    w_bounds=(0.0, None),
                )
            ]
        },
        "intrinsic_plasticity": {
            "intrinsic_plasticity": IntrinsicPlasticity(
                r_target=target_hz, eta=5e-4, tau_rate=2000.0
            )
        },
        "scaling_plus_intrinsic": {
            "plastic_rules": [
                SynapticScaling(
                    r_target=target_hz,
                    tau_scale=15000.0,
                    tau_rate=2000.0,
                    w_bounds=(0.0, None),
                )
            ],
            "intrinsic_plasticity": IntrinsicPlasticity(
                r_target=target_hz, eta=5e-4, tau_rate=2000.0
            ),
        },
    }
    colors = {
        "control": GREY,
        "synaptic_scaling": BLUE,
        "intrinsic_plasticity": ORANGE,
        "scaling_plus_intrinsic": GREEN,
    }
    labels = {
        "control": "No homeostasis",
        "synaptic_scaling": "Synaptic scaling",
        "intrinsic_plasticity": "Intrinsic plasticity",
        "scaling_plus_intrinsic": "Scaling + intrinsic",
    }

    bin_steps = 500
    bin_s = bin_steps * dt / 1000.0
    summary: dict = {
        "description": (
            "Two-phase input-rate switch (8 Hz -> 30 Hz) to one conductance-"
            "based LIF neuron with 20 Poisson inputs: multiplicative synaptic "
            "scaling (Turrigiano 1998) and threshold homeostasis (Triesch "
            "2005) restore the target firing rate of 5 Hz."
        ),
        "target_rate_hz": target_hz,
        "n_pre": n_pre,
        "phase1_input_hz": 8.0,
        "phase2_input_hz": 30.0,
        "phase_duration_s": T_phase * dt / 1000.0,
        "conditions": {},
    }

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    time_bins = (np.arange(T // bin_steps) + 0.5) * bin_s
    for name, kwargs in conditions.items():
        sim = BiophysicalSNN(n_pre, 1, weights=w0, **kwargs)
        res = sim.run(pre)
        sp = res.spike_raster[:, 0]
        counts = sp[: T_phase].sum()
        p1 = float(counts / (T_phase * dt / 1000.0))
        p2 = float(sp[T_phase:].sum() / (T_phase * dt / 1000.0))
        last5 = sp[-5000:].sum() / 5.0
        binned = sp.reshape(-1, bin_steps).sum(axis=1) / bin_s
        ax1.plot(time_bins, binned, color=colors[name], lw=1.6, label=labels[name])
        cond_summary = {
            "phase1_rate_hz": p1,
            "phase2_rate_hz": p2,
            "phase2_last5s_rate_hz": float(last5),
            "final_mean_weight": float(res.final_weights.mean()),
        }
        ip = sim.intrinsic_plasticity
        if ip is not None and ip.theta is not None:
            cond_summary["final_theta_mv"] = float(ip.theta[0])
        summary["conditions"][name] = cond_summary

    ax1.axvline(T_phase * dt / 1000.0, color=GREY, ls="--", lw=1.0)
    ax1.axhline(target_hz, color=RED, ls=":", lw=1.2, label=f"Target {target_hz:g} Hz")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Firing rate (Hz, 0.5 s bins)")
    ax1.set_title("Homeostatic control of firing rate")
    ax1.legend(fontsize=7.5, loc="upper left")

    names = list(conditions)
    x = np.arange(len(names))
    width = 0.36
    p1_vals = [summary["conditions"][n]["phase1_rate_hz"] for n in names]
    p2_vals = [summary["conditions"][n]["phase2_rate_hz"] for n in names]
    ax2.bar(x - width / 2, p1_vals, width, color=SKY, label="Phase 1 (8 Hz input)")
    ax2.bar(x + width / 2, p2_vals, width, color=BLUE, label="Phase 2 (30 Hz input)")
    ax2.axhline(target_hz, color=RED, ls=":", lw=1.2, label="Target")
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        ["Control", "Scaling", "Intrinsic", "Both"], fontsize=8.5
    )
    ax2.set_ylabel("Mean firing rate (Hz)")
    ax2.set_title("Phase-wise firing rates")
    ax2.legend(fontsize=7.5, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "homeostasis.png")
    plt.close(fig)
    return summary


# ----------------------------------------------------------------------
# Runner
# ----------------------------------------------------------------------
ExperimentFn = Callable[[Path], dict]

EXPERIMENTS: dict[str, tuple[str, ExperimentFn]] = {
    "triplet": (
        "Pairwise vs triplet STDP pairing-frequency dependence",
        exp_triplet_vs_pairwise,
    ),
    "calcium": (
        "Calcium-based BCM-like plasticity and slow calcium integrator",
        exp_calcium_bcm,
    ),
    "btsp": ("BTSP temporal window and one-shot place field", exp_btsp),
    "three_factor": ("Three-factor eligibility trace with delayed reward", exp_three_factor),
    "burst_dependent": ("Burst-dependent plasticity (Payeur et al. 2021)", exp_burst_dependent),
    "biophys_dynamics": (
        "Refractoriness, adaptation and short-term plasticity",
        exp_biophys_dynamics,
    ),
    "homeostasis": ("Synaptic scaling and intrinsic plasticity", exp_homeostasis),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run biophysical / local-plasticity SNN demonstration experiments."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help=f"output directory (default: {DEFAULT_OUT})",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=list(EXPERIMENTS),
        default=None,
        help="run only the named experiments (default: all)",
    )
    args = parser.parse_args(argv)
    _style()
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    selected = list(EXPERIMENTS) if args.only is None else list(args.only)
    summary_path = out_dir / "summary.json"
    existing: dict = {}
    if summary_path.exists():
        try:
            existing = json.loads(summary_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}

    for name in selected:
        description, fn = EXPERIMENTS[name]
        print(f"[neuro] running {name}: {description} ...", flush=True)
        result = fn(out_dir)
        existing[name] = result
        print(f"[neuro]   done: {name}.png")

    summary_path.write_text(
        json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[neuro] summary written to {summary_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
