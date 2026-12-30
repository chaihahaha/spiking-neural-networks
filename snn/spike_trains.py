# -*- coding: utf-8 -*-
"""Poisson and correlated-Poisson spike train generation.

Clean re-implementation of ``legacy/Poisson_Spike_Trains.py`` and
``legacy/Correlated_Spike_Trains.py``.  Differences to the legacy code:

* an explicit ``numpy.random.Generator`` is accepted so results are
  reproducible (the legacy code called ``np.random.seed()`` without an
  argument, i.e. re-seeded from OS entropy on every call);
* the number of trains per group is a parameter instead of being silently
  derived from ``num_exc_syn`` (the legacy inhibitory generator created
  20 trains although only 10 were used);
* empty spike trains are allowed (the legacy ``InputNeuron`` crashed on them).

Spike times are expressed in milliseconds, sampled on the simulation grid
``t_0 + k * dt``.
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np

from .config import SimulationConfig


def _bernoulli_spike_times(
    rate_hz: float, t_0: float, t_max: float, dt: float, rng: np.random.Generator
) -> np.ndarray:
    """One stationary Poisson train discretised on the simulation grid."""
    n_samples = int(round((t_max - t_0) / dt))
    p_spike = rate_hz * dt / 1000.0
    mask = rng.random(n_samples) < p_spike
    return t_0 + np.flatnonzero(mask) * dt


def poisson_spike_trains(
    rate_hz: float,
    n_trains: int,
    t_0: float,
    t_max: float,
    dt: float,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Generate stationary Poisson spike trains with rate ``rate_hz``."""
    return [_bernoulli_spike_times(rate_hz, t_0, t_max, dt, rng) for _ in range(n_trains)]


def correlated_spike_trains(
    copy_prob: float,
    n_trains: int,
    rate_hz: float,
    t_0: float,
    t_max: float,
    dt: float,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """Group of Poisson trains sharing a fraction of their spikes.

    The first train of the group is a "source" Poisson train.  Every other
    train copies each source spike independently with probability
    ``copy_prob`` and is padded with independent Poisson "noise" spikes so
    that its marginal rate stays at ``rate_hz``.  This mirrors the
    Romain-Brette-style copying scheme used by the legacy code where
    ``copy_prob = sqrt(correlation)``.
    """
    source = _bernoulli_spike_times(rate_hz, t_0, t_max, dt, rng)
    trains: List[np.ndarray] = [source]

    duration_s = (t_max - t_0) / 1000.0
    source_rate_hz = len(source) / duration_s if duration_s > 0 else 0.0
    noise_rate_hz = max(rate_hz - source_rate_hz * copy_prob, 0.0)

    for _ in range(n_trains - 1):
        if len(source) > 0:
            keep = rng.random(len(source)) < copy_prob
            copied = source[keep]
        else:
            copied = np.empty(0)
        noise = _bernoulli_spike_times(noise_rate_hz, t_0, t_max, dt, rng)
        trains.append(np.unique(np.concatenate([copied, noise])))

    return trains


def generate_input_spike_trains(
    config: SimulationConfig, seed: int | None = None
) -> tuple[List[np.ndarray], List[np.ndarray]]:
    """Create the full excitatory and inhibitory input populations.

    Excitatory inputs are split into two correlated groups (``c1`` and
    ``c2``); inhibitory inputs are independent Poisson trains.
    """
    rng = np.random.default_rng(seed)
    t_0, t_max, dt = config.t_0, config.t_max, config.time_step_sim
    corr = config.correlation

    n_e_group = config.num_exc_syn // 2
    exc_group1 = correlated_spike_trains(
        np.sqrt(corr.c1),
        config.num_exc_syn - n_e_group,
        config.firing_rate_e,
        t_0,
        t_max,
        dt,
        rng,
    )
    exc_group2 = correlated_spike_trains(
        np.sqrt(corr.c2),
        n_e_group,
        config.firing_rate_e,
        t_0,
        t_max,
        dt,
        rng,
    )
    exc_trains = exc_group1 + exc_group2

    inh_trains = poisson_spike_trains(
        config.firing_rate_i,
        config.num_inh_syn,
        t_0,
        t_max,
        dt,
        rng,
    )
    return exc_trains, inh_trains


def trains_to_raster(
    trains: Sequence[np.ndarray], n_steps: int, t_0: float, dt: float
) -> np.ndarray:
    """Dense ``(n_trains, n_steps)`` boolean spike raster on the sim grid."""
    raster = np.zeros((len(trains), n_steps), dtype=bool)
    for i, train in enumerate(trains):
        idx = np.round((np.asarray(train) - t_0) / dt).astype(int)
        idx = idx[(idx >= 0) & (idx < n_steps)]
        raster[i, idx] = True
    return raster
