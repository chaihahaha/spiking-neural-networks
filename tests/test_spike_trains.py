# -*- coding: utf-8 -*-
import numpy as np
import pytest

from snn.config import default_config
from snn.spike_trains import (
    correlated_spike_trains,
    generate_input_spike_trains,
    poisson_spike_trains,
    trains_to_raster,
)


def test_poisson_rate_and_bounds():
    config = default_config()
    rng = np.random.default_rng(0)
    trains = poisson_spike_trains(
        rate_hz=10.0,
        n_trains=200,
        t_0=config.t_0,
        t_max=config.t_max,
        dt=config.time_step_sim,
        rng=rng,
    )
    counts = np.array([len(tr) for tr in trains])
    # expected rate ~ 10 Hz * 30 s = 300 spikes per train
    assert abs(counts.mean() - 300.0) < 20.0
    for tr in trains:
        assert np.all(np.diff(tr) > 0)
        assert tr.min() >= config.t_0
        assert tr.max() < config.t_max


def test_correlated_trains_are_correlated_and_reproducible():
    config = default_config()
    rng_a = np.random.default_rng(123)
    rng_b = np.random.default_rng(123)
    group_high = correlated_spike_trains(
        0.8, 8, 3.0, config.t_0, config.t_max, config.time_step_sim, rng_a
    )
    group_high_b = correlated_spike_trains(
        0.8, 8, 3.0, config.t_0, config.t_max, config.time_step_sim, rng_b
    )
    for a, b in zip(group_high, group_high_b):
        np.testing.assert_array_equal(a, b)

    n_steps = config.n_steps
    raster = trains_to_raster(group_high, n_steps, config.t_0, config.time_step_sim)
    # copy probability 0.8 should yield strong coincidence between source and copies
    overlap = raster[0] & raster[1]
    assert overlap.sum() > 0.5 * raster[1].sum()

    # marginal firing rates must stay close to the target (3 Hz -> ~90 spikes)
    mean_spikes = raster.sum(axis=1).mean()
    assert 60 < mean_spikes < 120


def test_generate_input_population_shapes():
    config = default_config()
    exc, inh = generate_input_spike_trains(config, seed=0)
    exc2, inh2 = generate_input_spike_trains(config, seed=0)
    assert len(exc) == config.num_exc_syn
    assert len(inh) == config.num_inh_syn
    for a, b in zip(exc + inh, exc2 + inh2):
        np.testing.assert_array_equal(a, b)
    # different seeds must give different spike trains
    exc3, _ = generate_input_spike_trains(config, seed=1)
    assert not np.array_equal(exc[0], exc3[0])


def test_empty_spike_trains_are_valid():
    """Empty trains must not crash (the legacy InputNeuron raised IndexError)."""
    config = default_config().replace(t_max=100.0)
    exc = [np.empty(0) for _ in range(config.num_exc_syn)]
    inh = [np.empty(0) for _ in range(config.num_inh_syn)]
    from snn.simulator import VectorizedSNNSimulator
    from snn.topology import build_ego_network

    net = build_ego_network(config, exc, inh)
    res = VectorizedSNNSimulator(config, net).run()
    assert res.spike_raster.shape == (config.n_steps, 1)
    assert np.all(np.isfinite(res.weight_history))
    assert res.weight_history.shape == (config.n_steps + 1, net.n_synapses)
