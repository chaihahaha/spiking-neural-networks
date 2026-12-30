# -*- coding: utf-8 -*-
"""Verify that the vectorised simulator reproduces the legacy object-oriented
simulation bit-for-bit (same trains, same topology, same update rules)."""

from __future__ import annotations

import numpy as np

from snn.config import default_config
from snn.simulator import VectorizedSNNSimulator
from snn.spike_trains import generate_input_spike_trains
from snn.topology import build_ego_network, build_random_network


def _import_legacy():
    import run_sim as legacy  # noqa: WPS433 (legacy dir is on sys.path via conftest)

    return legacy


def _legacy_ego_trajectory(config, exc_trains, inh_trains, record_weights=True):
    legacy = _import_legacy()
    t_start = config.t_0 + config.time_step_sim
    dt = config.time_step_sim
    t_max = config.t_max

    ego = legacy.Neuron(t_start)
    neurons = [ego]
    syns = []
    for i in range(config.num_exc_syn):
        pre = legacy.InputNeuron(t_start, exc_trains[i])
        neurons.append(pre)
        syns.append(
            legacy.Synapse(
                t_start,
                config.exc.weight,
                config.exc.e_syn,
                config.exc.tau_syn,
                pre,
                ego,
                "exc",
            )
        )
    for i in range(config.num_inh_syn):
        pre = legacy.InputNeuron(t_start, inh_trains[i])
        neurons.append(pre)
        syns.append(
            legacy.Synapse(
                t_start,
                config.inh.weight,
                config.inh.e_syn,
                config.inh.tau_syn,
                pre,
                ego,
                "inh",
            )
        )

    n_syn = len(syns)
    n_steps = config.n_steps
    weights = np.zeros((n_steps + 1, n_syn))
    weights[0] = [s.w_tt for s in syns]
    spike_raster = np.zeros((n_steps, 1), dtype=bool)
    tt = t_start
    k = 0
    while tt <= t_max:
        for neuron in neurons:
            neuron.tick(dt)
        for syn in syns:
            syn.tick(dt)
        weights[k + 1] = [s.w_tt for s in syns]
        spike_raster[k, 0] = ego.V_tt == config.neuron.v_reset
        k += 1
        tt += dt
    return weights, spike_raster, ego.V_tt


def _legacy_network_trajectory(config, network, record_weights=True):
    legacy = _import_legacy()
    t_start = config.t_0 + config.time_step_sim
    dt = config.time_step_sim
    t_max = config.t_max
    n_in = network.n_input
    n_h = network.n_outputs

    hidden = [legacy.Neuron(t_start) for _ in range(n_h)]
    inputs = [legacy.InputNeuron(t_start, train) for train in network.exc_trains]
    inputs += [legacy.InputNeuron(t_start, train) for train in network.inh_trains]
    all_neurons = hidden + inputs
    all_pre = inputs + hidden  # combined index: inputs first, hidden after

    syns = []
    # create in the exact order of the NetworkSpec (creation order)
    for s in range(network.n_synapses):
        pre_neuron = all_pre[int(network.pre_idx[s])]
        post_neuron = hidden[int(network.post_idx[s])]
        syn_type = "exc" if network.is_excitatory[s] else "inh"
        syn = legacy.Synapse(
            t_start,
            float(network.init_weight[s]),
            float(network.e_syn[s]),
            float(network.tau_syn[s]),
            pre_neuron,
            post_neuron,
            syn_type,
        )
        syns.append(syn)

    n_steps = config.n_steps
    weights = np.zeros((n_steps + 1, len(syns)))
    weights[0] = [s.w_tt for s in syns]
    spike_raster = np.zeros((n_steps, n_h), dtype=bool)
    tt = t_start
    k = 0
    while tt <= t_max:
        for neuron in all_neurons:
            neuron.tick(dt)
        for syn in syns:
            syn.tick(dt)
        weights[k + 1] = [s.w_tt for s in syns]
        for j, h in enumerate(hidden):
            spike_raster[k, j] = h.V_tt == config.neuron.v_reset
        k += 1
        tt += dt
    return weights, spike_raster


def test_ego_matches_legacy_exactly():
    # higher input rates keep every legacy InputNeuron spike train non-empty
    config = default_config().replace(t_max=1000.0, firing_rate_e=30.0, firing_rate_i=30.0)
    exc_trains, inh_trains = generate_input_spike_trains(config, seed=7)
    network = build_ego_network(config, exc_trains, inh_trains)

    ours = VectorizedSNNSimulator(config, network).run()
    ref_weights, ref_spikes, _ = _legacy_ego_trajectory(config, exc_trains, inh_trains)

    np.testing.assert_allclose(ours.weight_history, ref_weights, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(ours.spike_raster, ref_spikes)


def test_random_network_matches_legacy_exactly():
    config = default_config().replace(
        t_max=500.0, firing_rate_e=30.0, firing_rate_i=30.0, n_hidden=8, n_hidden_syns=20
    )
    exc_trains, inh_trains = generate_input_spike_trains(config, seed=3)
    network = build_random_network(config, exc_trains, inh_trains, seed=11)

    ours = VectorizedSNNSimulator(config, network).run()
    ref_weights, ref_spikes = _legacy_network_trajectory(config, network)

    np.testing.assert_allclose(ours.weight_history, ref_weights, rtol=1e-12, atol=1e-12)
    np.testing.assert_array_equal(ours.spike_raster, ref_spikes)
