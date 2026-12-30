# -*- coding: utf-8 -*-
import json

import numpy as np

from snn.config import default_config
from snn.experiments import run_experiment_1, run_experiment_2
from snn.simulator import VectorizedSNNSimulator
from snn.spike_trains import generate_input_spike_trains
from snn.topology import build_ego_network


def test_simulator_is_reproducible_and_seed_sensitive():
    config = default_config().replace(t_max=1000.0)

    def run(seed):
        exc, inh = generate_input_spike_trains(config, seed=seed)
        net = build_ego_network(config, exc, inh)
        return VectorizedSNNSimulator(config, net).run()

    a, b, c = run(0), run(0), run(1)
    np.testing.assert_array_equal(a.weight_history, b.weight_history)
    np.testing.assert_array_equal(a.spike_raster, b.spike_raster)
    assert not np.array_equal(a.weight_history, c.weight_history)


def test_experiment_cli_smoke(tmp_path):
    config = default_config().replace(t_max=400.0, n_hidden=6, n_hidden_syns=10)
    run_experiment_1(config, seed=0, outdir=tmp_path)
    run_experiment_2(config, seed=0, outdir=tmp_path)

    exp1 = tmp_path / "experiment1_ego"
    exp2 = tmp_path / "experiment2_network"
    for f in ("firing_rate.png", "stdp_correlated_weights.png", "summary.json"):
        assert (exp1 / f).exists()
    for f in ("firing_rate.png", "stdp_all_weights.png", "summary.json"):
        assert (exp2 / f).exists()

    s1 = json.loads((exp1 / "summary.json").read_text(encoding="utf-8"))
    assert s1["total_spikes_readout"] >= 0
    assert "final_mean_weight_group1" in s1
    s2 = json.loads((exp2 / "summary.json").read_text(encoding="utf-8"))
    assert len(s2["total_spikes_per_hidden"]) == 6
