# -*- coding: utf-8 -*-
"""Tests for the biophysical simulator and the local plasticity rules."""

import numpy as np
import pytest

from snn.biophys import BioNeuronParams, BioSynapseParams, BiophysicalSNN
from snn.plasticity import (
    BTSPRule,
    BurstDependentPlasticity,
    CalciumPlasticity,
    IntrinsicPlasticity,
    PairwiseSTDP,
    StepContext,
    SynapticNormalization,
    SynapticScaling,
    ThreeFactorRule,
    TripletSTDP,
    make_rule,
    run_protocol,
)


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def _regular_input(n_steps=3000, period=10, n_pre=1):
    pre = np.zeros((n_steps, n_pre), dtype=bool)
    pre[::period, :] = True
    return pre


def _poisson_input(n_steps, n_pre, rate_hz, seed=0, dt=1.0):
    rng = np.random.default_rng(seed)
    return rng.random((n_steps, n_pre)) < (rate_hz * dt / 1000.0)


def _epsp_pair_ratio(synapse, delta_ms=20.0, t1=20.0):
    """Ratio EPSP2 / EPSP1 with a control run to remove the first tail."""
    t2 = t1 + delta_ms
    n_steps = int(round(t2 + 300.0))
    i1, i2 = int(round(t1)), int(round(t2))
    both = np.zeros((n_steps, 1), dtype=bool)
    both[i1, 0] = True
    both[i2, 0] = True
    only = np.zeros((n_steps, 1), dtype=bool)
    only[i1, 0] = True
    w = np.array([[0.05]])
    vb = BiophysicalSNN(1, 1, weights=w, synapse=synapse).run(
        both, record_weights=False, record_voltage=True
    ).voltage_history[:, 0]
    vo = BiophysicalSNN(1, 1, weights=w, synapse=synapse).run(
        only, record_weights=False, record_voltage=True
    ).voltage_history[:, 0]
    epsp1 = float(vb[i1 + 1 : i2 + 1].max() - vb[i1])
    epsp2 = float((vb[i2 + 1 :] - vo[i2 + 1 :]).max())
    return epsp2 / epsp1


def _pairing_times(freq_hz, n_pairs, dt_pair=10.0, t_start=100.0):
    period = 1000.0 / freq_hz
    pre = [t_start + k * period for k in range(n_pairs)]
    post = [t + dt_pair for t in pre]
    t_max = pre[-1] + 200.0
    return pre, post, t_max


def _btsp_final(pre_t, w0, p_flip=1.0, plateau_t=7000.0, t_max=11200.0, dt=10.0, seed=0):
    rule = BTSPRule(p_flip=p_flip, seed=seed)
    _, h = run_protocol(
        rule, [pre_t], [], t_max, dt=dt, w0=w0, plateau_times=[plateau_t]
    )
    return float(h[-1])


def _run_bdsp(burst_trials, iso_trials, teaching=True, trial_ms=100.0):
    rule = BurstDependentPlasticity(w_bounds=(0.0, 1.0))
    rule.reset(1, 1)
    weights = np.array([[0.5]], dtype=np.float64)
    mod = 1.0 if teaching else None
    n_trials = burst_trials + iso_trials
    n_steps = int(round((n_trials + 1) * trial_ms))
    for k in range(n_steps):
        idx = int(k // trial_ms)
        phase = int(round(k - idx * trial_ms))
        pre = np.zeros(1, dtype=bool)
        post = np.zeros(1, dtype=bool)
        if phase == 10:
            pre[0] = True
        if idx < burst_trials:
            if phase in (20, 28):
                post[0] = True
        elif idx < n_trials:
            if phase == 20:
                post[0] = True
        ctx = StepContext(
            t=float(k),
            dt=1.0,
            pre_spike=pre,
            post_spike=post,
            neuromodulator=mod,
            weights=weights,
        )
        delta = rule.step(ctx)
        if delta is not None:
            rule.apply(weights, delta)
    return float(weights[0, 0]), rule


# ----------------------------------------------------------------------
# biophysical simulator
# ----------------------------------------------------------------------
def test_refractory_period_reduces_rate_and_spacing():
    pre = _regular_input()
    r0 = BiophysicalSNN(
        1, 1, weights=np.array([[3.0]]), neuron=BioNeuronParams(t_ref=0.0)
    ).run(pre, record_weights=False)
    r5 = BiophysicalSNN(
        1, 1, weights=np.array([[3.0]]), neuron=BioNeuronParams(t_ref=5.0)
    ).run(pre, record_weights=False)
    rate0 = r0.mean_firing_rate_hz[0]
    rate5 = r5.mean_firing_rate_hz[0]
    assert rate0 > 90.0
    assert rate5 < 0.85 * rate0
    steps = np.flatnonzero(r5.spike_raster[:, 0])
    # t_ref = 5 ms blocks the 5 following steps -> minimum spacing 6 steps
    assert np.diff(steps).min() >= 6


def test_spike_frequency_adaptation_reduces_rate():
    pre = _regular_input()
    r0 = BiophysicalSNN(
        1, 1, weights=np.array([[3.0]]), neuron=BioNeuronParams(sfa_inc=0.0)
    ).run(pre, record_weights=False)
    r4 = BiophysicalSNN(
        1,
        1,
        weights=np.array([[3.0]]),
        neuron=BioNeuronParams(sfa_inc=4.0, tau_sfa=100.0),
    ).run(pre, record_weights=False)
    assert r4.mean_firing_rate_hz[0] < 0.6 * r0.mean_firing_rate_hz[0]


def test_short_term_plasticity_facilitation_and_depression():
    plain = _epsp_pair_ratio(BioSynapseParams(stp_enabled=False))
    fac = _epsp_pair_ratio(
        BioSynapseParams(stp_enabled=True, stp_u=0.1, stp_tau_fac=100.0, stp_tau_rec=50.0)
    )
    dep = _epsp_pair_ratio(
        BioSynapseParams(stp_enabled=True, stp_u=0.5, stp_tau_fac=1.0, stp_tau_rec=800.0)
    )
    assert plain == pytest.approx(1.0, abs=0.05)
    assert fac > 1.05
    assert dep < 0.5


def test_plastic_mask_bounds_and_weight_history():
    rule = PairwiseSTDP(w_bounds=(0.0, 0.95))
    mask = np.array([[True, False]])
    sim = BiophysicalSNN(
        2,
        1,
        weights=np.array([[0.9, 0.5]]),
        plastic_rules=[rule],
        plastic_mask=mask,
    )
    pre = np.zeros((200, 2), dtype=bool)
    pre[::10, :] = True  # 100 Hz drive -> postsynaptic spikes
    res = sim.run(pre)
    assert res.spike_raster.sum() > 0
    assert 0.9 < res.final_weights[0, 0] <= 0.95  # potentiated, within bounds
    assert res.final_weights[0, 1] == pytest.approx(0.5)  # masked, untouched
    assert res.weight_history.shape == (201, 1, 2)
    np.testing.assert_allclose(res.weight_history[-1], res.final_weights)

    # explicit bounds clipping and mask behaviour of apply()
    w = np.array([[0.9, 0.2]])
    rule.apply(w, np.array([[1.0, -1.0]]))
    assert w[0, 0] == pytest.approx(0.95)
    assert w[0, 1] == pytest.approx(0.0)
    rule.apply(w, np.array([[1.0, 1.0]]), np.array([[False, True]]))
    assert w[0, 0] == pytest.approx(0.95)
    assert w[0, 1] == pytest.approx(0.95)  # masked-in, clipped to upper bound


def test_simulator_input_validation():
    with pytest.raises(ValueError):
        BiophysicalSNN(0, 1)
    with pytest.raises(ValueError):
        BiophysicalSNN(2, 1, weights=np.zeros((1, 3)))
    sim = BiophysicalSNN(2, 1)
    with pytest.raises(ValueError):
        sim.run(np.zeros((10, 3), dtype=bool))
    with pytest.raises(ValueError):
        sim.run(np.zeros((10, 2), dtype=bool), plateau=np.zeros((10, 2), dtype=bool))


def test_recording_flags():
    pre = _regular_input(n_steps=100, period=10, n_pre=2)
    sim = BiophysicalSNN(2, 1, weights=np.array([[3.0, 0.0]]))
    res = sim.run(pre, record_weights=False, record_voltage=False)
    assert res.weight_history is None
    assert res.voltage_history is None
    assert res.spike_raster.shape == (100, 1)
    res2 = sim.run(pre, record_weights=True, record_voltage=True)
    assert res2.voltage_history.shape == (100, 1)
    assert res2.weight_history.shape == (101, 1, 2)


# ----------------------------------------------------------------------
# pairwise / triplet STDP
# ----------------------------------------------------------------------
def test_pairwise_stdp_sign_and_exponential_decay():
    _, h_ltp = run_protocol(PairwiseSTDP(w_bounds=None), [100.0], [110.0], 300.0)
    dw_ltp = h_ltp[-1] - 0.5
    assert dw_ltp == pytest.approx(0.01 * np.exp(-10.0 / 20.0), rel=1e-6)
    _, h_ltd = run_protocol(PairwiseSTDP(w_bounds=None), [110.0], [100.0], 300.0)
    dw_ltd = h_ltd[-1] - 0.5
    assert dw_ltd == pytest.approx(-0.012 * np.exp(-10.0 / 20.0), rel=1e-6)


def test_triplet_stdp_captures_frequency_dependence():
    pre1, post1, tmax1 = _pairing_times(1.0, n_pairs=20)
    _, h_trip_low = run_protocol(TripletSTDP(w_bounds=None), pre1, post1, tmax1)
    _, h_pair_low = run_protocol(PairwiseSTDP(w_bounds=None), pre1, post1, tmax1)
    dw_trip_low = h_trip_low[-1] - 0.5
    dw_pair_low = h_pair_low[-1] - 0.5
    # Pairwise predicts large LTP at 1 Hz; the triplet rule predicts ~0.
    assert abs(dw_trip_low) < 1e-3
    assert dw_pair_low > 0.1
    assert abs(dw_trip_low) < 0.01 * abs(dw_pair_low)

    pre40, post40, tmax40 = _pairing_times(40.0, n_pairs=20)
    _, h_trip_high = run_protocol(TripletSTDP(w_bounds=None), pre40, post40, tmax40)
    assert h_trip_high[-1] - 0.5 > 0.1


# ----------------------------------------------------------------------
# calcium-based plasticity (BCM-like) + slow integrator
# ----------------------------------------------------------------------
def _calcium_dw(freq, **kwargs):
    pre = list(np.arange(100.0, 2100.0, 1000.0 / freq))
    post = [t + 10.0 for t in pre if t + 10.0 < 2100.0]
    rule = CalciumPlasticity(w_bounds=None, **kwargs)
    _, h = run_protocol(rule, pre, post, 2100.0, dt=1.0, w0=0.5)
    return float(h[-1] - 0.5)


def test_calcium_plasticity_bcm_like_frequency_dependence():
    assert _calcium_dw(1.0) == pytest.approx(0.0, abs=1e-6)
    assert _calcium_dw(20.0) < -0.05
    assert _calcium_dw(60.0) > 0.05


def test_calcium_slow_integrator_thresholds():
    kw = dict(slow_tau_ms=70000.0, theta_d=1500.0, theta_p=5000.0)
    assert _calcium_dw(5.0, **kw) == pytest.approx(0.0, abs=1e-6)
    assert _calcium_dw(20.0, **kw) < -0.05
    assert _calcium_dw(60.0, **kw) > 0.05


def test_calcium_requires_weights_and_is_reproducible_with_noise():
    rule = CalciumPlasticity(noise_sigma=1.0, seed=7)
    rule.reset(1, 1)
    ctx = StepContext(
        t=0.0,
        dt=1.0,
        pre_spike=np.ones(1, dtype=bool),
        post_spike=np.ones(1, dtype=bool),
        weights=None,
    )
    with pytest.raises(RuntimeError):
        rule.step(ctx)

    def noisy():
        r = CalciumPlasticity(noise_sigma=1.0, seed=7, w_bounds=None)
        pre = list(np.arange(100.0, 2100.0, 50.0))
        post = [t + 10.0 for t in pre if t + 10.0 < 2100.0]
        _, h = run_protocol(r, pre, post, 2100.0, dt=1.0, w0=0.5)
        return h[-1]

    assert noisy() == pytest.approx(noisy(), rel=0, abs=1e-12)


# ----------------------------------------------------------------------
# three-factor rule
# ----------------------------------------------------------------------
def test_three_factor_rule_requires_modulator_and_rewards_delayed():
    def run(mod):
        rule = ThreeFactorRule(tau_e=600.0, eta=0.02, w_bounds=(0.0, 1.0))
        _, h = run_protocol(
            rule, [500.0], [510.0], 1400.0, dt=1.0, w0=0.5, neuromodulator=mod
        )
        return float(h[-1] - 0.5)

    def pulse(t0, width=60.0):
        return lambda t: 1.0 if t0 <= t < t0 + width else 0.0

    dw_none = run(None)
    dw_zero = run(0.0)
    dw_imm = run(pulse(500.0))
    dw_del = run(pulse(1100.0))
    assert dw_none == 0.0
    assert dw_zero == 0.0
    assert dw_imm > dw_del > 0.0
    # eligibility decays with tau_e = 600 ms over the 590 ms reward delay
    assert 0.3 < dw_del / dw_imm < 0.55

    rule = ThreeFactorRule(tau_e=600.0)
    _, h_pun = run_protocol(
        rule, [500.0], [510.0], 1400.0, dt=1.0, w0=0.5, neuromodulator=pulse(1100.0)
    )
    assert h_pun[-1] > 0.5
    rule2 = ThreeFactorRule(tau_e=600.0)
    neg = lambda t: -1.0 if 1100.0 <= t < 1160.0 else 0.0
    _, h_pen = run_protocol(rule2, [500.0], [510.0], 1400.0, dt=1.0, w0=0.5, neuromodulator=neg)
    assert h_pen[-1] < 0.5


# ----------------------------------------------------------------------
# BTSP
# ----------------------------------------------------------------------
def test_btsp_temporal_window_and_binary_flips():
    # inner window [-3 s, +2 s] -> LTP
    assert _btsp_final(4500.0, 0.0) == 1.0
    assert _btsp_final(8500.0, 0.0) == 1.0
    # outer window (-6, -3) s U (+2, +4] s -> LTD
    assert _btsp_final(3000.0, 1.0) == 0.0
    assert _btsp_final(3000.0, 0.0) == 0.0
    assert _btsp_final(10500.0, 1.0) == 0.0
    assert _btsp_final(10500.0, 0.0) == 0.0
    # completely outside the [-6, +4] s window -> no change
    assert _btsp_final(500.0, 0.0) == 0.0
    assert _btsp_final(500.0, 1.0) == 1.0


def test_btsp_stochastic_flip_probability():
    flips = sum(_btsp_final(8500.0, 0.0, p_flip=0.5, seed=s) > 0.5 for s in range(80))
    assert 20 <= flips <= 60


def test_btsp_once_per_plateau():
    # two spikes inside the inner window still flip the weight only once
    rule = BTSPRule(p_flip=1.0)
    _, h = run_protocol(
        rule,
        [7500.0, 8500.0],
        [],
        11200.0,
        dt=10.0,
        w0=0.0,
        plateau_times=[7000.0],
    )
    assert h[-1] == 1.0
    # spike history never moves the weight outside a plateau event
    rule2 = BTSPRule(p_flip=1.0)
    _, h2 = run_protocol(rule2, [1000.0, 2000.0, 3000.0], [], 4000.0, dt=10.0, w0=0.0)
    assert h2[-1] == 0.0


# ----------------------------------------------------------------------
# burst-dependent plasticity
# ----------------------------------------------------------------------
def test_burst_dependent_plasticity_rules():
    w_burst, rule_burst = _run_bdsp(20, 0)
    assert w_burst > 0.5
    assert rule_burst.burst_probability[0] == pytest.approx(1.0, abs=0.05)

    w_switch, rule_switch = _run_bdsp(10, 10)
    assert w_switch < 0.1
    assert w_switch < w_burst
    assert 0.0 < rule_switch.burst_probability[0] < 0.8

    w_iso, rule_iso = _run_bdsp(0, 10)
    assert w_iso == pytest.approx(0.5)
    assert rule_iso.burst_probability[0] == 0.0

    w_teach, _ = _run_bdsp(20, 0, teaching=False)
    assert w_teach == pytest.approx(0.5)


# ----------------------------------------------------------------------
# homeostasis
# ----------------------------------------------------------------------
def test_synaptic_normalization_l1_and_l2():
    rule = SynapticNormalization(target_norm=1.0, norm="l1", every_steps=2)
    rule.reset(2, 2)
    w = np.array([[0.4, 0.8], [0.0, 0.0]])
    ctx = StepContext(
        t=0.0,
        dt=1.0,
        pre_spike=np.zeros(2, dtype=bool),
        post_spike=np.zeros(2, dtype=bool),
        weights=w,
    )
    rule.apply(w, rule.step(ctx))
    assert w[0].sum() == pytest.approx(1.2)  # not rescaled on step 1
    rule.apply(w, rule.step(ctx))
    assert w[0].sum() == pytest.approx(1.0)
    assert w[0, 1] / w[0, 0] == pytest.approx(2.0)
    np.testing.assert_array_equal(w[1], np.zeros(2))

    rule2 = SynapticNormalization(target_norm=0.5, norm="l2", every_steps=1)
    rule2.reset(1, 2)
    w2 = np.array([[0.4, 0.8]])
    ctx2 = StepContext(
        t=0.0,
        dt=1.0,
        pre_spike=np.zeros(2, dtype=bool),
        post_spike=np.zeros(1, dtype=bool),
        weights=w2,
    )
    rule2.apply(w2, rule2.step(ctx2))
    assert np.linalg.norm(w2[0]) == pytest.approx(0.5)


def test_synaptic_scaling_and_intrinsic_plasticity_regulate_rate():
    T = 12000
    n_pre = 20
    pre = _poisson_input(T, n_pre, 30.0, seed=4)
    w_init = np.full((1, n_pre), 0.12)

    ctrl = BiophysicalSNN(n_pre, 1, weights=w_init.copy()).run(
        pre, record_weights=False
    )
    rate_ctrl = ctrl.mean_firing_rate_hz[0]
    assert rate_ctrl > 6.0  # 30 Hz input drives the neuron above the 5 Hz target

    ip = IntrinsicPlasticity(r_target=5.0, eta=5e-4, tau_rate=2000.0)
    ip_sim = BiophysicalSNN(
        n_pre, 1, weights=w_init.copy(), intrinsic_plasticity=ip
    ).run(pre, record_weights=False)
    assert ip.theta is not None and ip.theta[0] > 0.0
    assert ip_sim.mean_firing_rate_hz[0] < rate_ctrl

    scaling = SynapticScaling(
        r_target=5.0, tau_scale=15000.0, tau_rate=2000.0, w_bounds=(0.0, None)
    )
    sc_sim = BiophysicalSNN(
        n_pre, 1, weights=w_init.copy(), plastic_rules=[scaling]
    ).run(pre, record_weights=False)
    assert sc_sim.final_weights.mean() < w_init.mean()
    assert sc_sim.mean_firing_rate_hz[0] < rate_ctrl


def test_intrinsic_plasticity_requires_reset():
    ip = IntrinsicPlasticity()
    with pytest.raises(RuntimeError):
        ip.step(np.zeros(1, dtype=bool), 1.0)
    ip.reset(1)
    # an isolated spike with tau_rate = 10 s gives an EMA rate of 0.1 Hz,
    # below the 5 Hz target, so the threshold is lowered
    theta = ip.step(np.ones(1, dtype=bool), 1.0)
    assert theta.shape == (1,)
    assert theta[0] < 0.0
    # a fast rate estimator sees 10 Hz > 5 Hz target and raises the threshold
    ip_fast = IntrinsicPlasticity(r_target=5.0, eta=2e-4, tau_rate=100.0)
    ip_fast.reset(1)
    assert ip_fast.step(np.ones(1, dtype=bool), 1.0)[0] > 0.0


# ----------------------------------------------------------------------
# registry
# ----------------------------------------------------------------------
def test_registry_builds_all_rules():
    for name in (
        "pairwise_stdp",
        "triplet_stdp",
        "calcium",
        "three_factor",
        "btsp",
        "burst_dependent",
        "synaptic_scaling",
        "synaptic_normalization",
    ):
        rule = make_rule(name)
        assert rule is not None
    assert isinstance(make_rule("triplet_stdp", w_bounds=None), TripletSTDP)
    with pytest.raises(KeyError):
        make_rule("does_not_exist")
