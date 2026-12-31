# -*- coding: utf-8 -*-
"""Behavioural tests for the hierarchical SNN with dopamine RPE neurons."""

from __future__ import annotations

import torch

from benchmarks.models.snn_stdp import STDPConfig, STDPSNN


def _make_model(**overrides) -> STDPSNN:
    kwargs = dict(
        n_input=32,
        n_exc=16,
        n_exc2=6,
        n_out=3,
        n_steps=40,
        max_rate_hz=200.0,
        gain=120.0,
        gain2=120.0,
        inh_kick=0.05,
        inh_kick2=0.1,
        w_init_max=0.5,
        rpe_tau_elig=8.0,
        rpe_lr_actor=1.0,
        actor_deterministic=True,
        seed=0,
    )
    kwargs.update(overrides)
    return STDPSNN(STDPConfig(**kwargs), device="cpu")


def _batch(b: int = 4) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.rand(b, 32).clamp_min(0.2)


def test_stdp_phase_updates_local_synapses_only():
    model = _make_model()
    x = _batch()
    w1_before = model.W1.clone()
    out = model.train_batch(x, y=None, stdp=True)
    assert out["spikes_l1_per_image"] > 0
    assert not torch.equal(model.W1, w1_before)
    # no reward / labels -> dopamine-gated decision weights must stay zero
    assert torch.count_nonzero(model.W3) == 0
    assert torch.count_nonzero(model.b3) == 0


def test_feedback_projection_is_present_and_plastic():
    model = _make_model()
    assert model.Wfb.shape == (6, 16)
    wfb_before = model.Wfb.clone()
    model.train_batch(_batch(), y=None, stdp=True)
    assert not torch.equal(model.Wfb, wfb_before)

    frozen = _make_model(feedback_plastic=False)
    wfb_frozen = frozen.Wfb.clone()
    frozen.train_batch(_batch(), y=None, stdp=True)
    assert torch.equal(frozen.Wfb, wfb_frozen)

    no_fb = _make_model(feedback_enabled=False)
    assert no_fb.Wfb.numel() == 0


def test_eligibility_features_cover_both_layers():
    model = _make_model(rpe_feature_layers="l1_l2")
    assert model.n_rpe_features == 16 + 6
    out = model._run(_batch(), y=None, learn=False)
    feats = out["rpe_features"]
    assert feats.shape == (4, 22)
    assert torch.allclose(
        feats.norm(dim=1), torch.ones(4), atol=1e-4
    )


def test_dopamine_rpe_corrects_only_the_chosen_value_column():
    x = _batch()
    y = torch.zeros(4, dtype=torch.long)

    correct = _make_model()
    correct.train_batch(_batch(), y=None, stdp=True)  # consolidate features
    out = correct.train_batch(x, y=y, stdp=False)
    # zero initial Q -> argmax action is class 0, reward +1 -> RPE = +1
    assert out["batch_acc"] == 1.0
    assert out["rpe_mean"] > 0.0
    assert out["da_rate_hz_mean"] > correct.config.da_tonic_hz
    assert correct.b3[0] > 0.0
    assert torch.count_nonzero(correct.b3[1:]) == 0
    assert correct.W3[:, 0].sum() > 0.0
    assert torch.count_nonzero(correct.W3[:, 1:]) == 0

    wrong = _make_model()
    wrong.train_batch(_batch(), y=None, stdp=True)
    out_wrong = wrong.train_batch(
        x, y=torch.ones(4, dtype=torch.long), stdp=False
    )
    # still chooses class 0 (argmax), environment returns reward -1 -> RPE = -1
    assert out_wrong["batch_acc"] == 0.0
    assert out_wrong["rpe_mean"] < 0.0
    assert wrong.b3[0] < 0.0
    assert torch.count_nonzero(wrong.b3[1:]) == 0
    assert wrong.W3[:, 0].sum() < 0.0
    assert torch.count_nonzero(wrong.W3[:, 1:]) == 0


def test_dopamine_phase_leaves_frozen_stdp_weights_unchanged():
    torch.manual_seed(1)
    model = _make_model(actor_deterministic=False)
    x = _batch()
    model.train_batch(x, y=None, stdp=True)
    w1, w2, wfb = model.W1.clone(), model.W2.clone(), model.Wfb.clone()
    w3_before = model.W3.clone()

    y = torch.tensor([0, 1, 2, 0])
    out = model.train_batch(x, y=y, stdp=False)
    assert torch.equal(model.W1, w1)
    assert torch.equal(model.W2, w2)
    assert torch.equal(model.Wfb, wfb)
    assert not torch.equal(model.W3, w3_before)
    for key in ("batch_acc", "rpe_mean", "da_rate_hz_mean", "value_mean", "reward_mean"):
        assert key in out

    # without a reward no decision weight may change
    model2 = _make_model()
    model2.train_batch(_batch(), y=None, stdp=True)
    w3 = model2.W3.clone()
    out_no_reward = model2.train_batch(_batch(), y=None, stdp=False)
    assert torch.equal(model2.W3, w3)
    assert "rpe_mean" not in out_no_reward
    assert "logits" in out_no_reward
