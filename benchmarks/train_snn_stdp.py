# -*- coding: utf-8 -*-
"""Train the hierarchical biophysical SNN with local STDP + dopamine RPE.

Two biological plasticity phases are used:

1. ``--stdp-epochs`` (default 1): unsupervised local triplet STDP consolidates
   the sensory and association features (W1, W2 and the top-down feedback
   projection Wfb) without labels.
2. ``--actor-epochs`` (default 10): local STDP is held fixed (critical-period
   consolidation) and the decision value neurons W3/b3 are shaped by the
   dopamine reward-prediction-error three-factor Hebbian rule.  ``y`` is only
   used by the environment to emit a scalar reward; there is no explicit loss
   function, gradient, back-propagation or optimiser.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from benchmarks.common import env_info, get_device, save_json, set_seed
from benchmarks.data import load_fashion_mnist
from benchmarks.models.snn_stdp import STDPConfig, STDPSNN

NOISE_SIGMAS = [0.1, 0.2, 0.3, 0.5]


def make_noisy_x01(
    x01: torch.Tensor, mean: float, std: float, sigma: float, seed: int
) -> torch.Tensor:
    gen = torch.Generator(device=x01.device)
    gen.manual_seed(seed)
    x_std = (x01 - mean) / std
    noisy = x_std + sigma * torch.randn(x_std.shape, device=x01.device, generator=gen)
    return (noisy * std + mean).clamp(0.0, 1.0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    # network / neuron parameters
    parser.add_argument("--n-exc", type=int, default=2000)
    parser.add_argument("--n-exc2", type=int, default=256)
    parser.add_argument("--n-steps", type=int, default=200)
    parser.add_argument("--max-rate", type=float, default=63.75)
    parser.add_argument("--gain", type=float, default=80.0)
    parser.add_argument("--gain2", type=float, default=80.0)
    parser.add_argument("--inh-kick", type=float, default=0.12)
    parser.add_argument("--inh-kick2", type=float, default=1.0)
    parser.add_argument("--refractory-ms", type=float, default=3.0)
    parser.add_argument("--sfa-inc", type=float, default=4.0)
    parser.add_argument("--tau-sfa", type=float, default=100.0)
    parser.add_argument("--tau-mem", type=float, default=20.0)
    parser.add_argument("--tau-exc", type=float, default=5.0)
    parser.add_argument("--tau-inh", type=float, default=10.0)
    parser.add_argument(
        "--feedback", action=argparse.BooleanOptionalAction, default=True,
        help="enable top-down feedback L2 -> L1",
    )
    parser.add_argument("--feedback-gain", type=float, default=0.25)
    parser.add_argument(
        "--feedback-plastic", action=argparse.BooleanOptionalAction, default=True,
        help="enable triplet STDP on the feedback projection",
    )
    parser.add_argument(
        "--stp", action=argparse.BooleanOptionalAction, default=True,
        help="enable Tsodyks-Markram short-term plasticity",
    )
    parser.add_argument("--stp-u", type=float, default=0.15)
    parser.add_argument("--stp-tau-fac", type=float, default=680.0)
    parser.add_argument("--stp-tau-rec", type=float, default=200.0)
    parser.add_argument("--a2-plus", type=float, default=0.1)
    parser.add_argument("--a3-plus", type=float, default=0.05)
    parser.add_argument("--a2-minus", type=float, default=0.05)
    parser.add_argument("--a3-minus", type=float, default=0.01)
    parser.add_argument("--stdp-lr", type=float, default=1.0)
    parser.add_argument("--normalize-every", type=int, default=1)
    parser.add_argument(
        "--ip", action=argparse.BooleanOptionalAction, default=False,
        help="enable intrinsic threshold plasticity (Triesch 2005)",
    )
    parser.add_argument("--ip-r-target", type=float, default=2.0)
    parser.add_argument("--ip-eta", type=float, default=1e-3)
    parser.add_argument("--ip-tau-rate", type=float, default=2000.0)
    # dopamine RPE three-factor decision plasticity
    parser.add_argument(
        "--rpe-feature-mode",
        choices=["first_spike", "trace", "rate"],
        default="first_spike",
    )
    parser.add_argument(
        "--rpe-feature-layers", choices=["l1", "l2", "l1_l2"], default="l1_l2"
    )
    parser.add_argument("--rpe-l2-weight", type=float, default=0.25)
    parser.add_argument("--rpe-tau-elig", type=float, default=66.7)
    parser.add_argument("--actor-temperature", type=float, default=0.5)
    parser.add_argument("--rpe-lr-actor", type=float, default=5.0)
    parser.add_argument("--rpe-lr-hidden", type=float, default=0.0)
    parser.add_argument("--rpe-lr-feedback", type=float, default=0.0)
    parser.add_argument("--reward-correct", type=float, default=1.0)
    parser.add_argument("--reward-wrong", type=float, default=-1.0)
    parser.add_argument("--rpe-clip", type=float, default=5.0)
    parser.add_argument("--da-tonic-hz", type=float, default=5.0)
    parser.add_argument("--da-gain-hz", type=float, default=20.0)
    parser.add_argument("--actor-weight-decay", type=float, default=0.0)
    parser.add_argument("--actor-weight-clip", type=float, default=0.0)
    parser.add_argument(
        "--feature-mode",
        choices=["latency", "latency_count", "count"],
        default="latency",
    )
    parser.add_argument("--w-init-max", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=256)
    # training protocol
    parser.add_argument(
        "--stdp-epochs", type=int, default=1,
        help="phase 1: unsupervised triplet-STDP consolidation epochs",
    )
    parser.add_argument(
        "--actor-epochs", type=int, default=10,
        help="phase 2: dopamine-RPE decision epochs with STDP frozen",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-subset", type=int, default=0)
    parser.add_argument("--test-subset", type=int, default=0)
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="benchmarks/results")
    parser.add_argument("--tag", type=str, default="snn_stdp")
    args = parser.parse_args(argv)

    set_seed(args.seed)
    device = get_device()
    results_dir = Path(args.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    data = load_fashion_mnist(args.data_root)
    x_train = data.x_train01.to(device)
    y_train = data.y_train.to(device)
    x_test = data.x_test01.to(device)
    y_test = data.y_test.to(device)
    if args.train_subset > 0:
        x_train = x_train[: args.train_subset]
        y_train = y_train[: args.train_subset]
    if args.test_subset > 0:
        x_test = x_test[: args.test_subset]
        y_test = y_test[: args.test_subset]
    n_train = x_train.shape[0]
    n_test = x_test.shape[0]

    cfg = STDPConfig(
        n_exc=args.n_exc,
        n_exc2=args.n_exc2,
        n_steps=args.n_steps,
        max_rate_hz=args.max_rate,
        gain=args.gain,
        gain2=args.gain2,
        feedback_enabled=args.feedback,
        feedback_gain=args.feedback_gain,
        feedback_plastic=args.feedback_plastic,
        inh_kick=args.inh_kick,
        inh_kick2=args.inh_kick2,
        t_ref=args.refractory_ms,
        sfa_inc=args.sfa_inc,
        tau_sfa=args.tau_sfa,
        tau_mem=args.tau_mem,
        tau_exc=args.tau_exc,
        tau_inh=args.tau_inh,
        stp_enabled=args.stp,
        stp_u=args.stp_u,
        stp_tau_fac=args.stp_tau_fac,
        stp_tau_rec=args.stp_tau_rec,
        a2_plus=args.a2_plus,
        a3_plus=args.a3_plus,
        a2_minus=args.a2_minus,
        a3_minus=args.a3_minus,
        stdp_lr=args.stdp_lr,
        normalize_every=args.normalize_every,
        ip_enabled=args.ip,
        ip_r_target=args.ip_r_target,
        ip_eta=args.ip_eta,
        ip_tau_rate=args.ip_tau_rate,
        rpe_feature_mode=args.rpe_feature_mode,
        rpe_feature_layers=args.rpe_feature_layers,
        rpe_l2_weight=args.rpe_l2_weight,
        rpe_tau_elig=args.rpe_tau_elig,
        actor_temperature=args.actor_temperature,
        actor_weight_decay=args.actor_weight_decay,
        actor_weight_clip=args.actor_weight_clip,
        rpe_lr_actor=args.rpe_lr_actor,
        rpe_lr_hidden=args.rpe_lr_hidden,
        rpe_lr_feedback=args.rpe_lr_feedback,
        reward_correct=args.reward_correct,
        reward_wrong=args.reward_wrong,
        rpe_clip=args.rpe_clip,
        da_tonic_hz=args.da_tonic_hz,
        da_gain_hz=args.da_gain_hz,
        feature_mode=args.feature_mode,
        w_init_max=args.w_init_max,
        seed=args.seed,
    )
    model = STDPSNN(cfg, device=device)

    print(
        f"[snn-da] L1={cfg.n_exc} L2={cfg.n_exc2} feedback={cfg.feedback_enabled} "
        f"(plastic={cfg.feedback_plastic}, gain={cfg.feedback_gain}) T={cfg.n_steps} "
        f"params={model.n_params} device={device} train={n_train} test={n_test} "
        f"stdp_epochs={args.stdp_epochs} actor_epochs={args.actor_epochs} "
        f"rpe_layers={cfg.rpe_feature_layers} l2_w={cfg.rpe_l2_weight} "
        f"temp={cfg.actor_temperature} rpe_lr={cfg.rpe_lr_actor}",
        flush=True,
    )

    history: list[dict] = []
    total_train_time = 0.0

    # ---- phase 1: unsupervised local triplet-STDP consolidation ----------
    for epoch in range(1, args.stdp_epochs + 1):
        perm = torch.randperm(n_train, device=device)
        tic = time.perf_counter()
        stats = []
        for i in range(0, n_train, args.batch_size):
            idx = perm[i : i + args.batch_size]
            stats.append(model.train_batch(x_train[idx], stdp=True))
        epoch_time = time.perf_counter() - tic
        total_train_time += epoch_time
        rec = {
            "phase": "stdp",
            "epoch": epoch,
            "epoch_time_s": epoch_time,
            "spikes_per_image": float(np.mean([s["spikes_per_image"] for s in stats])),
            "spikes_l1_per_image": float(
                np.mean([s["spikes_l1_per_image"] for s in stats])
            ),
            "spikes_l2_per_image": float(
                np.mean([s["spikes_l2_per_image"] for s in stats])
            ),
            "fraction_images_with_spike": float(
                np.mean([s["fraction_images_with_spike"] for s in stats])
            ),
        }
        history.append(rec)
        print(
            f"[snn-da] stdp epoch {epoch:02d}/{args.stdp_epochs} time={epoch_time:.1f}s "
            f"spikes/img L1={rec['spikes_l1_per_image']:.1f} "
            f"L2={rec['spikes_l2_per_image']:.1f}",
            flush=True,
        )

    # ---- phase 2: dopamine-RPE three-factor decision learning -----------
    test_acc = float("nan")
    for epoch in range(1, args.actor_epochs + 1):
        perm = torch.randperm(n_train, device=device)
        tic = time.perf_counter()
        stats = []
        for i in range(0, n_train, args.batch_size):
            idx = perm[i : i + args.batch_size]
            stats.append(
                model.train_batch(x_train[idx], y_train[idx], stdp=False)
            )
        epoch_time = time.perf_counter() - tic
        total_train_time += epoch_time

        tic = time.perf_counter()
        pred, _ = model.predict_actor(x_test)
        test_acc = float((pred == y_test.cpu()).float().mean().item())
        eval_time = time.perf_counter() - tic

        rec = {
            "phase": "actor",
            "epoch": args.stdp_epochs + epoch,
            "actor_epoch": epoch,
            "epoch_time_s": epoch_time,
            "eval_time_s": eval_time,
            "batch_acc": float(np.mean([s["batch_acc"] for s in stats])),
            "rpe_mean": float(np.mean([s["rpe_mean"] for s in stats])),
            "da_rate_hz_mean": float(
                np.mean([s["da_rate_hz_mean"] for s in stats])
            ),
            "value_mean": float(np.mean([s["value_mean"] for s in stats])),
            "reward_mean": float(np.mean([s["reward_mean"] for s in stats])),
            "spikes_per_image": float(np.mean([s["spikes_per_image"] for s in stats])),
            "spikes_l1_per_image": float(
                np.mean([s["spikes_l1_per_image"] for s in stats])
            ),
            "spikes_l2_per_image": float(
                np.mean([s["spikes_l2_per_image"] for s in stats])
            ),
            "test_acc": test_acc,
        }
        history.append(rec)
        print(
            f"[snn-da] rpe epoch {epoch:02d}/{args.actor_epochs} time={epoch_time:.1f}s "
            f"batch_acc={rec['batch_acc']:.3f} test_acc={test_acc:.4f} "
            f"rpe={rec['rpe_mean']:+.3f} da={rec['da_rate_hz_mean']:.1f}Hz "
            f"q={rec['value_mean']:+.3f}",
            flush=True,
        )

    actor_hist = [h for h in history if h["phase"] == "actor"]
    best_test_acc = max([h["test_acc"] for h in actor_hist] + [test_acc])
    final_batch_acc = actor_hist[-1]["batch_acc"] if actor_hist else float("nan")

    # ---- noise robustness ------------------------------------------------
    noise_acc = {}
    for sigma in NOISE_SIGMAS:
        x_noisy = make_noisy_x01(x_test, data.mean, data.std, sigma, args.seed + 123)
        pred, _ = model.predict_actor(x_noisy)
        acc = float((pred == y_test.cpu()).float().mean().item())
        noise_acc[str(sigma)] = acc
        print(f"[snn-da] noise sigma={sigma} acc={acc:.4f}", flush=True)

    ckpt_path = results_dir / "checkpoints" / f"{args.tag}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "W1": model.W1.detach().cpu(),
            "W2": model.W2.detach().cpu(),
            "Wfb": model.Wfb.detach().cpu(),
            "W3": model.W3.detach().cpu(),
            "b3": model.b3.detach().cpu(),
            "theta1": model.theta1.detach().cpu(),
            "theta2": model.theta2.detach().cpu(),
            "config": model.config_dict(),
        },
        ckpt_path,
    )

    decision_params = model.n_rpe_features * cfg.n_out + cfg.n_out
    plastic_params = model.n_params - decision_params
    payload = {
        "model": (
            "SNN-DA (2-layer conductance LIF + refractory/SFA + facilitating STP + "
            "lateral inhibition + plastic top-down feedback; local triplet-STDP "
            "consolidation + dopamine RPE three-factor Hebbian Q neurons; no "
            "explicit loss/optimiser/back-propagation)"
        ),
        "tag": args.tag,
        "params": model.n_params,
        "plastic_params": plastic_params,
        "readout_params": decision_params,
        "config": {**model.config_dict(), **vars(args)},
        "env": env_info(),
        "train_time_s": total_train_time,
        "feature_time_s": 0.0,
        "readout_time_s": 0.0,
        "epochs": args.stdp_epochs + args.actor_epochs,
        "stdp_epochs": args.stdp_epochs,
        "actor_epochs": args.actor_epochs,
        "final_test_acc": test_acc,
        "best_test_acc": best_test_acc,
        "final_batch_acc": final_batch_acc,
        "noise_test_acc": noise_acc,
        "history": history,
    }
    out_path = results_dir / f"{args.tag}.json"
    save_json(out_path, payload)
    print(
        f"[snn-da] done: test_acc={test_acc:.4f} best={best_test_acc:.4f} "
        f"saved={out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
