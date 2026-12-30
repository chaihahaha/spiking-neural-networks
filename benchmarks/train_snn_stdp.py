# -*- coding: utf-8 -*-
"""Train the unsupervised STDP SNN on Fashion-MNIST + linear read-out."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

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


def fit_readout(
    x_feat: np.ndarray, y: np.ndarray, C: float = 1.0
) -> LogisticRegression:
    clf = LogisticRegression(
        C=C, max_iter=2000, solver="lbfgs", n_jobs=None
    )
    clf.fit(x_feat, y)
    return clf


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n-exc", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--n-steps", type=int, default=200)
    parser.add_argument("--max-rate", type=float, default=63.75)
    parser.add_argument("--gain", type=float, default=500.0)
    parser.add_argument("--inh-kick", type=float, default=0.12)
    parser.add_argument("--a-plus", type=float, default=0.1)
    parser.add_argument("--a-minus", type=float, default=-0.05)
    parser.add_argument("--w-init-max", type=float, default=0.3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--readout-C", type=float, default=0.1)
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
    y_train = data.y_train
    x_test = data.x_test01.to(device)
    y_test = data.y_test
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
        n_steps=args.n_steps,
        max_rate_hz=args.max_rate,
        gain=args.gain,
        inh_kick=args.inh_kick,
        a_plus=args.a_plus,
        a_minus=args.a_minus,
        w_init_max=args.w_init_max,
        seed=args.seed,
    )
    model = STDPSNN(cfg, device=device)

    print(
        f"[stdp] n_exc={cfg.n_exc} T={cfg.n_steps} params(W)={model.n_params} "
        f"device={device} train={n_train} epochs={args.epochs}",
        flush=True,
    )
    history = []
    total_train_time = 0.0
    for epoch in range(1, args.epochs + 1):
        perm = torch.randperm(n_train, device=device)
        tic = time.perf_counter()
        acc_stats = []
        for i in range(0, n_train, args.batch_size):
            idx = perm[i : i + args.batch_size]
            stats = model.train_batch(x_train[idx])
            acc_stats.append(stats)
        epoch_time = time.perf_counter() - tic
        total_train_time += epoch_time
        mean_spk = float(np.mean([s["spikes_per_image"] for s in acc_stats]))
        mean_frac = float(np.mean([s["fraction_images_with_spike"] for s in acc_stats]))
        rec = {
            "epoch": epoch,
            "epoch_time_s": epoch_time,
            "spikes_per_image": mean_spk,
            "fraction_images_with_spike": mean_frac,
        }
        history.append(rec)
        print(
            f"[stdp] epoch {epoch:02d}/{args.epochs} time={epoch_time:.1f}s "
            f"spikes/img={mean_spk:.2f} imgs_with_spike={mean_frac:.3f}",
            flush=True,
        )

    # ---- feature extraction for the read-out -------------------------
    tic = time.perf_counter()
    feat_train = model.extract_features(x_train).numpy()
    feat_test = model.extract_features(x_test).numpy()
    feat_time = time.perf_counter() - tic

    tic = time.perf_counter()
    clf = fit_readout(feat_train, y_train.numpy(), C=args.readout_C)
    readout_time = time.perf_counter() - tic
    train_acc = float(clf.score(feat_train, y_train.numpy()))
    test_acc = float(clf.score(feat_test, y_test.numpy()))
    print(
        f"[stdp] readout: train_acc={train_acc:.4f} test_acc={test_acc:.4f} "
        f"feat_time={feat_time:.1f}s",
        flush=True,
    )

    noise_acc = {}
    for sigma in NOISE_SIGMAS:
        x_noisy = make_noisy_x01(x_test, data.mean, data.std, sigma, args.seed + 123)
        feat_noisy = model.extract_features(x_noisy).numpy()
        acc = float(clf.score(feat_noisy, y_test.numpy()))
        noise_acc[str(sigma)] = acc
        print(f"[stdp] noise sigma={sigma} acc={acc:.4f}", flush=True)

    ckpt_path = results_dir / "checkpoints" / f"{args.tag}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "W": model.W.detach().cpu(),
            "config": model.config_dict(),
            "readout_coef": clf.coef_,
            "readout_intercept": clf.intercept_,
        },
        ckpt_path,
    )

    readout_params = cfg.n_exc * 10 + 10
    payload = {
        "model": "SNN-STDP (repo-style LIF + STDP + WTA, logistic read-out)",
        "tag": args.tag,
        "params": model.n_params + readout_params,
        "plastic_params": model.n_params,
        "readout_params": readout_params,
        "config": {**model.config_dict(), **vars(args)},
        "env": env_info(),
        "train_time_s": total_train_time,
        "feature_time_s": feat_time,
        "readout_time_s": readout_time,
        "epochs": args.epochs,
        "final_test_acc": test_acc,
        "train_readout_acc": train_acc,
        "noise_test_acc": noise_acc,
        "history": history,
    }
    out_path = results_dir / f"{args.tag}.json"
    save_json(out_path, payload)
    print(
        f"[stdp] done: test_acc={test_acc:.4f} saved={out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
