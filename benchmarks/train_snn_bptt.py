# -*- coding: utf-8 -*-
"""Train the surrogate-gradient LIF SNN (BPTT) on Fashion-MNIST."""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import torch
import torch.nn as nn

from benchmarks.common import (
    accuracy_from_logits,
    count_parameters,
    env_info,
    get_device,
    save_json,
    set_seed,
)
from benchmarks.data import load_fashion_mnist
from benchmarks.models.snn_bptt import SNNBPTT

NOISE_SIGMAS = [0.1, 0.2, 0.3, 0.5]


def sample_input_spikes(
    x01: torch.Tensor, n_steps: int, generator: torch.Generator | None = None
) -> torch.Tensor:
    """Bernoulli rate coding: P(spike) = pixel intensity, shape (B, T, 784)."""
    B, D = x01.shape
    p = x01.unsqueeze(1).expand(B, n_steps, D)
    return (torch.rand(p.shape, device=x01.device, generator=generator) < p).to(
        x01.dtype
    )


def make_noisy_x01(
    x01: torch.Tensor,
    mean: float,
    std: float,
    sigma: float,
    generator: torch.Generator,
) -> torch.Tensor:
    """Add Gaussian noise in standardised input space, map back to [0, 1]."""
    x_std = (x01 - mean) / std
    noisy = x_std + sigma * torch.randn(
        x_std.shape, device=x01.device, generator=generator
    )
    return (noisy * std + mean).clamp(0.0, 1.0)


def evaluate(
    model: SNNBPTT,
    x01: torch.Tensor,
    y: torch.Tensor,
    n_steps: int,
    batch_size: int = 256,
    generator: torch.Generator | None = None,
) -> float:
    model.eval()
    n = x01.shape[0]
    correct = 0
    with torch.no_grad():
        for i in range(0, n, batch_size):
            xb = x01[i : i + batch_size]
            yb = y[i : i + batch_size]
            spikes = sample_input_spikes(xb, n_steps, generator)
            logits = model(spikes)
            correct += int((logits.argmax(1) == yb).sum().item())
    return correct / n


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--hidden1", type=int, default=448)
    parser.add_argument("--hidden2", type=int, default=448)
    parser.add_argument("--n-steps", type=int, default=25)
    parser.add_argument("--beta", type=float, default=0.9)
    parser.add_argument("--threshold", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--train-subset", type=int, default=0)
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--results-dir", type=str, default="benchmarks/results")
    parser.add_argument("--tag", type=str, default="snn_bptt")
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

    model = SNNBPTT(
        hidden1=args.hidden1,
        hidden2=args.hidden2,
        beta=args.beta,
        threshold=args.threshold,
        alpha=args.alpha,
    ).to(device)
    n_params = count_parameters(model)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    n_train = x_train.shape[0]
    steps_per_epoch = math.ceil(n_train / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_steps, eta_min=args.lr * 0.01
    )

    print(
        f"[snn-bptt] params={n_params} device={device} train={n_train} "
        f"epochs={args.epochs} T={args.n_steps} batch={args.batch_size}",
        flush=True,
    )
    history = []
    total_train_time = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        epoch_loss = 0.0
        epoch_correct = 0
        tic = time.perf_counter()
        for i in range(0, n_train, args.batch_size):
            idx = perm[i : i + args.batch_size]
            xb = x_train[idx]
            yb = y_train[idx]
            optimizer.zero_grad(set_to_none=True)
            spikes = sample_input_spikes(xb, args.n_steps)
            logits = model(spikes)
            loss = nn.functional.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item() * idx.numel()
            epoch_correct += int((logits.argmax(1) == yb).sum().item())
        epoch_time = time.perf_counter() - tic
        total_train_time += epoch_time

        eval_gen = torch.Generator(device=device)
        eval_gen.manual_seed(args.seed + 999)
        test_acc = evaluate(model, x_test, y_test, args.n_steps, generator=eval_gen)
        history.append(
            {
                "epoch": epoch,
                "train_loss": epoch_loss / n_train,
                "train_acc": epoch_correct / n_train,
                "test_acc": test_acc,
                "epoch_time_s": epoch_time,
            }
        )
        print(
            f"[snn-bptt] epoch {epoch:02d}/{args.epochs} "
            f"loss={epoch_loss / n_train:.4f} train_acc={epoch_correct / n_train:.4f} "
            f"test_acc={test_acc:.4f} time={epoch_time:.1f}s",
            flush=True,
        )

    noise_acc = {}
    for sigma in NOISE_SIGMAS:
        gen = torch.Generator(device=device)
        gen.manual_seed(args.seed + 123)
        x_noisy = make_noisy_x01(
            x_test, data.mean, data.std, sigma, gen
        )
        eval_gen = torch.Generator(device=device)
        eval_gen.manual_seed(args.seed + 999)
        acc = evaluate(model, x_noisy, y_test, args.n_steps, generator=eval_gen)
        noise_acc[str(sigma)] = acc
        print(f"[snn-bptt] noise sigma={sigma} acc={acc:.4f}", flush=True)

    # final clean evaluation
    eval_gen = torch.Generator(device=device)
    eval_gen.manual_seed(args.seed + 999)
    final_acc = evaluate(model, x_test, y_test, args.n_steps, generator=eval_gen)

    ckpt_path = results_dir / "checkpoints" / f"{args.tag}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": vars(args)}, ckpt_path)

    payload = {
        "model": "SNN-BPTT (2x448 LIF, arctan surrogate gradient)",
        "tag": args.tag,
        "params": n_params,
        "config": vars(args),
        "env": env_info(),
        "train_time_s": total_train_time,
        "epochs": args.epochs,
        "final_test_acc": final_acc,
        "best_test_acc": max(h["test_acc"] for h in history),
        "noise_test_acc": noise_acc,
        "history": history,
    }
    out_path = results_dir / f"{args.tag}.json"
    save_json(out_path, payload)
    print(
        f"[snn-bptt] done: final_test_acc={final_acc:.4f} saved={out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
