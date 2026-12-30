# -*- coding: utf-8 -*-
"""Run the full Fashion-MNIST benchmark suite (3 models) sequentially."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_stage(module: str, extra: list[str]) -> None:
    cmd = [sys.executable, "-m", module, *extra]
    print(">>>", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(ROOT), check=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20, help="epochs for supervised models")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--results-dir", type=str, default="benchmarks/results")
    parser.add_argument("--data-root", type=str, default="data")
    args = parser.parse_args(argv)

    run_stage(
        "benchmarks.train_attention",
        [
            "--epochs", str(args.epochs),
            "--seed", str(args.seed),
            "--results-dir", args.results_dir,
            "--data-root", args.data_root,
            "--tag", "attention",
        ],
    )
    run_stage(
        "benchmarks.train_snn_bptt",
        [
            "--epochs", str(args.epochs),
            "--seed", str(args.seed),
            "--results-dir", args.results_dir,
            "--data-root", args.data_root,
            "--tag", "snn_bptt",
        ],
    )
    run_stage(
        "benchmarks.train_snn_stdp",
        [
            "--seed", str(args.seed),
            "--results-dir", args.results_dir,
            "--data-root", args.data_root,
            "--tag", "snn_stdp",
        ],
    )
    run_stage("benchmarks.analyze", ["--results-dir", args.results_dir])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
