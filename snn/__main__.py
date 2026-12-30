# -*- coding: utf-8 -*-
"""Command line entry point: ``python -m snn --experiment all``."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .config import default_config
from .experiments import run_experiment_1, run_experiment_2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Refactored LIF + STDP spiking neural network experiments"
    )
    parser.add_argument(
        "--experiment",
        choices=["1", "2", "all"],
        default="all",
        help="which legacy experiment to run (default: all)",
    )
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument(
        "--outdir", type=str, default="results", help="output directory for plots"
    )
    parser.add_argument(
        "--t-max", type=float, default=None, help="override simulation time (ms)"
    )
    args = parser.parse_args(argv)

    config = default_config()
    if args.t_max is not None:
        config = config.replace(t_max=args.t_max)

    outdir = Path(args.outdir)
    if args.experiment in ("1", "all"):
        tic = time.perf_counter()
        res = run_experiment_1(config, seed=args.seed, outdir=outdir)
        print(
            f"[experiment 1] read-out neuron: {int(res.total_spikes[0])} spikes, "
            f"FR={res.mean_firing_rate_hz[0]:.2f} Hz, "
            f"sim time={res.elapsed_s:.2f}s (total {time.perf_counter() - tic:.2f}s)"
        )
    if args.experiment in ("2", "all"):
        tic = time.perf_counter()
        res = run_experiment_2(config, seed=args.seed, outdir=outdir)
        print(
            f"[experiment 2] {res.n_outputs} hidden neurons: "
            f"spikes/hidden mean={res.total_spikes.mean():.1f}, "
            f"sim time={res.elapsed_s:.2f}s (total {time.perf_counter() - tic:.2f}s)"
        )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
