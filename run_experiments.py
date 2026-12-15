"""
Reproducible experiment orchestrator for EMU427 Term Project (Group Tayyare).
Runs baseline, parameter tuning, component ablation, convergence/schedule export,
and the full 39-scenario x 10-seed benchmark, saving all raw CSV outputs to results/.

Usage:
    python scripts/run_experiments.py --experiment all
    python scripts/run_experiments.py --experiment full
    python scripts/run_experiments.py --experiment tuning
    python scripts/run_experiments.py --experiment ablation
    python scripts/run_experiments.py --experiment baseline
    python scripts/run_experiments.py --experiment schedules
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from vns_alp import (
    run_ablation_study,
    run_constructive_baseline,
    run_convergence_and_schedules,
    run_full_benchmark,
    run_parameter_tuning,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run EMU427 VNS-ALP computational experiments.")
    parser.add_argument(
        "--experiment",
        type=str,
        default="all",
        choices=["all", "baseline", "tuning", "ablation", "schedules", "full"],
        help="Experiment suite to execute (default: all).",
    )
    parser.add_argument("--results-dir", type=str, default="results", help="Output directory for CSVs.")
    args = parser.parse_args()

    out_dir = Path(args.results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.experiment in ("all", "baseline"):
        print("\n=== [1/5] Running Constructive Baseline (39 scenarios) ===")
        run_constructive_baseline(str(out_dir / "constructive_baseline.csv"))

    if args.experiment in ("all", "schedules"):
        print("\n=== [2/5] Exporting Convergence Trace & Sample Schedules (Tables B1-B2, Fig 5) ===")
        run_convergence_and_schedules(str(out_dir))

    if args.experiment in ("all", "tuning"):
        print("\n=== [3/5] Running Parameter Tuning Grid (Table 3, Fig 1a) ===")
        run_parameter_tuning(str(out_dir / "tuning_results.csv"))

    if args.experiment in ("all", "ablation"):
        print("\n=== [4/5] Running Component Ablation Study (Table 4, Fig 1b) ===")
        run_ablation_study(str(out_dir / "ablation_results.csv"))

    if args.experiment in ("all", "full"):
        print("\n=== [5/5] Running Full 39-Scenario x 10-Seed Benchmark (Tables 5-7, A1, Figs 2-4) ===")
        run_full_benchmark(
            summary_csv=str(out_dir / "alp_results_final.csv"),
            per_seed_csv=str(out_dir / "results_per_seed.csv"),
        )


if __name__ == "__main__":
    main()
