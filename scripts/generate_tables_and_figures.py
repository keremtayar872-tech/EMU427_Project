import argparse, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ORLIB_BKS = {
    "airland1": 700.0, "airland2": 1480.0, "airland3": 820.0, "airland4": 2520.0,
    "airland5": 3100.0, "airland6": 24442.0, "airland7": 1550.0, "airland8": 1950.0,
    "airland9": 5611.70, "airland10": 12292.20, "airland11": 12418.32,
    "airland12": 16122.18, "airland13": 37064.11,
}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results-dir", default="results")
    args = p.parse_args()
    df_b = pd.read_csv(os.path.join(args.results_dir, "baseline_vns_results.csv"))
    df_i = pd.read_csv(os.path.join(args.results_dir, "improved_vns_results.csv"))
    df = pd.merge(df_b, df_i, on=["instance", "n_planes"])
    df["bks"] = df["instance"].map(ORLIB_BKS)
    df["baseline_gap_pct"] = 100.0 * (df["baseline_best"] - df["bks"]) / df["bks"]
    df["improved_gap_pct"] = 100.0 * (df["improved_best"] - df["bks"]) / df["bks"]
    df.to_csv(os.path.join(args.results_dir, "summary_comparison_table.csv"), index=False, float_format="%.2f")
    df.to_latex(os.path.join(args.results_dir, "summary_comparison_table.tex"), index=False, float_format="%.2f")

    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - 0.19, df["baseline_gap_pct"], 0.38, label="Baseline VNS", color="#7f8c8d")
    ax.bar(x + 0.19, df["improved_gap_pct"], 0.38, label="Improved VNS (Coupled-Block)", color="#1f77b4")
    ax.set_xticks(x)
    ax.set_xticklabels(df["instance"], rotation=45, ha="right")
    ax.set_ylabel("Optimality Gap vs. BKS (%)")
    ax.set_title("Optimality Gap Across OR-Library Instances")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(args.results_dir, "fig1_optimality_gap.png"), dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.plot(df["instance"], df["baseline_time_s"], marker="o", label="Baseline VNS", color="#7f8c8d")
    ax.plot(df["instance"], df["improved_time_s"], marker="s", label="Improved VNS", color="#d62728")
    ax.set_xticks(x)
    ax.set_xticklabels(df["instance"], rotation=45, ha="right")
    ax.set_ylabel("Average CPU Time (s)")
    ax.set_title("Runtime Scaling Across Benchmark Instances")
    ax.legend()
    ax.grid(True, linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(args.results_dir, "fig2_runtime_comparison.png"), dpi=300)
    plt.close(fig)

if __name__ == "__main__":
    main()
