"""
Reproduces all Figures (Figures 1-5) and summary Tables (Tables 3-7, A1, B1-B2)
directly from the logged CSV outputs in results/.

Usage:
    python scripts/generate_tables_and_figures.py
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_figures(results_dir: Path, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    df_final = pd.read_csv(results_dir / "alp_results_final.csv")
    df_seed = pd.read_csv(results_dir / "results_per_seed.csv")
    df_tune = pd.read_csv(results_dir / "tuning_results.csv")
    df_abl = pd.read_csv(results_dir / "ablation_results.csv")
    df_trace = pd.read_csv(results_dir / "convergence_trace_airland6_R2_s42.csv")
    df_sched6 = pd.read_csv(results_dir / "schedule_airland6_R2.csv")

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # --------------------------------------------------------------------------
    # Figure 1: Parameter Tuning & Component Ablation
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=220)

    t6 = df_tune[df_tune["Instance"] == "airland6"].reset_index(drop=True)
    t9 = df_tune[df_tune["Instance"] == "airland9"].reset_index(drop=True)
    x = np.arange(len(t6))
    w = 0.36
    axes[0].bar(x - w / 2, t6["Mean"], width=w, label="airland6 (N=30, BKS=554)", color="#1f77b4")
    axes[0].bar(x + w / 2, t9["Mean"], width=w, label="airland9 (N=100, BKS=444.1)", color="#ff7f0e")
    axes[0].axhline(554.0, color="#1f77b4", linestyle="--", linewidth=1)
    axes[0].axhline(444.1, color="#ff7f0e", linestyle="--", linewidth=1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{c}\n(W={wi},m={mi})" for c, wi, mi in zip(t6["Config"], t6["W"], t6["m"])], fontsize=8.5)
    axes[0].set_ylabel("5-Seed Mean Objective Cost")
    axes[0].set_title("(a) Parameter Sensitivity on airland6 & airland9 (R=2)")
    axes[0].legend(fontsize=8.5)

    abl8 = df_abl[df_abl["Instance"] == "airland8"].copy()
    colors = ["#2ca02c" if v == "Full VNS" else "#d62728" for v in abl8["Variant"]]
    y_pos = np.arange(len(abl8))
    axes[1].barh(y_pos, abl8["Mean"], xerr=abl8["SD"], color=colors, alpha=0.9, capsize=3)
    axes[1].axvline(1950.0, color="black", linestyle="--", linewidth=1, label="Proven BKS (1,950)")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(abl8["Variant"], fontsize=9)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("10-Seed Mean Objective Cost (± SD)")
    axes[1].set_title("(b) Component Ablation on airland8 (N=50, R=1)")
    axes[1].legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig1_tuning_ablation.png")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Figure 2: Large-Scale Optimality Gaps & BKS Attainment Rate
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=220)

    large = df_final[df_final["N"] >= 100].copy()
    insts = ["airland9", "airland10", "airland11", "airland12", "airland13"]
    x = np.arange(len(insts))
    bw = 0.25
    for idx_r, (r_val, col) in enumerate([(1, "#d62728"), (2, "#1f77b4"), (3, "#2ca02c")]):
        sub = large[large["R"] == r_val].set_index("Instance").reindex(insts)
        axes[0].bar(x + (idx_r - 1) * bw, sub["Gap_%"], width=bw, label=f"R = {r_val}", color=col)
    axes[0].axhline(0.0, color="black", linewidth=1)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(["airland9\n(N=100)", "airland10\n(N=150)", "airland11\n(N=200)", "airland12\n(N=250)", "airland13\n(N=500)"], fontsize=8.5)
    axes[0].set_ylabel("Best-of-10 Gap vs. BKS (%)")
    axes[0].set_title("(a) Best Optimality Gap on Large-Scale Instances (N=100–500)")
    axes[0].legend(fontsize=9)

    subsets = [
        ("N ≤ 50\n(R=1..3)", df_final[df_final["N"] <= 50]),
        ("N ≥ 100\n(R=1)", df_final[(df_final["N"] >= 100) & (df_final["R"] == 1)]),
        ("N ≥ 100\n(R=2)", df_final[(df_final["N"] >= 100) & (df_final["R"] == 2)]),
        ("N ≥ 100\n(R=3)", df_final[(df_final["N"] >= 100) & (df_final["R"] == 3)]),
    ]
    rates = [100.0 * (s["Gap_%"] <= 0.0).mean() for _, s in subsets]
    axes[1].bar([s[0] for s in subsets], rates, color=["#2ca02c", "#d62728", "#ff7f0e", "#2ca02c"], width=0.5)
    for i, r in enumerate(rates):
        axes[1].text(i, r + 2.5, f"{r:.1f}%", ha="center", fontweight="bold", fontsize=9)
    axes[1].set_ylim(0, 115)
    axes[1].set_ylabel("Scenarios Matching/Beating BKS (%)")
    axes[1].set_title("(b) BKS Attainment Rate by Problem Subset")

    fig.tight_layout()
    fig.savefig(figures_dir / "fig2_gaps_attainment.png")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Figure 3: CPU Runtime Scaling
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=220)

    small = df_final[df_final["N"] <= 50]
    for r_val, marker in [(1, "o"), (2, "s"), (3, "^")]:
        sub = small[small["R"] == r_val].groupby("N")["Time_s"].mean()
        axes[0].plot(sub.index, sub.values, marker=marker, linewidth=2, label=f"R = {r_val}")
    axes[0].set_xlabel("Number of Aircraft (N)")
    axes[0].set_ylabel("Mean CPU Time per Run (s)")
    axes[0].set_title("(a) Runtime Scaling on Small/Medium Instances (N = 10–50)")
    axes[0].legend()

    for r_val, marker in [(1, "o"), (2, "s"), (3, "^")]:
        sub = large[large["R"] == r_val].sort_values("N")
        axes[1].plot(sub["N"], sub["Time_s"], marker=marker, linewidth=2, label=f"R = {r_val}")
    axes[1].set_xlabel("Number of Aircraft (N)")
    axes[1].set_ylabel("Mean CPU Time per Run (s)")
    axes[1].set_title("(b) Runtime Scaling on Large-Scale Instances (N = 100–500)")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(figures_dir / "fig3_runtime_scaling.png")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Figure 4: Multi-Seed Determinism & Spread
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=220)

    zero_sd = (df_final["SD"] == 0.0).sum()
    non_zero = len(df_final) - zero_sd
    axes[0].bar(["Zero Variance\n(SD = 0.00)", "Positive Variance\n(SD > 0.00)"], [zero_sd, non_zero],
                color=["#2ca02c", "#1f77b4"], width=0.45)
    for i, val in enumerate([zero_sd, non_zero]):
        axes[0].text(i, val + 0.8, f"{val}/39 ({100*val/39:.1f}%)", ha="center", fontweight="bold")
    axes[0].set_ylim(0, 30)
    axes[0].set_ylabel("Number of Benchmark Scenarios")
    axes[0].set_title("(a) Multi-Seed Determinism Across 39 Scenarios (10 Seeds)")

    var_df = df_final[df_final["SD"] > 0.0].copy()
    var_df["Spread_%"] = 100.0 * (var_df["Mean"] - var_df["Best"]) / np.maximum(var_df["Best"], 1.0)
    var_df = var_df.sort_values("Spread_%", ascending=True)
    labels = [f"{r.Instance} (R={r.R})" for _, r in var_df.iterrows()]
    axes[1].barh(labels, var_df["Spread_%"], color="#ff7f0e")
    axes[1].set_xlabel("Mean-to-Best Relative Spread (%)")
    axes[1].set_title("(b) 10-Seed Mean-to-Best Spread on Variable Scenarios")
    axes[1].tick_params(axis="y", labelsize=8)

    fig.tight_layout()
    fig.savefig(figures_dir / "fig4_determinism_spread.png")
    plt.close(fig)

    # --------------------------------------------------------------------------
    # Figure 5: Multi-Start Convergence Trajectory & Decoded Two-Runway Schedule
    # --------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.5), dpi=220)

    for s_id, grp in df_trace.groupby("start"):
        axes[0].step(grp["iter"], grp["best_cost"], where="post", linewidth=2, label=f"Start {s_id}")
    axes[0].axhline(554.0, color="black", linestyle="--", linewidth=1, label="Proven Optimum (554.0)")
    axes[0].set_xlabel("Outer VNS Iteration")
    axes[0].set_ylabel("Incumbent Objective Cost")
    axes[0].set_title("(a) Multi-Start VNS Convergence on airland6 (R=2, Seed 42)")
    axes[0].legend()

    for r_id, marker, col in [(1, "o", "#1f77b4"), (2, "s", "#2ca02c")]:
        sub = df_sched6[df_sched6["Runway"] == r_id]
        axes[1].scatter(sub["T_i"], sub["x_i"], marker=marker, color=col, s=45, label=f"Runway {r_id} (n={len(sub)})")
    lim_max = max(df_sched6["T_i"].max(), df_sched6["x_i"].max()) + 40
    axes[1].plot([0, lim_max], [0, lim_max], "k--", linewidth=1, label="Exact Target (x_i = T_i)")
    axes[1].set_xlabel("Target Landing Time T_i (s)")
    axes[1].set_ylabel("Scheduled Touchdown Time x_i (s)")
    axes[1].set_title("(b) Decoded Two-Runway Schedule Adherence (airland6, R=2)")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(figures_dir / "fig5_convergence_schedule.png")
    plt.close(fig)


def generate_markdown_tables(results_dir: Path) -> None:
    df_final = pd.read_csv(results_dir / "alp_results_final.csv")
    df_tune = pd.read_csv(results_dir / "tuning_results.csv")
    df_abl = pd.read_csv(results_dir / "ablation_results.csv")
    df_s1 = pd.read_csv(results_dir / "schedule_airland1_R1.csv")
    df_s6 = pd.read_csv(results_dir / "schedule_airland6_R2.csv")

    lines = [
        "# Reproduced Report Tables (Generated Directly from `results/*.csv`)",
        "",
        "## Table 3: Parameter Tuning Results (`results/tuning_results.csv`)",
        df_tune.to_markdown(index=False),
        "",
        "## Table 4: Component Ablation Study (`results/ablation_results.csv`)",
        df_abl.to_markdown(index=False),
        "",
        "## Table 6: Single-Runway Revision Comparison (`airland1`–`airland8`, `R = 1`)",
        df_final[(df_final["N"] <= 50) & (df_final["R"] == 1)][
            ["Instance", "N", "Constructive", "BKS", "Best", "Mean", "SD", "Gap_%", "Time_s"]
        ].to_markdown(index=False),
        "",
        "## Table 7: Large-Scale Benchmark Results (`airland9`–`airland13`, `N = 100–500`)",
        df_final[df_final["N"] >= 100][
            ["Instance", "N", "R", "BKS", "BKS_Source", "Constructive", "Best", "Mean", "SD", "Gap_%", "Time_s"]
        ].to_markdown(index=False),
        "",
        "## Table A1: Complete 39-Scenario Results (`results/alp_results_final.csv`)",
        df_final.to_markdown(index=False),
        "",
        "## Table B1: Decoded Optimal Schedule for `airland1` (`R = 1`, Seed 42)",
        df_s1.to_markdown(index=False),
        "",
        "## Table B2: Decoded Optimal Schedule for `airland6` (`R = 2`, Seed 42)",
        df_s6.to_markdown(index=False),
        "",
    ]
    (results_dir / "reproduced_tables.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    generate_figures(root / "results", root / "figures")
    generate_markdown_tables(root / "results")
    print("Generated Figures 1-5 in figures/ and reproduced_tables.md in results/.")
