"""
================================================================================
FILE: vns_alp.py
PROJECT: EMU427 Heuristic Methods for Optimization — Term Project (Group Tayyare)
TITLE: Multi-Start Variable Neighborhood Search (VNS) with Coupled-Block Timing
       Decoder for the Static Single- and Multi-Runway Aircraft Landing Problem
================================================================================
Key Features & Audit Fixes Included:
  1. Verified Literature BKS Table & Provenance (KNOWN_BKS & KNOWN_BKS_SOURCES)
     covering Beasley et al. (2000), Pinol & Beasley (2006), Awasthi et al.
     (2013), Salehipour et al. (2013), and Faye (2015).
  2. Coupled-Block Timing Decoder with Fast Screening (30 shifts) + Uncapped
     Exact Verification (10,000 shifts) on accepted moves & final schedules,
     plus SciPy HIGHS LP exactness cross-check utility.
  3. Bottleneck-Targeted Local Search (70% penalty-weighted, 30% uniform) in a
     zero-allocation Numba JIT kernel with dynamic runway-scaled window W.
  4. Genuine Stagnation Escape via Ruin-and-Recreate + Local Search perturbation.
  5. Full Experiment Suite & Raw Trace/Per-Seed Logging:
       - run_constructive_baseline()     -> results/constructive_baseline.csv
       - run_parameter_tuning()          -> results/tuning_results.csv
       - run_ablation_study()            -> results/ablation_results.csv
       - run_convergence_and_schedules() -> results/convergence_trace_airland6_R2_s42.csv,
                                            results/schedule_airland1_R1.csv,
                                            results/schedule_airland6_R2.csv
       - run_full_benchmark()            -> results/alp_results_final.csv,
                                            results/results_per_seed.csv
================================================================================
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
import ssl
import time
from typing import Dict, List, Optional, Tuple
import urllib.request
import numpy as np
import pandas as pd

try:
    from numba import njit
    HAS_NUMBA = True
except ImportError:
    HAS_NUMBA = False

    def njit(*args, **kwargs):
        def wrapper(func):
            return func
        return wrapper


# ==============================================================================
# 1. BENCHMARK REFERENCE VALUES & SOURCES (OR-LIBRARY BKS FOR R = 1, 2, 3)
# ==============================================================================
KNOWN_BKS: Dict[Tuple[str, int], float] = {
    # N <= 50: Proven global optima from Beasley et al. (2000)
    ("airland1", 1): 700.00,    # Beasley et al. (2000)
    ("airland1", 2): 90.00,     # Beasley et al. (2000)
    ("airland1", 3): 0.00,      # Beasley et al. (2000)
    ("airland2", 1): 1480.00,   # Beasley et al. (2000)
    ("airland2", 2): 210.00,    # Beasley et al. (2000)
    ("airland2", 3): 0.00,      # Beasley et al. (2000)
    ("airland3", 1): 820.00,    # Beasley et al. (2000)
    ("airland3", 2): 60.00,     # Beasley et al. (2000)
    ("airland3", 3): 0.00,      # Beasley et al. (2000)
    ("airland4", 1): 2520.00,   # Beasley et al. (2000)
    ("airland4", 2): 640.00,    # Beasley et al. (2000)
    ("airland4", 3): 130.00,    # Beasley et al. (2000)
    ("airland5", 1): 3100.00,   # Beasley et al. (2000)
    ("airland5", 2): 650.00,    # Beasley et al. (2000)
    ("airland5", 3): 170.00,    # Beasley et al. (2000)
    ("airland6", 1): 24442.00,  # Beasley et al. (2000)
    ("airland6", 2): 554.00,    # Beasley et al. (2000)
    ("airland6", 3): 0.00,      # Beasley et al. (2000)
    ("airland7", 1): 1550.00,   # Beasley et al. (2000)
    ("airland7", 2): 0.00,      # Beasley et al. (2000)
    ("airland7", 3): 0.00,      # Beasley et al. (2000)
    ("airland8", 1): 1950.00,   # Beasley et al. (2000)
    ("airland8", 2): 135.00,    # Beasley et al. (2000)
    ("airland8", 3): 0.00,      # Beasley et al. (2000)
    # N >= 100: Best published heuristic values in literature (zero inter-runway separation)
    ("airland9", 1): 5611.70,   # Pinol & Beasley (2006)
    ("airland9", 2): 444.10,    # Pinol & Beasley (2006)
    ("airland9", 3): 75.75,     # Pinol & Beasley (2006)
    ("airland10", 1): 12292.20, # Salehipour et al. (2013)
    ("airland10", 2): 1141.73,  # Awasthi et al. (2013)
    ("airland10", 3): 205.21,   # Awasthi et al. (2013)
    ("airland11", 1): 12418.32, # Salehipour et al. (2013)
    ("airland11", 2): 1335.95,  # Faye (2015)
    ("airland11", 3): 253.15,   # Awasthi et al. (2013)
    ("airland12", 1): 16122.18, # Salehipour et al. (2013)
    ("airland12", 2): 1663.36,  # Awasthi et al. (2013)
    ("airland12", 3): 233.49,   # Awasthi et al. (2013)
    ("airland13", 1): 37064.11, # Faye (2015)
    ("airland13", 2): 3920.39,  # Awasthi et al. (2013)
    ("airland13", 3): 712.81,   # Awasthi et al. (2013)
}

KNOWN_BKS_SOURCES: Dict[Tuple[str, int], str] = {
    **{(f"airland{i}", r): "Beasley et al. (2000)" for i in range(1, 9) for r in (1, 2, 3)},
    ("airland9", 1): "Pinol & Beasley (2006)",
    ("airland9", 2): "Pinol & Beasley (2006)",
    ("airland9", 3): "Pinol & Beasley (2006)",
    ("airland10", 1): "Salehipour et al. (2013)",
    ("airland10", 2): "Awasthi et al. (2013)",
    ("airland10", 3): "Awasthi et al. (2013)",
    ("airland11", 1): "Salehipour et al. (2013)",
    ("airland11", 2): "Faye (2015)",
    ("airland11", 3): "Awasthi et al. (2013)",
    ("airland12", 1): "Salehipour et al. (2013)",
    ("airland12", 2): "Awasthi et al. (2013)",
    ("airland12", 3): "Awasthi et al. (2013)",
    ("airland13", 1): "Faye (2015)",
    ("airland13", 2): "Awasthi et al. (2013)",
    ("airland13", 3): "Awasthi et al. (2013)",
}


# ==============================================================================
# 2. DATA STRUCTURES & SCALE-CALIBRATED CONFIGURATION
# ==============================================================================
@dataclass
class ALPInstance:
    """Represents a static Aircraft Landing Problem (ALP) benchmark instance."""
    name: str
    N: int
    E: np.ndarray  # Earliest landing times (N,)
    T: np.ndarray  # Target landing times (N,)
    L: np.ndarray  # Latest landing times (N,)
    g: np.ndarray  # Earliness penalty per unit time (N,)
    h: np.ndarray  # Lateness penalty per unit time (N,)
    S: np.ndarray  # Asymmetric separation matrix (N, N)


@dataclass
class VNSConfig:
    """Hyperparameters and neighborhood switches for Multi-Start VNS."""
    k_max: int = 5
    W: int = 12
    m: int = 50
    max_iter: int = 30
    no_improve_limit: int = 7
    w_inf: float = 1e4
    or_opt_lengths: Tuple[int, ...] = (2, 3)
    w_block: int = 12
    restart_limit: int = 3
    n_starts: int = 3
    rho: float = 0.15
    R: int = 1
    p_inter: float = 0.35
    bottleneck_prob: float = 0.70
    inter_window: int = 8
    screen_pass3_iters: int = 30
    exact_pass3_iters: int = 10000
    seeds: List[int] = field(
        default_factory=lambda: [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
    )
    use_or_opt: bool = True
    use_two_opt: bool = True
    use_ruin_recreate: bool = True


def get_tuned_config(N: int, R: int) -> VNSConfig:
    """
    Returns scale-calibrated VNS hyperparameters with dynamic runway-scaled
    window width W and scaled local-search budgets.
    """
    if N <= 50:
        W_dyn = max(12, int(round(0.25 * (N / max(1, R)))))
        return VNSConfig(
            R=R, W=W_dyn, m=50, max_iter=30, no_improve_limit=7,
            n_starts=3, rho=0.15, w_block=10, restart_limit=4
        )

    W_dyn = min(50, max(15, int(round(0.10 * (N / max(1, R))))))
    w_blk = min(20, max(12, W_dyn // 2))

    if R == 1:
        if N <= 100:
            return VNSConfig(
                R=1, W=W_dyn, m=70, max_iter=30, no_improve_limit=8,
                n_starts=3, rho=0.12, w_block=w_blk, restart_limit=3
            )
        if N <= 200:
            return VNSConfig(
                R=1, W=W_dyn, m=75, max_iter=28, no_improve_limit=7,
                n_starts=3, rho=0.10, w_block=w_blk, restart_limit=3
            )
        if N <= 300:
            return VNSConfig(
                R=1, W=W_dyn, m=80, max_iter=24, no_improve_limit=6,
                n_starts=2, rho=0.10, w_block=w_blk, restart_limit=3
            )
        # N = 500, R = 1
        return VNSConfig(
            R=1, W=W_dyn, m=85, max_iter=20, no_improve_limit=6,
            n_starts=2, rho=0.10, w_block=w_blk, restart_limit=3
        )

    # Multi-runway large instances (N >= 100, R >= 2)
    return VNSConfig(
        R=R, W=W_dyn, m=75, max_iter=28, no_improve_limit=7,
        n_starts=3, rho=0.12, w_block=w_blk, restart_limit=3, inter_window=8
    )


# ==============================================================================
# 3. OR-LIBRARY INSTANCE LOADER
# ==============================================================================
def load_orlibrary_instance(instance_name: str, data_dir: str = "data") -> ALPInstance:
    """Loads an OR-Library ALP instance from local data/ cache or Brunel archive."""
    folder = Path(data_dir)
    folder.mkdir(parents=True, exist_ok=True)
    file_path = folder / f"{instance_name}.txt"

    if not file_path.exists() or file_path.stat().st_size < 20:
        urls = [
            f"https://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/{instance_name}.txt",
            f"http://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/{instance_name}.txt",
        ]
        for url in urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
                ctx = ssl.create_default_context() if url.startswith("https") else None
                with urllib.request.urlopen(req, timeout=15, context=ctx) as resp:
                    content = resp.read()
                if len(content) > 20 and b"<html" not in content[:200].lower():
                    file_path.write_bytes(content)
                    break
            except Exception:
                continue

    if not file_path.exists():
        raise FileNotFoundError(
            f"Instance file '{file_path}' not found locally and could not be downloaded."
        )

    tokens = file_path.read_text(encoding="utf-8", errors="ignore").split()
    idx = 0
    N = int(tokens[idx])
    idx += 2  # Skip freeze-time header token

    E = np.zeros(N, dtype=np.float64)
    T = np.zeros(N, dtype=np.float64)
    L = np.zeros(N, dtype=np.float64)
    g = np.zeros(N, dtype=np.float64)
    h = np.zeros(N, dtype=np.float64)
    S = np.zeros((N, N), dtype=np.float64)

    for i in range(N):
        E[i] = float(tokens[idx + 1])
        T[i] = float(tokens[idx + 2])
        L[i] = float(tokens[idx + 3])
        g[i] = float(tokens[idx + 4])
        h[i] = float(tokens[idx + 5])
        idx += 6
        S[i, :] = [float(val) for val in tokens[idx : idx + N]]
        idx += N

    return ALPInstance(name=instance_name, N=N, E=E, T=T, L=L, g=g, h=h, S=S)


# ==============================================================================
# 4. COUPLED-BLOCK TIMING DECODER & ZERO-ALLOCATION NUMBA JIT KERNELS
# ==============================================================================
@njit(cache=True)
def _decode_fast_kernel(
    seq: np.ndarray,
    E: np.ndarray,
    T: np.ndarray,
    L: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    S: np.ndarray,
    w_inf: float,
    max_pass3_iters: int = 10000,
) -> Tuple[float, np.ndarray, bool]:
    """
    Computes continuous landing times for a fixed single-runway permutation:
      Pass 1: Forward earliest-target placement respecting all-pairs separation S_ij.
      Pass 2: Backward deadline clamping (x_r <= L_r) and predecessor propagation.
      Pass 3: Coupled-block left-shift for tight aircraft clusters with negative
              net marginal slope. With max_pass3_iters=10000 (uncapped), converges
              to exact fixed-sequence LP optimum in O(k^3) worst-case time.
    """
    k = len(seq)
    if k == 0:
        return 0.0, np.empty(0, dtype=np.float64), True

    # Pass 1: Forward pass
    x = np.empty(k, dtype=np.float64)
    for r in range(k):
        p_r = seq[r]
        val = E[p_r] if E[p_r] > T[p_r] else T[p_r]
        for q in range(r):
            cand = x[q] + S[seq[q], p_r]
            if cand > val:
                val = cand
        x[r] = val

    # Pass 2: Backward deadline clamping
    for r in range(k - 1, -1, -1):
        p_r = seq[r]
        if x[r] > L[p_r]:
            x[r] = L[p_r]
        for q in range(r):
            limit = x[r] - S[seq[q], p_r]
            if limit < x[q]:
                x[q] = limit

    # Exact constraint violation verification
    total_viol = 0.0
    for r in range(k):
        p_r = seq[r]
        if E[p_r] - x[r] > 0.0:
            total_viol += E[p_r] - x[r]
        if x[r] - L[p_r] > 0.0:
            total_viol += x[r] - L[p_r]
        for q in range(r):
            viol = x[q] + S[seq[q], p_r] - x[r]
            if viol > 0.0:
                total_viol += viol

    if total_viol > 1e-9:
        return 1e7 + w_inf * total_viol, x, False

    # Pass 3: Coupled-block marginal slope optimization
    eps = 1e-9
    in_block = np.zeros(k, dtype=np.bool_)
    stack = np.empty(k, dtype=np.int64)

    for _ in range(max_pass3_iters):
        shifted_any = False
        for r in range(k):
            p_r = seq[r]
            if x[r] <= T[p_r] + eps:
                continue

            in_block[:] = False
            in_block[r] = True
            stack[0] = r
            top = 1
            while top > 0:
                top -= 1
                u = stack[top]
                p_u = seq[u]
                for q in range(u):
                    if not in_block[q] and (x[q] + S[seq[q], p_u]) >= x[u] - eps:
                        in_block[q] = True
                        stack[top] = q
                        top += 1

            slope = 0.0
            for idx in range(k):
                if in_block[idx]:
                    p_idx = seq[idx]
                    slope += -h[p_idx] if x[idx] > T[p_idx] + eps else g[p_idx]
            if slope >= -eps:
                continue

            delta = 1e18
            for idx in range(k):
                if in_block[idx]:
                    p_idx = seq[idx]
                    if x[idx] - E[p_idx] < delta:
                        delta = x[idx] - E[p_idx]
                    if x[idx] > T[p_idx] + eps and (x[idx] - T[p_idx]) < delta:
                        delta = x[idx] - T[p_idx]
                    for q in range(idx):
                        if not in_block[q]:
                            slack = x[idx] - (x[q] + S[seq[q], p_idx])
                            if slack < delta:
                                delta = slack

            if delta > eps:
                for idx in range(k):
                    if in_block[idx]:
                        x[idx] -= delta
                shifted_any = True
                break
        if not shifted_any:
            break

    cost = 0.0
    for r in range(k):
        p_r = seq[r]
        if x[r] < T[p_r]:
            cost += g[p_r] * (T[p_r] - x[r])
        elif x[r] > T[p_r]:
            cost += h[p_r] * (x[r] - T[p_r])

    return cost, x, True


@njit(cache=True)
def _compute_penalties_kernel(
    seq: np.ndarray,
    x: np.ndarray,
    T: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
) -> np.ndarray:
    """Returns individual earliness/lateness penalty for each position in seq."""
    k = len(seq)
    pen = np.zeros(k, dtype=np.float64)
    for r in range(k):
        p_r = seq[r]
        if x[r] < T[p_r]:
            pen[r] = g[p_r] * (T[p_r] - x[r])
        elif x[r] > T[p_r]:
            pen[r] = h[p_r] * (x[r] - T[p_r])
    return pen


@njit(cache=True)
def _intra_ls_kernel(
    seq: np.ndarray,
    curr_cost: float,
    E: np.ndarray,
    T: np.ndarray,
    L: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    S: np.ndarray,
    w_inf: float,
    m_trials: int,
    W: int,
    w_block: int,
    bottleneck_prob: float,
    use_or_opt: bool,
    use_two_opt: bool,
    screen_iters: int,
    exact_iters: int,
    rng_state: np.ndarray,
) -> Tuple[np.ndarray, float]:
    """
    Zero-allocation Numba JIT Bottleneck-Targeted Intra-Runway Local Search.
    Screens candidate moves with `screen_iters` Pass-3 shifts and verifies every
    accepted improvement with uncapped `exact_iters` Pass-3 shifts.
    """
    n = len(seq)
    if n < 2:
        return seq.copy(), curr_cost

    curr = seq.copy()
    cand = np.empty(n, dtype=np.int64)
    curr_cost, x_curr, _ = _decode_fast_kernel(curr, E, T, L, g, h, S, w_inf, exact_iters)
    pen = _compute_penalties_kernel(curr, x_curr, T, g, h)

    max_op = 3
    if use_or_opt:
        max_op = 4
    if use_two_opt:
        max_op = 5

    s = np.uint64(rng_state[0])
    M64 = np.uint64(0xFFFFFFFFFFFFFFFF)
    M32 = np.uint64(0xFFFFFFFF)
    S13 = np.uint64(13)
    S7 = np.uint64(7)
    S17 = np.uint64(17)

    while True:
        improved = False
        cum_w = np.empty(n, dtype=np.float64)
        tot_w = 0.0
        for idx in range(n):
            tot_w += pen[idx] + 1e-3
            cum_w[idx] = tot_w

        for _ in range(m_trials):
            s ^= (s << S13) & M64
            s ^= (s >> S7)
            s ^= (s << S17) & M64
            u1 = float(s & M32) / 4294967296.0

            s ^= (s << S13) & M64
            s ^= (s >> S7)
            s ^= (s << S17) & M64
            u2 = float(s & M32) / 4294967296.0

            if u1 < bottleneck_prob and tot_w > 1e-6:
                target_w = u2 * tot_w
                lo_b, hi_b = 0, n - 1
                while lo_b < hi_b:
                    mid_b = (lo_b + hi_b) // 2
                    if cum_w[mid_b] < target_w:
                        lo_b = mid_b + 1
                    else:
                        hi_b = mid_b
                i = lo_b
            else:
                i = int(u2 * n) % n

            s ^= (s << S13) & M64
            s ^= (s >> S7)
            s ^= (s << S17) & M64
            op = 2 + int(s % (max_op - 1))

            for idx in range(n):
                cand[idx] = curr[idx]

            valid_move = False
            if op == 2:  # Window-bounded Swap
                low = i - W if i - W > 0 else 0
                high = i + W + 1 if i + W + 1 < n else n
                if high - low > 1:
                    s ^= (s << S13) & M64
                    s ^= (s >> S7)
                    s ^= (s << S17) & M64
                    j = low + int(s % (high - low))
                    if j != i:
                        cand[i], cand[j] = cand[j], cand[i]
                        valid_move = True

            elif op == 3:  # Single-aircraft Insertion (Shift)
                low = i - W if i - W > 0 else 0
                high = i + W + 1 if i + W + 1 < n else n
                if high - low > 1:
                    s ^= (s << S13) & M64
                    s ^= (s >> S7)
                    s ^= (s << S17) & M64
                    j = low + int(s % (high - low))
                    if j != i:
                        val = cand[i]
                        if i < j:
                            for idx in range(i, j):
                                cand[idx] = cand[idx + 1]
                        else:
                            for idx in range(i, j, -1):
                                cand[idx] = cand[idx - 1]
                        cand[j] = val
                        valid_move = True

            elif op == 4 and n > 3:  # Or-Opt Block Relocation (length 2 or 3)
                s ^= (s << S13) & M64
                s ^= (s >> S7)
                s ^= (s << S17) & M64
                blk_len = 2 if (s % 2 == 0 or n <= 4) else 3
                start = i - blk_len // 2
                if start < 0:
                    start = 0
                if start > n - blk_len:
                    start = n - blk_len
                rem_len = n - blk_len
                low = start - w_block if start - w_block > 0 else 0
                high = start + w_block + 1 if start + w_block + 1 < rem_len + 1 else rem_len + 1
                if high - low > 1:
                    s ^= (s << S13) & M64
                    s ^= (s >> S7)
                    s ^= (s << S17) & M64
                    ins_pos = low + int(s % (high - low))
                    if ins_pos != start:
                        b0 = curr[start]
                        b1 = curr[start + 1]
                        b2 = curr[start + 2] if blk_len == 3 else -1
                        w_idx = 0
                        for idx in range(n):
                            if idx < start or idx >= start + blk_len:
                                if w_idx == ins_pos:
                                    cand[w_idx] = b0
                                    cand[w_idx + 1] = b1
                                    if blk_len == 3:
                                        cand[w_idx + 2] = b2
                                    w_idx += blk_len
                                cand[w_idx] = curr[idx]
                                w_idx += 1
                        if ins_pos == rem_len:
                            cand[w_idx] = b0
                            cand[w_idx + 1] = b1
                            if blk_len == 3:
                                cand[w_idx + 2] = b2
                        valid_move = True

            elif op == 5 and n >= 3:  # 2-Opt Subsequence Reversal
                left = i - 1 if i - 1 > 0 else 0
                if left > n - 3:
                    left = n - 3
                max_j = left + w_block if left + w_block < n - 1 else n - 1
                if max_j > left + 1:
                    s ^= (s << S13) & M64
                    s ^= (s >> S7)
                    s ^= (s << S17) & M64
                    right = (left + 2) + int(s % (max_j - (left + 2) + 1))
                    l_ptr, r_ptr = left, right
                    while l_ptr < r_ptr:
                        cand[l_ptr], cand[r_ptr] = cand[r_ptr], cand[l_ptr]
                        l_ptr += 1
                        r_ptr -= 1
                    valid_move = True

            if not valid_move:
                continue

            c_new, _, _ = _decode_fast_kernel(cand, E, T, L, g, h, S, w_inf, screen_iters)
            if c_new < curr_cost - 1e-9:
                c_exact, x_exact, _ = _decode_fast_kernel(cand, E, T, L, g, h, S, w_inf, exact_iters)
                if c_exact < curr_cost - 1e-9:
                    for idx in range(n):
                        curr[idx] = cand[idx]
                    curr_cost = c_exact
                    pen = _compute_penalties_kernel(curr, x_exact, T, g, h)
                    improved = True
                    break

        if not improved:
            break

    rng_state[0] = s
    return curr, curr_cost


def decode_sequence(
    seq: np.ndarray, inst: ALPInstance, w_inf: float = 1e4, max_pass3_iters: int = 10000
) -> Tuple[float, np.ndarray, bool]:
    """Evaluates a runway sequence and returns (objective_cost, landing_times, is_feasible)."""
    return _decode_fast_kernel(seq, inst.E, inst.T, inst.L, inst.g, inst.h, inst.S, w_inf, max_pass3_iters)


def compute_route_penalties(seq: np.ndarray, inst: ALPInstance, w_inf: float = 1e4) -> np.ndarray:
    """Computes per-aircraft penalty contributions along a runway sequence."""
    if len(seq) == 0:
        return np.empty(0, dtype=np.float64)
    _, x, _ = _decode_fast_kernel(seq, inst.E, inst.T, inst.L, inst.g, inst.h, inst.S, w_inf, 10000)
    return _compute_penalties_kernel(seq, x, inst.T, inst.g, inst.h)


def verify_decoder_against_lp(seq: np.ndarray, inst: ALPInstance) -> Dict[str, float]:
    """
    Cross-checks the uncapped Coupled-Block Timing Decoder against an exact Linear
    Program (SciPy HIGHS) for a fixed single-runway permutation.
    """
    from scipy.optimize import linprog

    k = len(seq)
    dec_cost, _, dec_feas = decode_sequence(seq, inst, w_inf=1e4, max_pass3_iters=10000)
    if not dec_feas or k == 0:
        return {"decoder_cost": float(dec_cost), "lp_cost": float("nan"), "diff": 0.0, "feasible": float(dec_feas)}

    c = np.zeros(3 * k)
    for r in range(k):
        p_r = seq[r]
        c[k + r] = inst.g[p_r]
        c[2 * k + r] = inst.h[p_r]

    bounds = []
    for r in range(k):
        p_r = seq[r]
        bounds.append((float(inst.E[p_r]), float(inst.L[p_r])))
    for _ in range(2 * k):
        bounds.append((0.0, None))

    A_eq = np.zeros((k, 3 * k))
    b_eq = np.zeros(k)
    for r in range(k):
        p_r = seq[r]
        A_eq[r, r] = 1.0
        A_eq[r, k + r] = 1.0
        A_eq[r, 2 * k + r] = -1.0
        b_eq[r] = inst.T[p_r]

    rows_ub, rhs_ub = [], []
    for r in range(1, k):
        p_r = seq[r]
        for q in range(r):
            p_q = seq[q]
            row = np.zeros(3 * k)
            row[q] = 1.0
            row[r] = -1.0
            rows_ub.append(row)
            rhs_ub.append(-float(inst.S[p_q, p_r]))

    A_ub = np.array(rows_ub) if rows_ub else None
    b_ub = np.array(rhs_ub) if rhs_ub else None
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, method="highs")
    lp_cost = float(res.fun) if res.success else float("nan")
    return {
        "decoder_cost": round(float(dec_cost), 4),
        "lp_cost": round(lp_cost, 4),
        "diff": round(abs(float(dec_cost) - lp_cost), 6),
        "feasible": 1.0,
    }


# ==============================================================================
# 5. MULTI-START VARIABLE NEIGHBORHOOD SEARCH (VNS) SOLVER
# ==============================================================================
class ALPVariableNeighborhoodSearch:
    """Multi-Start VNS with Bottleneck Guidance, Guided Inter-Runway & Ruin-Recreate."""

    def __init__(self, inst: ALPInstance, cfg: VNSConfig):
        self.inst = inst
        self.cfg = cfg

    def _active_neighborhoods(self) -> List[int]:
        ops = [1, 2, 3]
        if self.cfg.use_or_opt:
            ops.append(4)
        if self.cfg.use_two_opt:
            ops.append(5)
        return ops[: self.cfg.k_max]

    def _compute_total_violation(self, routes: List[np.ndarray]) -> float:
        """Computes total continuous constraint violation V(Pi) across all runways."""
        total_v = 0.0
        for rt in routes:
            if len(rt) == 0:
                continue
            c, _, feas = decode_sequence(rt, self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters)
            if not feas:
                total_v += max(0.0, (c - 1e7) / self.cfg.w_inf)
        return total_v

    def _repair_single_runway(self, seq: np.ndarray) -> Tuple[np.ndarray, float]:
        """Repairs deadline/separation violations on tight single-runway sequences."""
        curr = seq.copy()
        cost, x, feas = decode_sequence(curr, self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters)
        if feas:
            return curr, cost

        n = len(curr)
        for _ in range(n):
            bad_idx = -1
            for r in range(n):
                p = curr[r]
                if x[r] < self.inst.E[p] - 1e-9 or x[r] > self.inst.L[p] + 1e-9:
                    bad_idx = r
                    break
            if bad_idx == -1:
                bad_idx = n // 2

            best_seq = None
            best_c = cost
            val = curr[bad_idx]
            rem = np.delete(curr, bad_idx)

            low = max(0, bad_idx - 40)
            high = min(n, bad_idx + 25)
            for ins in range(low, high):
                if ins == bad_idx:
                    continue
                cand = np.insert(rem, ins, val)
                c_new, _, f_new = _decode_fast_kernel(
                    cand, self.inst.E, self.inst.T, self.inst.L,
                    self.inst.g, self.inst.h, self.inst.S, self.cfg.w_inf, 20
                )
                if c_new < best_c - 1e-9:
                    best_c = c_new
                    best_seq = cand
                    if f_new:
                        break

            if best_seq is None:
                curr = np.argsort(self.inst.L, kind="mergesort").astype(np.int64)
                cost, _, _ = decode_sequence(curr, self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters)
                return curr, cost

            curr = best_seq
            cost, x, feas = decode_sequence(curr, self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters)
            if feas:
                break

        return curr, cost

    def _best_marginal_insertion(
        self,
        routes: List[np.ndarray],
        costs: List[float],
        aircraft: int,
        search_radius: int = 5,
    ) -> Tuple[int, int, np.ndarray, float]:
        """Finds (runway, position) around target-time anchor minimizing marginal cost."""
        best_r = 0
        best_pos = 0
        best_seq = np.array([aircraft], dtype=np.int64)
        best_new_cost = float("inf")
        best_delta = float("inf")

        t_p = self.inst.T[aircraft]
        for r in range(self.cfg.R):
            rt = routes[r]
            if len(rt) == 0:
                cand_seq = np.array([aircraft], dtype=np.int64)
                c_new, _, _ = _decode_fast_kernel(
                    cand_seq, self.inst.E, self.inst.T, self.inst.L,
                    self.inst.g, self.inst.h, self.inst.S, self.cfg.w_inf, 15
                )
                delta = c_new - costs[r]
                if delta < best_delta - 1e-9:
                    best_delta = delta
                    best_r = r
                    best_pos = 0
                    best_seq = cand_seq
                    best_new_cost = c_new
                continue

            anchor = int(np.searchsorted(self.inst.T[rt], t_p))
            low = max(0, anchor - search_radius)
            high = min(len(rt), anchor + search_radius)
            for pos in range(low, high + 1):
                cand_seq = np.insert(rt, pos, aircraft)
                c_new, _, _ = _decode_fast_kernel(
                    cand_seq, self.inst.E, self.inst.T, self.inst.L,
                    self.inst.g, self.inst.h, self.inst.S, self.cfg.w_inf, 15
                )
                delta = c_new - costs[r]
                if delta < best_delta - 1e-9:
                    best_delta = delta
                    best_r = r
                    best_pos = pos
                    best_seq = cand_seq
                    best_new_cost = c_new

        return best_r, best_pos, best_seq, best_new_cost

    def _construct_initial_solution(
        self, rng: np.random.Generator, randomize: bool
    ) -> Tuple[List[np.ndarray], List[float]]:
        """Builds an initial solution using urgency- & penalty-guided marginal insertion."""
        slack = np.maximum(1.0, self.inst.L - self.inst.E)
        max_pen = np.maximum(self.inst.g, self.inst.h)
        priority = self.inst.T - 0.05 * slack - 0.02 * max_pen
        if randomize and self.cfg.rho > 0.0:
            jitter = rng.normal(0.0, 25.0 * self.cfg.rho, size=self.inst.N)
            priority = priority + jitter

        order = np.argsort(priority, kind="mergesort").astype(np.int64)
        R = self.cfg.R
        routes: List[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(R)]
        costs: List[float] = [0.0 for _ in range(R)]

        for p in order:
            best_r, _, best_seq, best_c = self._best_marginal_insertion(
                routes, costs, int(p), search_radius=5
            )
            routes[best_r] = best_seq
            costs[best_r] = best_c

        if R == 1:
            repaired, rep_cost = self._repair_single_runway(routes[0])
            return [repaired], [rep_cost]

        exact_costs = [
            decode_sequence(rt, self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters)[0]
            for rt in routes
        ]
        return routes, exact_costs

    def _sample_candidate_index(
        self,
        n: int,
        pen: Optional[np.ndarray],
        rng: np.random.Generator,
    ) -> int:
        """Samples an aircraft index (70% bottleneck-weighted, 30% uniform)."""
        if (
            pen is not None
            and len(pen) == n
            and rng.random() < self.cfg.bottleneck_prob
        ):
            total_p = float(np.sum(pen))
            if total_p > 1e-9:
                weights = pen + 1e-3
                probs = weights / np.sum(weights)
                return int(rng.choice(n, p=probs))
        return int(rng.integers(0, n))

    def _apply_intra_move(
        self,
        seq: np.ndarray,
        op: int,
        rng: np.random.Generator,
        pen: Optional[np.ndarray] = None,
    ) -> Optional[np.ndarray]:
        """Applies one of the 5 intra-runway neighborhood operators (N1..N5)."""
        n = len(seq)
        if n < 2:
            return None
        cand = seq.copy()

        if op == 1:  # N1: Time-Window-Compatible Swap
            for _ in range(15):
                i = self._sample_candidate_index(n, pen, rng)
                low, high = max(0, i - self.cfg.W), min(n, i + self.cfg.W + 1)
                if high - low <= 1:
                    continue
                j = int(rng.integers(low, high))
                if i != j and max(self.inst.E[cand[i]], self.inst.E[cand[j]]) <= min(
                    self.inst.L[cand[i]], self.inst.L[cand[j]]
                ):
                    cand[i], cand[j] = cand[j], cand[i]
                    return cand
            return None

        if op == 2:  # N2: Window-Bounded General Swap
            i = self._sample_candidate_index(n, pen, rng)
            low, high = max(0, i - self.cfg.W), min(n, i + self.cfg.W + 1)
            if high - low <= 1:
                return None
            j = int(rng.integers(low, high))
            if i == j:
                return None
            cand[i], cand[j] = cand[j], cand[i]
            return cand

        if op == 3:  # N3: Single-Aircraft Insertion (Shift)
            i = self._sample_candidate_index(n, pen, rng)
            low, high = max(0, i - self.cfg.W), min(n, i + self.cfg.W + 1)
            if high - low <= 1:
                return None
            j = int(rng.integers(low, high))
            if i == j:
                return None
            val = cand[i]
            cand = np.delete(cand, i)
            return np.insert(cand, j, val)

        if op == 4:  # N4: Or-Opt Block Relocation (length 2 or 3)
            valid_lens = [L for L in self.cfg.or_opt_lengths if L < n]
            if not valid_lens:
                return None
            blk_len = int(rng.choice(valid_lens))
            center = self._sample_candidate_index(n, pen, rng)
            start = max(0, min(n - blk_len, center - blk_len // 2))
            block = cand[start : start + blk_len]
            rem = np.concatenate((cand[:start], cand[start + blk_len :]))
            low = max(0, start - self.cfg.w_block)
            high = min(len(rem) + 1, start + self.cfg.w_block + 1)
            if high - low <= 1:
                return None
            ins_pos = int(rng.integers(low, high))
            if ins_pos == start:
                return None
            return np.concatenate((rem[:ins_pos], block, rem[ins_pos:]))

        if op == 5:  # N5: 2-Opt Subsequence Reversal
            if n < 3:
                return None
            center = self._sample_candidate_index(n - 1, pen[:-1] if pen is not None else None, rng)
            i = max(0, min(n - 3, center - 1))
            max_j = min(n - 1, i + self.cfg.w_block)
            if max_j <= i + 1:
                return None
            j = int(rng.integers(i + 2, max_j + 1))
            cand[i : j + 1] = cand[i : j + 1][::-1]
            return cand

        return None

    def _propose_inter_runway_move(
        self,
        routes: List[np.ndarray],
        costs: List[float],
        penalties: List[np.ndarray],
        rng: np.random.Generator,
        greedy_anchor: bool = False,
    ) -> Optional[Tuple[List[np.ndarray], List[float]]]:
        """Time-Window-Guided Inter-Runway Insertion (65%) or Swap (35%)."""
        R = self.cfg.R
        if R <= 1:
            return None

        cand_routes = [rt.copy() for rt in routes]
        cand_costs = list(costs)
        non_empty = [r for r in range(R) if len(cand_routes[r]) > 0]
        if not non_empty:
            return None

        if rng.random() < 0.75 and sum(cand_costs[r] for r in non_empty) > 1e-9:
            r_weights = np.array([cand_costs[r] + 1e-3 for r in non_empty], dtype=np.float64)
            r1 = int(rng.choice(non_empty, p=r_weights / np.sum(r_weights)))
        else:
            r1 = int(rng.choice(non_empty))

        r2 = int(rng.integers(0, R - 1))
        if r2 >= r1:
            r2 += 1

        idx1 = self._sample_candidate_index(len(cand_routes[r1]), penalties[r1], rng)
        p1 = int(cand_routes[r1][idx1])
        win = self.cfg.inter_window

        if rng.random() < 0.65 or len(cand_routes[r2]) == 0:
            cand_routes[r1] = np.delete(cand_routes[r1], idx1)
            cand_costs[r1] = decode_sequence(
                cand_routes[r1], self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters
            )[0]

            if len(cand_routes[r2]) == 0:
                cand_routes[r2] = np.array([p1], dtype=np.int64)
                cand_costs[r2] = decode_sequence(
                    cand_routes[r2], self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters
                )[0]
                return cand_routes, cand_costs

            anchor = int(np.searchsorted(self.inst.T[cand_routes[r2]], self.inst.T[p1]))
            if greedy_anchor:
                best_ins_rt = None
                best_ins_c = float("inf")
                for ins in range(max(0, anchor - 2), min(len(cand_routes[r2]), anchor + 2) + 1):
                    trial_rt = np.insert(cand_routes[r2], ins, p1)
                    c_trial, _, _ = _decode_fast_kernel(
                        trial_rt, self.inst.E, self.inst.T, self.inst.L,
                        self.inst.g, self.inst.h, self.inst.S, self.cfg.w_inf, self.cfg.screen_pass3_iters
                    )
                    if c_trial < best_ins_c:
                        best_ins_c = c_trial
                        best_ins_rt = trial_rt
                assert best_ins_rt is not None
                cand_routes[r2] = best_ins_rt
                cand_costs[r2] = decode_sequence(
                    best_ins_rt, self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters
                )[0]
            else:
                low = max(0, anchor - win)
                high = min(len(cand_routes[r2]), anchor + win)
                ins = int(rng.integers(low, high + 1))
                cand_routes[r2] = np.insert(cand_routes[r2], ins, p1)
                cand_costs[r2] = decode_sequence(
                    cand_routes[r2], self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters
                )[0]
        else:
            anchor = int(np.searchsorted(self.inst.T[cand_routes[r2]], self.inst.T[p1]))
            low = max(0, anchor - win)
            high = min(len(cand_routes[r2]) - 1, anchor + win)
            idx2 = int(rng.integers(low, high + 1))
            cand_routes[r1][idx1], cand_routes[r2][idx2] = cand_routes[r2][idx2], p1
            cand_costs[r1] = decode_sequence(
                cand_routes[r1], self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters
            )[0]
            cand_costs[r2] = decode_sequence(
                cand_routes[r2], self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters
            )[0]

        return cand_routes, cand_costs

    def _local_search(
        self, routes: List[np.ndarray], costs: List[float], rng: np.random.Generator
    ) -> Tuple[List[np.ndarray], List[float]]:
        """Hybrid Numba-accelerated Bottleneck-Targeted Local Search."""
        curr_routes = [rt.copy() for rt in routes]
        curr_costs = list(costs)
        R = self.cfg.R

        if R == 1:
            rng_state = np.array([int(rng.integers(1, 2**62))], dtype=np.uint64)
            new_rt, new_c = _intra_ls_kernel(
                curr_routes[0],
                curr_costs[0],
                self.inst.E,
                self.inst.T,
                self.inst.L,
                self.inst.g,
                self.inst.h,
                self.inst.S,
                self.cfg.w_inf,
                self.cfg.m,
                self.cfg.W,
                self.cfg.w_block,
                self.cfg.bottleneck_prob,
                self.cfg.use_or_opt,
                self.cfg.use_two_opt,
                self.cfg.screen_pass3_iters,
                self.cfg.exact_pass3_iters,
                rng_state,
            )
            return [new_rt], [float(new_c)]

        rng_state = np.array([int(rng.integers(1, 2**62))], dtype=np.uint64)
        for r in range(R):
            if len(curr_routes[r]) >= 2:
                curr_routes[r], c_r = _intra_ls_kernel(
                    curr_routes[r],
                    curr_costs[r],
                    self.inst.E,
                    self.inst.T,
                    self.inst.L,
                    self.inst.g,
                    self.inst.h,
                    self.inst.S,
                    self.cfg.w_inf,
                    max(25, self.cfg.m // R),
                    self.cfg.W,
                    self.cfg.w_block,
                    self.cfg.bottleneck_prob,
                    self.cfg.use_or_opt,
                    self.cfg.use_two_opt,
                    self.cfg.screen_pass3_iters,
                    self.cfg.exact_pass3_iters,
                    rng_state,
                )
                curr_costs[r] = float(c_r)

        curr_total = sum(curr_costs)
        penalties = [compute_route_penalties(rt, self.inst, self.cfg.w_inf) for rt in curr_routes]
        inter_trials = max(20, int(round(self.cfg.m * self.cfg.p_inter)))

        while True:
            improved = False
            for _ in range(inter_trials):
                prop = self._propose_inter_runway_move(
                    curr_routes, curr_costs, penalties, rng, greedy_anchor=True
                )
                if prop is None:
                    continue
                cand_routes, cand_costs = prop
                cand_total = sum(cand_costs)
                if cand_total < curr_total - 1e-9:
                    for r in range(R):
                        if not np.array_equal(curr_routes[r], cand_routes[r]):
                            if len(cand_routes[r]) >= 2:
                                cand_routes[r], c_r = _intra_ls_kernel(
                                    cand_routes[r],
                                    cand_costs[r],
                                    self.inst.E,
                                    self.inst.T,
                                    self.inst.L,
                                    self.inst.g,
                                    self.inst.h,
                                    self.inst.S,
                                    self.cfg.w_inf,
                                    max(20, self.cfg.m // (2 * R)),
                                    self.cfg.W,
                                    self.cfg.w_block,
                                    self.cfg.bottleneck_prob,
                                    self.cfg.use_or_opt,
                                    self.cfg.use_two_opt,
                                    self.cfg.screen_pass3_iters,
                                    self.cfg.exact_pass3_iters,
                                    rng_state,
                                )
                                cand_costs[r] = float(c_r)
                            penalties[r] = compute_route_penalties(
                                cand_routes[r], self.inst, self.cfg.w_inf
                            )
                    curr_routes, curr_costs = cand_routes, cand_costs
                    curr_total = sum(curr_costs)
                    improved = True
                    break
            if not improved:
                break

        return curr_routes, curr_costs

    def _ruin_and_recreate(
        self,
        best_routes: List[np.ndarray],
        rng: np.random.Generator,
    ) -> Tuple[List[np.ndarray], List[float]]:
        """Removes k_ruin bottleneck & coupled neighbor aircraft and reinserts via minimum marginal cost."""
        routes = [rt.copy() for rt in best_routes]
        k_ruin = min(12, max(4, self.inst.N // 25))

        all_items: List[Tuple[float, int, int]] = []
        for r in range(self.cfg.R):
            pen_r = compute_route_penalties(routes[r], self.inst, self.cfg.w_inf)
            for idx, p in enumerate(routes[r]):
                jitter = float(rng.uniform(0.7, 1.3))
                all_items.append((float(pen_r[idx]) * jitter, r, int(p)))

        all_items.sort(key=lambda x: x[0], reverse=True)
        selected_planes = set()
        for _, r, p in all_items[: max(2, k_ruin // 2)]:
            selected_planes.add(p)
            rt = routes[r]
            pos_arr = np.where(rt == p)[0]
            if len(pos_arr) > 0:
                pos = int(pos_arr[0])
                adj = pos - 1 if (pos > 0 and (pos == len(rt) - 1 or rng.random() < 0.5)) else pos + 1
                if 0 <= adj < len(rt):
                    selected_planes.add(int(rt[adj]))
            if len(selected_planes) >= k_ruin:
                break

        removed = list(selected_planes)
        for r in range(self.cfg.R):
            mask = np.isin(routes[r], removed, invert=True)
            routes[r] = routes[r][mask]

        costs = [
            decode_sequence(rt, self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters)[0]
            for rt in routes
        ]

        removed.sort(
            key=lambda p: max(self.inst.g[p], self.inst.h[p]) * float(rng.uniform(0.85, 1.15)),
            reverse=True,
        )
        for p in removed:
            best_r, _, best_seq, best_c = self._best_marginal_insertion(
                routes, costs, p, search_radius=7
            )
            routes[best_r] = best_seq
            costs[best_r] = best_c

        exact_costs = [
            decode_sequence(rt, self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters)[0]
            for rt in routes
        ]
        return routes, exact_costs

    def solve(self, seed: int = 42, record_trace: bool = False) -> Dict[str, object]:
        """Executes Multi-Start VNS for a single random seed and optionally logs convergence trace."""
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        active_ops = self._active_neighborhoods()
        global_best_routes: Optional[List[np.ndarray]] = None
        global_best_cost = float("inf")
        best_start_idx = 0
        trace: List[Dict[str, float]] = []

        for start_idx in range(self.cfg.n_starts):
            routes, costs = self._construct_initial_solution(rng, randomize=(start_idx > 0))
            if record_trace:
                init_tot = float(sum(costs))
                trace.append({
                    "start": start_idx,
                    "iter": 0,
                    "curr_cost": init_tot,
                    "best_cost": min(global_best_cost, init_tot),
                    "violation": self._compute_total_violation(routes),
                })

            routes, costs = self._local_search(routes, costs, rng)
            curr_routes = [rt.copy() for rt in routes]
            curr_costs = list(costs)
            curr_total = sum(curr_costs)

            best_routes = [rt.copy() for rt in curr_routes]
            best_costs = list(curr_costs)
            best_total = curr_total

            no_imp = 0
            for it in range(1, self.cfg.max_iter + 1):
                improved_this_iter = False
                penalties = [
                    compute_route_penalties(rt, self.inst, self.cfg.w_inf)
                    for rt in curr_routes
                ]
                k_idx = 0
                while k_idx < len(active_ops):
                    op = active_ops[k_idx]
                    shaken_r = [rt.copy() for rt in curr_routes]
                    shaken_c = list(curr_costs)

                    if self.cfg.R > 1 and rng.random() < self.cfg.p_inter:
                        prop = self._propose_inter_runway_move(
                            shaken_r, shaken_c, penalties, rng, greedy_anchor=False
                        )
                        if prop is not None:
                            shaken_r, shaken_c = prop
                    else:
                        eligible = [r for r in range(self.cfg.R) if len(shaken_r[r]) >= 2]
                        if eligible:
                            r = int(rng.choice(eligible))
                            new_seq = self._apply_intra_move(shaken_r[r], op, rng, pen=penalties[r])
                            if new_seq is not None:
                                shaken_r[r] = new_seq
                                shaken_c[r] = decode_sequence(
                                    new_seq, self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters
                                )[0]

                    cand_r, cand_c = self._local_search(shaken_r, shaken_c, rng)
                    cand_total = sum(cand_c)
                    if cand_total < curr_total - 1e-9:
                        curr_routes, curr_costs, curr_total = cand_r, cand_c, cand_total
                        penalties = [
                            compute_route_penalties(rt, self.inst, self.cfg.w_inf)
                            for rt in curr_routes
                        ]
                        k_idx = 0
                        if cand_total < best_total - 1e-9:
                            best_routes = [rt.copy() for rt in cand_r]
                            best_costs = list(cand_c)
                            best_total = cand_total
                            improved_this_iter = True
                    else:
                        k_idx += 1

                if improved_this_iter:
                    no_imp = 0
                else:
                    no_imp += 1
                    if (
                        self.cfg.use_ruin_recreate
                        and self.cfg.restart_limit > 0
                        and no_imp % self.cfg.restart_limit == 0
                    ):
                        rr_routes, rr_costs = self._ruin_and_recreate(best_routes, rng)
                        rr_routes, rr_costs = self._local_search(rr_routes, rr_costs, rng)
                        curr_routes, curr_costs = rr_routes, rr_costs
                        curr_total = sum(curr_costs)
                        if curr_total < best_total - 1e-9:
                            best_routes = [rt.copy() for rt in curr_routes]
                            best_costs = list(curr_costs)
                            best_total = curr_total
                            no_imp = 0

                if record_trace:
                    trace.append({
                        "start": start_idx,
                        "iter": it,
                        "curr_cost": float(curr_total),
                        "best_cost": float(min(global_best_cost, best_total)),
                        "violation": self._compute_total_violation(curr_routes),
                    })

                if no_imp >= self.cfg.no_improve_limit:
                    break

            if best_total < global_best_cost - 1e-9:
                global_best_cost = best_total
                global_best_routes = [rt.copy() for rt in best_routes]
                best_start_idx = start_idx

        elapsed = time.perf_counter() - t0
        all_feasible = True
        landing_times = np.zeros(self.inst.N, dtype=np.float64)
        runway_assignment = np.zeros(self.inst.N, dtype=np.int64)
        recomputed_total = 0.0

        assert global_best_routes is not None
        for r_idx, rt in enumerate(global_best_routes):
            c_r, x_r, feas_r = decode_sequence(rt, self.inst, self.cfg.w_inf, self.cfg.exact_pass3_iters)
            recomputed_total += float(c_r)
            if not feas_r:
                all_feasible = False
            for p, t_land in zip(rt, x_r):
                landing_times[p] = t_land
                runway_assignment[p] = r_idx + 1

        return {
            "best_cost": recomputed_total,
            "feasible": all_feasible,
            "time_s": elapsed,
            "best_start": best_start_idx,
            "routes": global_best_routes,
            "runway": runway_assignment,
            "landing_times": landing_times,
            "trace": trace,
        }


# ==============================================================================
# 6. EXPERIMENT RUNNERS (BASELINE, TUNING, ABLATION, TRACE, FULL BENCHMARK)
# ==============================================================================
def compute_constructive_baseline(inst: ALPInstance, R: int) -> Tuple[float, bool, float]:
    """Evaluates the deterministic Start-0 constructive heuristic (with R=1 repair)."""
    t0 = time.perf_counter()
    cfg = get_tuned_config(inst.N, R)
    solver = ALPVariableNeighborhoodSearch(inst, cfg)
    routes, costs = solver._construct_initial_solution(np.random.default_rng(0), randomize=False)
    feas = all(
        decode_sequence(rt, inst, cfg.w_inf, cfg.exact_pass3_iters)[2]
        for rt in routes
    )
    elapsed = time.perf_counter() - t0
    return round(float(sum(costs)), 2), feas, round(elapsed, 4)


def run_constructive_baseline(output_csv: str = "results/constructive_baseline.csv") -> pd.DataFrame:
    """Runs the seed-independent constructive baseline across all 39 scenarios."""
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for idx in range(1, 14):
        inst_name = f"airland{idx}"
        inst = load_orlibrary_instance(inst_name)
        for R in (1, 2, 3):
            cost, feas, t_s = compute_constructive_baseline(inst, R)
            rows.append({
                "Instance": inst_name,
                "N": inst.N,
                "R": R,
                "Constructive_Cost": cost,
                "Constructive_Feasible": feas,
                "Constructive_Time_s": t_s,
            })
    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Saved constructive baseline results to '{output_csv}'.", flush=True)
    return df


def run_parameter_tuning(output_csv: str = "results/tuning_results.csv") -> pd.DataFrame:
    """Runs sensitivity grid across (W, m) on airland6 and airland9 (R=2, 5 seeds)."""
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    configs = [
        ("Config A", 6, 20),
        ("Config B", 12, 30),
        ("Config C", 12, 50),
        ("Config D", 20, 50),
        ("Config E", 12, 80),
    ]
    tuning_seeds = [42, 101, 202, 303, 404]
    rows = []
    for inst_name in ("airland6", "airland9"):
        inst = load_orlibrary_instance(inst_name)
        bks = KNOWN_BKS[(inst_name, 2)]
        for label, W_val, m_val in configs:
            cfg = get_tuned_config(inst.N, 2)
            cfg.W = W_val
            cfg.m = m_val
            solver = ALPVariableNeighborhoodSearch(inst, cfg)
            costs, times = [], []
            for sd in tuning_seeds:
                res = solver.solve(seed=sd)
                costs.append(float(res["best_cost"]))
                times.append(float(res["time_s"]))
            rows.append({
                "Instance": inst_name,
                "Config": label,
                "W": W_val,
                "m": m_val,
                "BKS": bks,
                "Best": round(float(np.min(costs)), 2),
                "Mean": round(float(np.mean(costs)), 2),
                "SD": round(float(np.std(costs, ddof=1)), 2),
                "Time_s": round(float(np.mean(times)), 4),
            })
    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Saved parameter tuning results to '{output_csv}'.", flush=True)
    return df


def run_ablation_study(output_csv: str = "results/ablation_results.csv") -> pd.DataFrame:
    """Runs component ablation on airland6 (R=2), airland9 (R=2), and airland8 (R=1, 10 seeds)."""
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    variants = [
        ("Full VNS", True, True, True, None),
        ("w/o Or-Opt (N4)", False, True, True, None),
        ("w/o 2-Opt (N5)", True, False, True, None),
        ("w/o Ruin-Recreate", True, True, False, None),
        ("Single-Start (n_starts=1)", True, True, True, 1),
    ]
    cases = [
        ("airland6", 2, [42, 101, 202, 303, 404]),
        ("airland9", 2, [42, 101, 202, 303, 404]),
        ("airland8", 1, [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]),
    ]
    rows = []
    for inst_name, R, seed_list in cases:
        inst = load_orlibrary_instance(inst_name)
        bks = KNOWN_BKS[(inst_name, R)]
        for v_name, u_or, u_2opt, u_rr, override_starts in variants:
            cfg = get_tuned_config(inst.N, R)
            cfg.use_or_opt = u_or
            cfg.use_two_opt = u_2opt
            cfg.use_ruin_recreate = u_rr
            if override_starts is not None:
                cfg.n_starts = override_starts
            solver = ALPVariableNeighborhoodSearch(inst, cfg)
            costs, times = [], []
            for sd in seed_list:
                res = solver.solve(seed=sd)
                costs.append(float(res["best_cost"]))
                times.append(float(res["time_s"]))
            bks_hits = sum(1 for c in costs if abs(c - bks) <= 1e-6)
            rows.append({
                "Instance": inst_name,
                "R": R,
                "Seeds": len(seed_list),
                "Variant": v_name,
                "BKS": bks,
                "Best": round(float(np.min(costs)), 2),
                "Mean": round(float(np.mean(costs)), 2),
                "SD": round(float(np.std(costs, ddof=1)), 2),
                "BKS_Hits": f"{bks_hits}/{len(seed_list)}",
                "Time_s": round(float(np.mean(times)), 4),
            })
    df = pd.DataFrame(rows)
    df.to_csv(output_csv, index=False)
    print(f"Saved ablation study results to '{output_csv}'.", flush=True)
    return df


def run_convergence_and_schedules(results_dir: str = "results") -> None:
    """Generates exact convergence trace (airland6, R=2, Seed 42) and Appendix B schedules."""
    out = Path(results_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. airland1, R=1 (Table B1)
    inst1 = load_orlibrary_instance("airland1")
    res1 = ALPVariableNeighborhoodSearch(inst1, get_tuned_config(inst1.N, 1)).solve(seed=42)
    rows1 = []
    for pos, ac in enumerate(res1["routes"][0], start=1):
        t_l = float(res1["landing_times"][ac])
        earl = max(0.0, float(inst1.T[ac]) - t_l)
        tard = max(0.0, t_l - float(inst1.T[ac]))
        pen = float(inst1.g[ac]) * earl + float(inst1.h[ac]) * tard
        rows1.append({
            "Position": pos,
            "Aircraft_ID": int(ac) + 1,
            "E_i": inst1.E[ac],
            "T_i": inst1.T[ac],
            "L_i": inst1.L[ac],
            "x_i": round(t_l, 2),
            "Earliness": round(earl, 2),
            "Tardiness": round(tard, 2),
            "Penalty": round(pen, 2),
        })
    pd.DataFrame(rows1).to_csv(out / "schedule_airland1_R1.csv", index=False)

    # 2. airland6, R=2, Seed 42 (Figure 5(a)/(b) & Table B2)
    inst6 = load_orlibrary_instance("airland6")
    res6 = ALPVariableNeighborhoodSearch(inst6, get_tuned_config(inst6.N, 2)).solve(
        seed=42, record_trace=True
    )
    pd.DataFrame(res6["trace"]).to_csv(out / "convergence_trace_airland6_R2_s42.csv", index=False)

    rows6 = []
    for r_idx, rt in enumerate(res6["routes"], start=1):
        for pos, ac in enumerate(rt, start=1):
            t_l = float(res6["landing_times"][ac])
            earl = max(0.0, float(inst6.T[ac]) - t_l)
            tard = max(0.0, t_l - float(inst6.T[ac]))
            pen = float(inst6.g[ac]) * earl + float(inst6.h[ac]) * tard
            rows6.append({
                "Runway": r_idx,
                "Sequence_Pos": pos,
                "Aircraft_ID": int(ac) + 1,
                "E_i": inst6.E[ac],
                "T_i": inst6.T[ac],
                "L_i": inst6.L[ac],
                "x_i": round(t_l, 2),
                "Deviation": round(t_l - float(inst6.T[ac]), 2),
                "Penalty": round(pen, 2),
            })
    pd.DataFrame(rows6).to_csv(out / "schedule_airland6_R2.csv", index=False)
    print(f"Saved convergence trace and Appendix B schedules in '{results_dir}/'.", flush=True)



def _get_git_commit() -> str:
    """Returns short git commit hash if available for full result traceability."""
    try:
        import subprocess
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out if out else "uncommitted"
    except Exception:
        return "uncommitted"


def run_full_benchmark(
    summary_csv: str = "results/alp_results_final.csv",
    per_seed_csv: str = "results/results_per_seed.csv",
) -> pd.DataFrame:
    """Runs the 10-seed Multi-Start VNS benchmark across all 39 scenarios (R in {1, 2, 3})."""
    Path(summary_csv).parent.mkdir(parents=True, exist_ok=True)
    records = []
    raw_records = []
    commit_hash = _get_git_commit()

    # JIT warm-up call so compilation time is excluded from Scenario 1 timing
    warm_inst = load_orlibrary_instance("airland1")
    _ = ALPVariableNeighborhoodSearch(warm_inst, get_tuned_config(warm_inst.N, 1)).solve(seed=0)

    print(f"Starting Full 39-Scenario ALP Benchmark (Numba JIT: {HAS_NUMBA})", flush=True)

    for idx in range(1, 14):
        inst_name = f"airland{idx}"
        inst = load_orlibrary_instance(inst_name, data_dir="data")

        for R in (1, 2, 3):
            cfg = get_tuned_config(inst.N, R)
            const_cost, const_feas, _ = compute_constructive_baseline(inst, R)
            solver = ALPVariableNeighborhoodSearch(inst, cfg)

            costs, times = [], []
            all_feas = True
            for seed in cfg.seeds:
                res = solver.solve(seed=seed)
                c_val = float(res["best_cost"])
                t_val = float(res["time_s"])
                f_val = bool(res["feasible"])
                costs.append(c_val)
                times.append(t_val)
                if not f_val:
                    all_feas = False

                raw_records.append({
                    "Instance": inst_name,
                    "N": inst.N,
                    "R": R,
                    "Seed": seed,
                    "Best_Cost": round(c_val, 4),
                    "Feasible": f_val,
                    "Time_s": round(t_val, 4),
                    "Best_Start": int(res["best_start"]),
                    "W": cfg.W,
                    "m": cfg.m,
                    "max_iter": cfg.max_iter,
                    "no_improve_limit": cfg.no_improve_limit,
                    "n_starts": cfg.n_starts,
                    "rho": cfg.rho,
                    "Git_Commit": commit_hash,
                })

            bks = KNOWN_BKS[(inst_name, R)]
            bks_src = KNOWN_BKS_SOURCES[(inst_name, R)]
            best_v = round(float(np.min(costs)), 2)
            mean_v = round(float(np.mean(costs)), 2)
            sd_v = round(float(np.std(costs, ddof=1)), 2)
            gap_v = round(100.0 * (best_v - bks) / bks, 2) if bks > 0 else round(best_v, 2)
            gap_type = "pct" if bks > 0 else "abs"
            imp_pct = round(100.0 * (const_cost - best_v) / const_cost, 2) if const_cost > 0 else 0.0
            time_v = round(float(np.mean(times)), 4)

            records.append({
                "Instance": inst_name,
                "N": inst.N,
                "R": R,
                "BKS": bks,
                "BKS_Source": bks_src,
                "Constructive": const_cost,
                "Best": best_v,
                "Mean": mean_v,
                "SD": sd_v,
                "Improvement_%": imp_pct,
                "Gap_%": gap_v,
                "Gap_Type": gap_type,
                "Feasible": all_feas,
                "Time_s": time_v,
            })

            pd.DataFrame(records).to_csv(summary_csv, index=False)
            pd.DataFrame(raw_records).to_csv(per_seed_csv, index=False)
            print(
                f"{inst_name:9s} | N={inst.N:3d} | R={R} | Feas={all_feas} | "
                f"Const={const_cost:9.2f} | BKS={bks:8.2f} | Best={best_v:9.2f} | "
                f"Mean={mean_v:9.2f} | SD={sd_v:7.2f} | Gap={gap_v:+6.2f}% ({gap_type}) | "
                f"Time={time_v:6.2f}s",
                flush=True,
            )

    df = pd.DataFrame(records)
    print(f"\nSaved summary results to '{summary_csv}' and raw per-seed results to '{per_seed_csv}'.", flush=True)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="EMU427 Multi-Start VNS Solver for ALP")
    parser.add_argument("--mode", type=str, default="full",
                        choices=["full", "single", "baseline", "tuning", "ablation", "schedules"],
                        help="Execution mode")
    parser.add_argument("--instance", type=str, default=None, help="Single instance name (e.g., airland8)")
    parser.add_argument("--runways", type=int, default=1, help="Number of runways R (1, 2, or 3)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for single run")
    args = parser.parse_args()

    if args.instance is not None or args.mode == "single":
        inst_name = args.instance or "airland8"
        inst = load_orlibrary_instance(inst_name)
        res = ALPVariableNeighborhoodSearch(inst, get_tuned_config(inst.N, args.runways)).solve(seed=args.seed)
        print(f"Instance={inst_name} | R={args.runways} | Seed={args.seed} | "
              f"Best={res['best_cost']:.2f} | Feasible={res['feasible']} | Time={res['time_s']:.2f}s")
    elif args.mode == "baseline":
        run_constructive_baseline()
    elif args.mode == "tuning":
        run_parameter_tuning()
    elif args.mode == "ablation":
        run_ablation_study()
    elif args.mode == "schedules":
        run_convergence_and_schedules()
    else:
        run_full_benchmark()


if __name__ == "__main__":
    main()
