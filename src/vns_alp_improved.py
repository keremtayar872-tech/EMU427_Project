import argparse, os, random, time
import numpy as np
import pandas as pd
from vns_alp import load_airland_instance

def decode_coupled_block_timing(seq, inst):
    n = len(seq)
    E, T, L = inst.earliest[seq], inst.target[seq], inst.latest[seq]
    g, h = inst.early_pen[seq], inst.late_pen[seq]
    S = inst.sep[np.ix_(seq, seq)]
    x = np.copy(E)
    for k in range(1, n):
        req = np.max(x[:k] + S[:k, k])
        if req > x[k]:
            x[k] = req
        if x[k] > L[k] + 1e-9:
            return float("inf"), None
    if x[0] > L[0] + 1e-9:
        return float("inf"), None
    tol = 1e-9
    for start in range(n - 1, -1, -1):
        while x[start] < T[start] - tol:
            in_block = np.zeros(n, dtype=bool)
            in_block[start] = True
            changed = True
            while changed:
                changed = False
                for u in range(start, n):
                    if not in_block[u]:
                        continue
                    for v in range(u + 1, n):
                        if not in_block[v] and abs((x[u] + S[u, v]) - x[v]) <= tol:
                            in_block[v] = True
                            changed = True
            b_idx = np.where(in_block)[0]
            slope = sum(-g[i] if x[i] < T[i] - tol else h[i] for i in b_idx)
            if slope >= -tol:
                break
            delta = float("inf")
            for i in b_idx:
                delta = min(delta, L[i] - x[i])
                if x[i] < T[i] - tol:
                    delta = min(delta, T[i] - x[i])
                for r in range(i + 1, n):
                    if not in_block[r]:
                        delta = min(delta, x[r] - (x[i] + S[i, r]))
            if delta <= tol or delta == float("inf"):
                break
            x[b_idx] += delta
    cost = float(np.sum(g * np.maximum(0.0, T - x) + h * np.maximum(0.0, x - T)))
    return cost, x

def solve_improved_vns(inst, max_time=1.5, k_max=5, seed=42):
    rng = random.Random(seed)
    t0 = time.perf_counter()
    deadline = t0 + max_time
    cands = [list(np.argsort(inst.target)), list(np.argsort(inst.earliest)), list(np.argsort(inst.latest))]
    best_seq, best_cost = list(range(inst.n_planes)), float("inf")
    for c_seq in cands:
        c, _ = decode_coupled_block_timing(c_seq, inst)
        if c < best_cost:
            best_seq, best_cost = c_seq, c
    window = min(inst.n_planes, 20)
    while time.perf_counter() < deadline:
        k = 1
        while k <= k_max and time.perf_counter() < deadline:
            s = best_seq.copy()
            for _ in range(k):
                i, j = rng.sample(range(inst.n_planes), 2)
                item = s.pop(i)
                s.insert(j, item)
            c, _ = decode_coupled_block_timing(s, inst)
            if c < float("inf"):
                for i in range(inst.n_planes):
                    if time.perf_counter() >= deadline:
                        break
                    for j in range(max(0, i - window), min(inst.n_planes, i + window)):
                        if i == j:
                            continue
                        cand = s.copy()
                        item = cand.pop(i)
                        cand.insert(j, item)
                        cc, _ = decode_coupled_block_timing(cand, inst)
                        if cc + 1e-9 < c:
                            s, c = cand, cc
                            break
            if c + 1e-9 < best_cost:
                best_seq, best_cost, k = s, c, 1
            else:
                k += 1
    return best_seq, best_cost, time.perf_counter() - t0

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", default="data")
    p.add_argument("--output", default="results/improved_vns_results.csv")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--max-time", type=float, default=1.5)
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    rows = []
    for idx in range(1, 14):
        inst = load_airland_instance(os.path.join(args.data_dir, f"airland{idx}.txt"))
        res = [solve_improved_vns(inst, args.max_time, seed=100+r) for r in range(args.runs)]
        costs, times = [x[1] for x in res], [x[2] for x in res]
        rows.append({"instance": inst.name, "n_planes": inst.n_planes, "improved_best": np.min(costs), "improved_avg": np.mean(costs), "improved_std": np.std(costs), "improved_time_s": np.mean(times)})
    pd.DataFrame(rows).to_csv(args.output, index=False)
