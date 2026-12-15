import argparse, os, random, time
from dataclasses import dataclass
import numpy as np
import pandas as pd

@dataclass
class ALPInstance:
    name: str
    n_planes: int
    freeze_time: float
    appearance: np.ndarray
    earliest: np.ndarray
    target: np.ndarray
    latest: np.ndarray
    early_pen: np.ndarray
    late_pen: np.ndarray
    sep: np.ndarray

def load_airland_instance(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        tokens = f.read().split()
    n = int(tokens[0])
    freeze = float(tokens[1])
    idx = 2
    app, ear, tar, lat, ep, lp = [np.zeros(n) for _ in range(6)]
    sep = np.zeros((n, n))
    for i in range(n):
        app[i], ear[i], tar[i], lat[i], ep[i], lp[i] = map(float, tokens[idx:idx+6])
        idx += 6
        sep[i] = list(map(float, tokens[idx:idx+n]))
        idx += n
    return ALPInstance(os.path.splitext(os.path.basename(filepath))[0], n, freeze, app, ear, tar, lat, ep, lp, sep)

def decode_greedy_timing(seq, inst):
    n = len(seq)
    times = np.zeros(n)
    for pos, p in enumerate(seq):
        t_min = inst.earliest[p]
        for prev in range(pos):
            req = times[prev] + inst.sep[seq[prev], p]
            if req > t_min:
                t_min = req
        t_assign = max(t_min, inst.target[p])
        if t_assign > inst.latest[p] + 1e-9:
            return float("inf"), None
        times[pos] = t_assign
    cost = 0.0
    for pos, p in enumerate(seq):
        diff = times[pos] - inst.target[p]
        cost += inst.early_pen[p] * (-diff) if diff < 0 else inst.late_pen[p] * diff
    return cost, times

def solve_baseline_vns(inst, max_time=1.5, k_max=4, seed=42):
    rng = random.Random(seed)
    t0 = time.perf_counter()
    best_seq = list(np.argsort(inst.target))
    best_cost, _ = decode_greedy_timing(best_seq, inst)
    tries = 0
    while best_cost == float("inf") and tries < 200:
        cand = list(range(inst.n_planes))
        rng.shuffle(cand)
        c, _ = decode_greedy_timing(cand, inst)
        if c < best_cost:
            best_seq, best_cost = cand, c
        tries += 1
    window = min(inst.n_planes, 20)
    while (time.perf_counter() - t0) < max_time:
        k = 1
        while k <= k_max and (time.perf_counter() - t0) < max_time:
            s = best_seq.copy()
            for _ in range(k):
                i, j = rng.sample(range(inst.n_planes), 2)
                s[i], s[j] = s[j], s[i]
            c, _ = decode_greedy_timing(s, inst)
            if c < float("inf"):
                for i in range(inst.n_planes - 1):
                    if (time.perf_counter() - t0) >= max_time:
                        break
                    for j in range(i + 1, min(inst.n_planes, i + window)):
                        cand = s.copy()
                        cand[i], cand[j] = cand[j], cand[i]
                        cc, _ = decode_greedy_timing(cand, inst)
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
    p.add_argument("--output", default="results/baseline_vns_results.csv")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--max-time", type=float, default=1.5)
    args = p.parse_args()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    rows = []
    for idx in range(1, 14):
        inst = load_airland_instance(os.path.join(args.data_dir, f"airland{idx}.txt"))
        res = [solve_baseline_vns(inst, args.max_time, seed=100+r) for r in range(args.runs)]
        costs, times = [x[1] for x in res], [x[2] for x in res]
        rows.append({"instance": inst.name, "n_planes": inst.n_planes, "baseline_best": np.min(costs), "baseline_avg": np.mean(costs), "baseline_std": np.std(costs), "baseline_time_s": np.mean(times)})
    pd.DataFrame(rows).to_csv(args.output, index=False)
