import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from placement import anneal, brute_force, build_qubo, coverage_matrix, covered_fraction, greedy


def main():
    rss = np.load("results/radio_maps.npz")["rss_dbm"]
    rows = []
    print(f"{'threshold':>9} {'k':>2} {'exhaustive':>11} {'greedy':>8} {'QUBO+SA':>8}")
    for thr in (-80.0, -70.0, -60.0):
        cov = coverage_matrix(rss, thr)
        for k in (2, 3, 4, 5):
            best = covered_fraction(cov, brute_force(cov, k))
            gr = covered_fraction(cov, greedy(cov, k))
            qa = covered_fraction(cov, anneal(build_qubo(cov, k), k))
            rows.append({"threshold_dbm": thr, "k": k, "exhaustive": best, "greedy": gr, "qubo_sa": qa})
            print(f"{thr:9.0f} {k:2d} {100 * best:10.1f}% {100 * gr:7.1f}% {100 * qa:7.1f}%")
    with open("results/tower_sweep.json", "w") as f:
        json.dump(rows, f, indent=2)
    wins_q = sum(r["qubo_sa"] >= r["exhaustive"] - 1e-9 for r in rows)
    wins_g = sum(r["greedy"] >= r["exhaustive"] - 1e-9 for r in rows)
    print(f"reached the best possible: QUBO+SA {wins_q}/{len(rows)}, greedy {wins_g}/{len(rows)}")


if __name__ == "__main__":
    main()
