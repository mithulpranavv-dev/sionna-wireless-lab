import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from placement import anneal, brute_force, build_qubo, coverage_matrix, covered_fraction, greedy, random_baseline


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--threshold", type=float, default=-70.0)
    args = p.parse_args()

    data = np.load("results/radio_maps.npz")
    rss, sites, centers = data["rss_dbm"], data["sites"], data["centers"]
    cov = coverage_matrix(rss, args.threshold)
    k = args.k

    picks = {
        "exhaustive search (best possible)": brute_force(cov, k),
        "greedy": greedy(cov, k),
        "QUBO + simulated annealing": anneal(build_qubo(cov, k), k),
    }
    results = {name: {"sites": sel, "coverage": covered_fraction(cov, sel)} for name, sel in picks.items()}
    results["random choice (average)"] = {"sites": [], "coverage": random_baseline(cov, k)}
    for name, r in results.items():
        print(f"{name:36s} {100 * r['coverage']:5.1f}%  sites {r['sites']}")

    os.makedirs("results", exist_ok=True)
    with open("results/tower_placement.json", "w") as f:
        json.dump({"k": k, "threshold_dbm": args.threshold, "results": results}, f, indent=2)

    ny, nx = rss.shape[1], rss.shape[2]
    xs, ys = centers[:, :, 0], centers[:, :, 1]
    extent = [xs.min(), xs.max(), ys.min(), ys.max()]
    names = list(picks)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, name in zip(axes, names):
        sel = picks[name]
        covered = cov[sel].any(axis=0).reshape(ny, nx)
        ax.imshow(covered, origin="lower", extent=extent, cmap="Greens", vmin=0, vmax=1.4)
        ax.scatter(sites[:, 0], sites[:, 1], s=14, c="lightgray", edgecolors="gray")
        ax.scatter(sites[sel, 0], sites[sel, 1], s=90, c="red", marker="^", edgecolors="black")
        ax.set_title(f"{name}\n{100 * results[name]['coverage']:.1f}% covered")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    plt.tight_layout()
    plt.savefig("results/tower_placement.png", dpi=150)
    print("saved results/tower_placement.png")


if __name__ == "__main__":
    main()
