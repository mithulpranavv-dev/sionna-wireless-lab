import itertools

import numpy as np


def coverage_matrix(rss_dbm, threshold_dbm):
    return (rss_dbm >= threshold_dbm).reshape(rss_dbm.shape[0], -1)


def covered_fraction(cov, chosen):
    if len(chosen) == 0:
        return 0.0
    return float(cov[list(chosen)].any(axis=0).mean())


def build_qubo(cov, k, penalty=None):
    c = cov.astype(np.float64)
    gain = c.sum(axis=1)
    overlap = c @ c.T
    n = len(gain)
    if penalty is None:
        penalty = float(gain.max())
    q = np.zeros((n, n))
    for s in range(n):
        q[s, s] = -gain[s] + penalty * (1 - 2 * k)
        for t in range(s + 1, n):
            q[s, t] = overlap[s, t] + 2 * penalty
    return q


def qubo_energy(q, x):
    return float(x @ np.triu(q) @ x)


def anneal(q, k, restarts=40, sweeps=300, seed=0):
    rng = np.random.default_rng(seed)
    n = q.shape[0]
    sym = np.triu(q, 1) + np.triu(q, 1).T
    diag = np.diag(q)
    best_x, best_e = None, np.inf
    for _ in range(restarts):
        x = np.zeros(n)
        x[rng.choice(n, size=k, replace=False)] = 1
        temp_hi, temp_lo = float(np.abs(q).max()), float(np.abs(q).max()) * 0.01
        for sweep in range(sweeps):
            temp = temp_hi * (temp_lo / temp_hi) ** (sweep / (sweeps - 1))
            for i in rng.permutation(n):
                delta = (1 - 2 * x[i]) * (diag[i] + sym[i] @ x)
                if delta <= 0 or rng.random() < np.exp(-delta / temp):
                    x[i] = 1 - x[i]
        if int(x.sum()) == k:
            e = qubo_energy(q, x)
            if e < best_e:
                best_x, best_e = x.copy(), e
    if best_x is None:
        return []
    return [int(i) for i in np.flatnonzero(best_x)]


def greedy(cov, k):
    chosen = []
    covered = np.zeros(cov.shape[1], dtype=bool)
    for _ in range(k):
        gains = [(cov[s] & ~covered).sum() if s not in chosen else -1 for s in range(cov.shape[0])]
        best = int(np.argmax(gains))
        chosen.append(best)
        covered |= cov[best]
    return chosen


def brute_force(cov, k):
    best, best_val = None, -1.0
    for combo in itertools.combinations(range(cov.shape[0]), k):
        val = covered_fraction(cov, combo)
        if val > best_val:
            best, best_val = list(combo), val
    return best


def random_baseline(cov, k, trials=300, seed=0):
    rng = np.random.default_rng(seed)
    vals = [covered_fraction(cov, rng.choice(cov.shape[0], size=k, replace=False)) for _ in range(trials)]
    return float(np.mean(vals))
