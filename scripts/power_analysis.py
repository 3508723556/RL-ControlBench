"""Approximate power of the paired cluster sign-flip test used by rlcb vla-paired.

Simulation model: each cluster (task x initial state) has 5 paired condition
episodes; A and B each have per-episode success probability p_base + delta and
p_base respectively, independent across episodes.  Cluster mean differences are
tested with the same two-sided sign-flip permutation procedure (500 flips).
"""

from __future__ import annotations

import numpy as np

P_BASE = 0.35
CONDITIONS = 5
EFFECTS = [0.05, 0.10, 0.15, 0.20, 0.25]
CLUSTER_COUNTS = [6, 12, 24, 48]
TRIALS = 1000
FLIPS = 500
ALPHA = 0.05


def simulate_power(n_clusters: int, effect: float, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    a = rng.binomial(CONDITIONS, P_BASE + effect, size=(TRIALS, n_clusters)).astype(float)
    b = rng.binomial(CONDITIONS, P_BASE, size=(TRIALS, n_clusters)).astype(float)
    diff = a - b  # (trials, clusters), each cluster has 5 episodes
    total_episodes = CONDITIONS * n_clusters
    observed = diff.sum(axis=1) / total_episodes
    # Sign flips at cluster level; matrix (trials, flips, clusters)
    signs = rng.integers(0, 2, size=(TRIALS, FLIPS, n_clusters)) * 2.0 - 1.0
    permuted = np.einsum("tfc,tc->tf", signs, diff) / total_episodes
    pvalues = (np.sum(np.abs(permuted) >= np.abs(observed)[:, None] - 1e-12, axis=1) + 1) / (FLIPS + 1)
    return float(np.mean(pvalues < ALPHA))


def main() -> None:
    print("| 每条件聚类数 k | 每条件回合数 (k*5) | " + " | ".join(f"Δ={d:.2f}" for d in EFFECTS) + " |")
    print("|---:|---:|" + "---:|" * len(EFFECTS))
    for k in CLUSTER_COUNTS:
        powers = [simulate_power(k, effect, seed=k * 100 + i) for i, effect in enumerate(EFFECTS)]
        print(f"| {k} | {k * CONDITIONS} | " + " | ".join(f"{100*p:.0f}%" for p in powers) + " |")


if __name__ == "__main__":
    main()
