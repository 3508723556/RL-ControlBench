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
TASK_COUNTS = [4, 6, 8, 10]
EPISODES_PER_TASK = 8
TASK_EFFECT_SD = 0.15  # random task difficulty: baseline success ~ Normal(0.35, 0.15)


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


def simulate_task_level_power(
    n_tasks: int,
    effect: float,
    *,
    episodes_per_task: int = EPISODES_PER_TASK,
    task_sd: float = TASK_EFFECT_SD,
    seed: int = 0,
    alpha: float = ALPHA,
) -> float:
    """Power of exact task-level sign-flip test with random task difficulty.

    Each task has a random baseline success probability (normal random effect),
    each task contains ``episodes_per_task`` matched clusters, and each cluster
    has 5 conditions. The test operates on the ``n_tasks`` task-level mean
    differences, so its resolution is fundamentally limited by the task count.
    """
    rng = np.random.default_rng(seed)
    shape = (TRIALS, int(n_tasks), int(episodes_per_task), CONDITIONS)
    task_baseline = np.clip(
        P_BASE + rng.normal(0.0, task_sd, size=(TRIALS, int(n_tasks), 1, 1)),
        0.05,
        0.95,
    )
    p_a = np.clip(task_baseline + effect, 0.0, 1.0)
    p_b = task_baseline
    a = rng.random(shape) < p_a
    b = rng.random(shape) < p_b
    task_means = (a.astype(np.float64) - b.astype(np.float64)).mean(axis=(2, 3))  # (trials, tasks)
    observed = task_means.mean(axis=1)
    total = 1 << int(n_tasks)
    patterns = np.array(
        [
            [1.0 if (mask >> bit) & 1 else -1.0 for bit in range(int(n_tasks))]
            for mask in range(total)
        ]
    )
    permuted = patterns @ task_means.T / int(n_tasks)  # (patterns, trials)
    extreme = np.sum(np.abs(permuted) >= np.abs(observed)[None, :] - 1e-9, axis=0)
    pvalues = extreme / total
    return float(np.mean(pvalues < float(alpha)))


def main() -> None:
    print("| 每条件聚类数 k | 每条件回合数 (k*5) | " + " | ".join(f"Δ={d:.2f}" for d in EFFECTS) + " |")
    print("|---:|---:|" + "---:|" * len(EFFECTS))
    for k in CLUSTER_COUNTS:
        powers = [simulate_power(k, effect, seed=k * 100 + i) for i, effect in enumerate(EFFECTS)]
        print(f"| {k} | {k * CONDITIONS} | " + " | ".join(f"{100*p:.0f}%" for p in powers) + " |")
    print()
    print(
        f"| 任务数 T（每任务 {EPISODES_PER_TASK} 初始状态，随机任务难度 SD={TASK_EFFECT_SD}） | "
        + " | ".join(f"Δ={d:.2f}" for d in EFFECTS)
        + " |"
    )
    print("|---:|" + "---:|" * len(EFFECTS))
    for tasks in TASK_COUNTS:
        powers = [
            simulate_task_level_power(tasks, effect, seed=tasks * 1000 + i)
            for i, effect in enumerate(EFFECTS)
        ]
        print(f"| {tasks} | " + " | ".join(f"{100*p:.0f}%" for p in powers) + " |")
    print()
    print(
        f"| 任务数 T（Holm 12 组首门槛 α=0.05/12，每任务 {EPISODES_PER_TASK} 初始状态） | "
        + " | ".join(f"Δ={d:.2f}" for d in EFFECTS)
        + " |"
    )
    print("|---:|" + "---:|" * len(EFFECTS))
    for tasks in TASK_COUNTS:
        powers = [
            simulate_task_level_power(
                tasks, effect, seed=tasks * 1000 + 500 + i, alpha=ALPHA / 12.0
            )
            for i, effect in enumerate(EFFECTS)
        ]
        print(f"| {tasks} | " + " | ".join(f"{100*p:.0f}%" for p in powers) + " |")


if __name__ == "__main__":
    main()
