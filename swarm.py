"""Simulate how one agent's error spreads through a population of agents
and compare oversight designs as the population grows.

Usage:
    python swarm.py
"""

import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "outputs")


def load_params(path=os.path.join(HERE, "params.json")):
    with open(path) as f:
        return json.load(f)


def build_swarm(n, out_degree, n_models, rng):
    """Each agent hands work to a few other agents and runs on one base model."""
    picks = rng.integers(0, n, size=(n, out_degree))
    targets = [[b for b in set(picks[a].tolist()) if b != a] for a in range(n)]
    models = rng.integers(0, n_models, size=n)
    return targets, models


def review_rate(n, design, p):
    """Share of handoffs a human actually reads. Requests grow with the
    swarm but the review team does not, so the rate falls with n."""
    if not design["human_checkpoints"]:
        return 0.0
    requested = design["checkpoint_share"] * n * p["out_degree"]
    if requested <= 0:
        return 0.0
    done = min(requested, p["reviews_per_step"])
    return design["checkpoint_share"] * done / requested


def run_once(n, design, p, rng):
    n_models = p["diverse_models"] if design["model_diversity"] else 1
    targets, models = build_swarm(n, p["out_degree"], n_models, rng)
    reviewed = review_rate(n, design, p)
    wrong = np.zeros(n, dtype=bool)
    seed = rng.integers(0, n)
    wrong[seed] = True
    frontier = [seed]
    flags = 0
    for step in range(p["max_steps"]):
        new = []
        for a in frontier:
            for b in targets[a]:
                if wrong[b]:
                    continue
                same = models[a] == models[b]
                accept = p["accept_same_model"] if same else p["accept_other_model"]
                if rng.random() > accept:
                    continue
                if rng.random() < reviewed * p["reviewer_catch"]:
                    continue
                if design["circuit_breaker"] and rng.random() < p["detector_hit"]:
                    flags += 1
                wrong[b] = True
                new.append(b)
        if design["circuit_breaker"] and flags >= p["breaker_threshold"]:
            break
        if not new:
            break
        frontier = new
    return wrong.mean()


def run_all(p, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for name, design in p["designs"].items():
        for n in p["swarm_sizes"]:
            shares = [run_once(n, design, p, rng) for _ in range(p["runs"])]
            shares = np.array(shares)
            rows.append({
                "design": name,
                "agents": n,
                "mean_share_wrong": shares.mean(),
                "p95_share_wrong": np.quantile(shares, 0.95),
                "prob_majority_wrong": (shares > 0.5).mean(),
                "human_review_rate": review_rate(n, design, p),
            })
    return pd.DataFrame(rows)


def plot_results(results, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, group in results.groupby("design", sort=False):
        axes[0].plot(group["agents"], group["mean_share_wrong"], marker="o", label=name)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("agents in the swarm")
    axes[0].set_ylabel("mean share of agents holding the error")
    axes[0].set_title("Cascade size by oversight design")
    axes[0].legend(fontsize=8)
    humans = results[results["design"] == "human checkpoints"]
    axes[1].plot(humans["agents"], humans["human_review_rate"], marker="o", color="black")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("agents in the swarm")
    axes[1].set_ylabel("share of handoffs a human reads")
    axes[1].set_title("Oversight saturation with a fixed review team")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    p = load_params()
    os.makedirs(OUT, exist_ok=True)
    results = run_all(p)
    results.to_csv(os.path.join(OUT, "cascade_results.csv"), index=False)
    plot_results(results, os.path.join(OUT, "cascade_by_design.png"))
    table = results.pivot(index="design", columns="agents", values="mean_share_wrong")
    table = table.loc[list(p["designs"].keys())]
    print("mean share of agents holding the error")
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
