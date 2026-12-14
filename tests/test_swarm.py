import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import swarm


def small_params():
    p = swarm.load_params()
    p["runs"] = 60
    p["swarm_sizes"] = [30, 300]
    return p


def test_review_rate_falls_as_swarm_grows():
    p = swarm.load_params()
    design = p["designs"]["human checkpoints"]
    small = swarm.review_rate(10, design, p)
    large = swarm.review_rate(1000, design, p)
    assert small == design["checkpoint_share"]
    assert large < small


def test_no_review_without_checkpoints():
    p = swarm.load_params()
    assert swarm.review_rate(100, p["designs"]["no oversight"], p) == 0.0


def test_share_wrong_is_a_share():
    p = small_params()
    rng = np.random.default_rng(1)
    share = swarm.run_once(50, p["designs"]["no oversight"], p, rng)
    assert 0 < share <= 1


def test_combined_design_beats_none():
    p = small_params()
    results = swarm.run_all(p, seed=3)
    at_300 = results[results["agents"] == 300].set_index("design")["mean_share_wrong"]
    assert at_300["all three"] < at_300["no oversight"]
