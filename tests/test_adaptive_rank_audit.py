import numpy as np
import pandas as pd

from src.multitrial.adaptive_rank_audit import END, START, candidate_pool, search_orders
from src.multitrial.matched_search_comparison import compare


def test_adaptive_proposals_use_validation_and_share_random_prefix():
    pool, defaults = candidate_pool()
    eligible = list(range(len(pool)))

    def run(scores):
        return search_orders(pool, defaults, eligible, np.random.default_rng(41), scores.__getitem__)

    left = run(np.linspace(0.1, 0.9, len(pool)))
    right = run(np.linspace(0.9, 0.1, len(pool)))
    prefix = len(defaults) + START
    for orders in (left, right):
        assert orders["random"][:prefix] == orders["gp_ucb"][:prefix]
        assert len(set(orders["gp_ucb"])) == len(defaults) + END
    assert left["random"] == right["random"]
    assert left["gp_ucb"][prefix:] != right["gp_ucb"][prefix:]


def test_equal_budget_can_reverse_order_with_two_own_references():
    scores = pd.DataFrame({
        "dataset": "task", "split": 0, "method": ["gp_ucb"] * 4 + ["random"] * 4,
        "candidate": list(range(8)), "default": False,
        "validation": [1.0, 0.0, 0.0, 0.0] * 2,
        "test": [0.6, 0.0, 0.0, 0.0, 0.7, 0.8, 0.8, 0.8],
    })
    result = compare(scores)
    assert result["contradiction"] == result["material"] == result["gp_worse_looks_better"] == 1
    assert result["random_worse_looks_better"] == 0
