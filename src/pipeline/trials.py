"""Model trial configurations for the multi-trial combinatorial grid.
Nested hierarchy: N=7 is an exact prefix of N=15, which is an exact prefix of N=30.
"""
from typing import List, Dict, Any
from sklearn.linear_model import SGDClassifier
from sklearn.ensemble import HistGradientBoostingClassifier

RANDOM_STATE = 42


def _sgd_trial(alpha: float) -> Dict[str, Any]:
    return {
        "trial_id": f"sgd_alpha_{alpha}",
        "family": "linear",
        "build": lambda a=alpha: SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=a,
            max_iter=1,
            learning_rate="optimal",
            warm_start=True,
            random_state=RANDOM_STATE,
        ),
        "supports_partial_fit": True,
    }


def _hgb_trial(depth: int, n_iter: int) -> Dict[str, Any]:
    return {
        "trial_id": f"hgb_depth_{depth}_iter_{n_iter}",
        "family": "nonlinear",
        "build": lambda d=depth, it=n_iter: HistGradientBoostingClassifier(
            max_depth=d,
            max_iter=it,
            random_state=RANDOM_STATE,
        ),
        "supports_partial_fit": False,
    }


def build_full_trial_grid() -> List[Dict[str, Any]]:
    """Builds the nested 30-trial grid.
    - First 7: 4 linear + 3 tree
    - First 15: 10 linear + 5 tree
    - Total 30: 10 linear + 20 tree
    """
    trials = []

    # --- N=7 Prefix (4 SGD + 3 HGB) ---
    for alpha in [1e-5, 1e-4, 1e-3, 1e-2]:
        trials.append(_sgd_trial(alpha))
    for depth, n_iter in [(3, 50), (5, 50), (3, 100)]:
        trials.append(_hgb_trial(depth, n_iter))

    # --- Extensions for N=15 (6 SGD + 2 HGB) ---
    for alpha in [1e-6, 3e-5, 3e-4, 3e-3, 3e-2, 1e-1]:
        trials.append(_sgd_trial(alpha))
    for depth, n_iter in [(2, 50), (4, 50)]:
        trials.append(_hgb_trial(depth, n_iter))

    # --- Extensions for N=30 (15 HGB) ---
    extra_hgb_configs = [
        (6, 50),
        (3, 25), (3, 75), (3, 150),
        (5, 25), (5, 75), (5, 100),
        (2, 100), (4, 100), (6, 100),
        (2, 25), (4, 25), (6, 25),
        (4, 75), (6, 150),
    ]
    for depth, n_iter in extra_hgb_configs:
        trials.append(_hgb_trial(depth, n_iter))

    return trials


_FULL_GRID = build_full_trial_grid()


def get_trials(n: int = 30) -> List[Dict[str, Any]]:
    """Returns the first n trials from the nested grid."""
    if n > len(_FULL_GRID):
        raise ValueError(f"Requested {n} trials, but only {len(_FULL_GRID)} are defined.")
    return _FULL_GRID[:n]

