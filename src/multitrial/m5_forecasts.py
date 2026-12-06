"""Fixed-budget M5 forecasts using information available at each daily origin."""

import numpy as np
from sklearn.linear_model import Ridge


HORIZON = 28
SETTINGS = {
    "trailing_mean": (28, 7, 14, 56, 112),
    "weekly_mean": (4, 1, 2, 8, 13),
    "croston_sba": (0.1, 0.05, 0.2, 0.3, 0.5),
    "pooled_ridge": (10.0, 0.1, 1.0, 100.0, 1000.0),
}
FAMILIES = np.array([family for family, settings in SETTINGS.items() for _ in settings])
DEFAULTS = np.flatnonzero(np.r_[True, FAMILIES[:-1] != FAMILIES[1:]])


def croston_sba(history: np.ndarray, alpha: float) -> np.ndarray:
    """Estimate intermittent demand on the last year, with SBA bias correction."""
    size = np.zeros(len(history))
    interval = np.ones(len(history))
    age = np.zeros(len(history))
    for day in history[:, -364:].T:
        age += 1
        sale = day > 0
        first = sale & (size == 0)
        subsequent = sale & ~first
        size[first] = day[first]
        interval[first] = age[first]
        size[subsequent] += alpha * (day[subsequent] - size[subsequent])
        interval[subsequent] += alpha * (age[subsequent] - interval[subsequent])
        age[sale] = 0
    return (1 - alpha / 2) * size / interval


def ridge_features(history: np.ndarray) -> np.ndarray:
    season = history[:, -91:].reshape(len(history), 13, 7)
    levels = [history[:, -days:].mean(axis=1) for days in (7, 28, 84, 364)]
    return np.log1p(np.column_stack((*levels, season.mean(axis=1), season[:, -4:].mean(axis=1))))


def forecast_at_origin(history: np.ndarray) -> np.ndarray:
    """Return an array of nonnegative forecasts indexed by series, candidate, day."""
    forecasts = []
    for window in SETTINGS["trailing_mean"]:
        level = history[:, -window:].mean(axis=1)
        forecasts.append(np.repeat(level[:, None], HORIZON, axis=1))
    for weeks in SETTINGS["weekly_mean"]:
        seasonal = history[:, -weeks * 7:].reshape(len(history), weeks, 7).mean(axis=1)
        forecasts.append(np.tile(seasonal, (1, HORIZON // 7)))
    for alpha in SETTINGS["croston_sba"]:
        level = croston_sba(history, alpha)
        forecasts.append(np.repeat(level[:, None], HORIZON, axis=1))

    # Fit one direct multi-output model across series. The most recent
    # training target ends exactly at this origin.
    contexts = range(history.shape[1] - 14 * HORIZON, history.shape[1], HORIZON)
    design = np.vstack([ridge_features(history[:, :end]) for end in contexts])
    target = np.log1p(np.vstack([history[:, end:end + HORIZON] for end in contexts]))
    forecast_design = ridge_features(history)
    for alpha in SETTINGS["pooled_ridge"]:
        model = Ridge(alpha=alpha, solver="cholesky").fit(design, target)
        forecasts.append(np.maximum(0, np.expm1(model.predict(forecast_design))))
    return np.stack(forecasts, axis=1)


def squared_error_scale(history: np.ndarray) -> np.ndarray:
    """Return mean squared first differences after the first positive sale."""
    active = np.maximum.accumulate(history > 0, axis=1)[:, :-1]
    squared = np.square(np.diff(history, axis=1))
    counts = active.sum(axis=1)
    return np.divide((squared * active).sum(axis=1), counts,
                     out=np.zeros(len(history)), where=counts > 0)
