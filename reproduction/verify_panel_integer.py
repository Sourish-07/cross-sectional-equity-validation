"""Independently check real rank records with an integer feasibility solver."""

import argparse
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

from src.multitrial.rank_panel_certificate import PanelOverlap, possible_loss_signs


def solve(row, sign: int, left_mass: tuple[int, int], right_mass: tuple[int, int]) -> bool:
    if sign == 0:
        u, v = 0, 0
    else:
        u, v = (0, 2) if sign > 0 else (2, 0)
    # A common candidate may be strictly between integer representatives of the winners.
    contributions = [
        (2 if value < u else int(value == u), 2 if value < v else int(value == v))
        for value in range(-1, 4)
    ]
    include_v, include_u = int(row.v_in_left), int(row.u_in_right)
    common = int(row.common_others)
    left_offset = 1 + include_v * (2 if v < u else int(v == u))
    right_offset = 1 + include_u * (2 if u < v else int(u == v))
    n_left, n_right = int(row.n_left), int(row.n_right)
    solo_left = n_left - 1 - include_v - common
    solo_right = n_right - 1 - include_u - common
    matrix = [[1] * 5 + [0, 0],
              [x for x, _ in contributions] + [1, 0],
              [y for _, y in contributions] + [0, 1]]
    fit = milp(np.zeros(7), integrality=np.ones(7),
               bounds=Bounds(np.zeros(7), [common] * 5 + [2 * solo_left, 2 * solo_right]),
               constraints=LinearConstraint(
                   matrix,
                   [common, left_mass[0] - left_offset, right_mass[0] - right_offset],
                   [common, left_mass[1] - left_offset, right_mass[1] - right_offset],
               ))
    if fit.status not in (0, 2):
        raise RuntimeError(fit.message)
    return fit.status == 0


def rounded_interval(n: int, mass: int) -> tuple[int, int]:
    displayed = round(Fraction(20 * mass, 2 * n))
    possible = [candidate for candidate in range(1, 2 * n)
                if round(Fraction(20 * candidate, 2 * n)) == displayed]
    return possible[0], possible[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path(__file__).resolve().parent / "evidence/panel_rank_final")
    root = parser.parse_args().input
    count = 0
    for name in ("ucr", "arena_low", "arena_high"):
        folds = pd.read_parquet(root / f"{name}.parquet")
        for row in folds.loc[folds["changed"]].itertuples():
            shape = PanelOverlap(int(row.n_left), int(row.n_right), int(row.common_others),
                                 bool(row.v_in_left), bool(row.u_in_right))
            a, b = int(row.left_mass), int(row.right_mass)
            for left, right in (((a, a), (b, b)),
                                (rounded_interval(shape.left_size, a), rounded_interval(shape.right_size, b))):
                independent = {sign for sign in (-1, 0, 1) if solve(row, sign, left, right)}
                if possible_loss_signs(shape, left, right) != independent:
                    raise AssertionError(f"Integer solver and theorem disagree: {name}/{row.Index}")
            count += 1
    print(f"The formula and integer solver agree on all {count} exact and rounded real records.")


if __name__ == "__main__":
    main()
