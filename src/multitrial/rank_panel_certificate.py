"""Sharp inference from two winner midranks on partially overlapping panels."""

from dataclasses import dataclass
from fractions import Fraction
from math import ceil, floor


@dataclass(frozen=True)
class PanelOverlap:
    left_size: int
    right_size: int
    common_others: int
    right_winner_in_left: bool
    left_winner_in_right: bool

    def __post_init__(self):
        if self.common_others < 0 or min(self.left_only_others, self.right_only_others) < 0:
            raise ValueError("Panel sizes are inconsistent with winner memberships and overlap")

    @property
    def left_only_others(self) -> int:
        return self.left_size - 1 - self.right_winner_in_left - self.common_others

    @property
    def right_only_others(self) -> int:
        return self.right_size - 1 - self.left_winner_in_right - self.common_others


def rounded_mass_range(size: int, displayed: int, scale: int) -> tuple[int, int]:
    """Doubled midrank masses rounding to displayed/scale, with half-even rounding."""
    if size < 1 or scale < 1 or not 0 <= displayed <= scale:
        raise ValueError("Invalid panel size, precision, or reported rank")
    lower = Fraction(size * (2 * displayed - 1), scale)
    upper = Fraction(size * (2 * displayed + 1), scale)
    low, high = ceil(lower), floor(upper)
    if displayed % 2:
        low = max(low, floor(lower) + 1)
        high = min(high, ceil(upper) - 1)
    return max(1, low), min(2 * size - 1, high)


def possible_loss_signs(
    overlap: PanelOverlap, left_mass: tuple[int, int], right_mass: tuple[int, int],
) -> frozenset[int]:
    """Return all possible signs of right-winner loss minus left-winner loss.

    Inputs are inclusive integer intervals for doubled midrank mass. Both
    distinct winners belong to their own panels and a shared candidate
    contributes the same loss wherever it occurs.
    """
    for (low, high), size in ((left_mass, overlap.left_size), (right_mass, overlap.right_size)):
        if not 1 <= low <= high < 2 * size:
            raise ValueError("Rank interval is not supported by the panel size")

    twice_common = 2 * overlap.common_others
    signs = set()
    for change in (-1, 0, 1):
        left_winners = 1 + overlap.right_winner_in_left * (1 - change)
        right_winners = 1 + overlap.left_winner_in_right * (1 + change)
        xl = max(0, left_mass[0] - left_winners - 2 * overlap.left_only_others)
        xh = min(twice_common, left_mass[1] - left_winners)
        yl = max(0, right_mass[0] - right_winners - 2 * overlap.right_only_others)
        yh = min(twice_common, right_mass[1] - right_winners)
        if xl > xh or yl > yh:
            continue
        if change == 0:
            feasible = max(xl, yl) <= min(xh, yh)
        else:
            lower, upper = (xl, yh) if change == 1 else (yl, xh)
            feasible = lower < upper or (lower == upper and lower % 2 == 0)
        if feasible:
            signs.add(change)
    return frozenset(signs)
