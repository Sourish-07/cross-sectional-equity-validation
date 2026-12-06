from fractions import Fraction
from itertools import product

from src.multitrial.budget_rank_audit import compatible_loss_changes
from src.multitrial.rank_panel_certificate import PanelOverlap, possible_loss_signs, rounded_mass_range


def test_all_small_panel_topologies_and_tie_assignments():
    for common, left_only, right_only in product(range(4), repeat=3):
        if common + left_only + right_only > 3:
            continue
        shared = tuple(range(2, 2 + common))
        left_extra = tuple(range(2 + common, 2 + common + left_only))
        right_extra = tuple(range(2 + common + left_only, 2 + common + left_only + right_only))
        for v_in_left, u_in_right in product((False, True), repeat=2):
            left = (0,) + (1,) * v_in_left + shared + left_extra
            right = (1,) + (0,) * u_in_right + shared + right_extra
            shape = PanelOverlap(len(left), len(right), common, v_in_left, u_in_right)
            assignments = {}
            union_size = 2 + common + left_only + right_only
            for values in product(range(union_size), repeat=union_size):
                a = sum(2 if values[i] < values[0] else int(values[i] == values[0]) for i in left)
                b = sum(2 if values[i] < values[1] else int(values[i] == values[1]) for i in right)
                sign = (values[1] > values[0]) - (values[1] < values[0])
                assignments.setdefault((a, b), set()).add(sign)
            for a, b in product(range(1, 2 * len(left)), range(1, 2 * len(right))):
                assert possible_loss_signs(shape, (a, a), (b, b)) == assignments.get((a, b), set())


def test_nested_formula_agrees_with_general_certificate():
    for n, m in product((1, 3, 7), (1, 2, 5)):
        overlap = PanelOverlap(n, n + m, n - 1, False, True)
        for a, b in product(range(1, 2 * n), range(1, 2 * (n + m))):
            expected = compatible_loss_changes(n, m, a / (2 * n), b / (2 * (n + m)))
            assert possible_loss_signs(overlap, (a, a), (b, b)) == expected


def test_rounded_mass_ranges_match_exact_rational_rounding():
    for n, scale in product((1, 7, 24, 44, 100, 200), (10, 100)):
        for reported in range(scale + 1):
            observed = [a for a in range(1, 2 * n) if round(Fraction(scale * a, 2 * n)) == reported]
            lower, upper = rounded_mass_range(n, reported, scale)
            assert list(range(lower, upper + 1)) == observed


def test_integer_intervals_agree_with_union_of_exact_records():
    shape = PanelOverlap(6, 7, 4, True, False)
    left, right = (3, 8), (5, 10)
    assignments = set()
    for a, b in product(range(left[0], left[1] + 1), range(right[0], right[1] + 1)):
        assignments |= possible_loss_signs(shape, (a, a), (b, b))
    assert possible_loss_signs(shape, left, right) == assignments
