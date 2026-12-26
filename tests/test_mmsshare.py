import random
import unittest
from fractions import Fraction
from itertools import product

from mmsshare.core import (
    alpha_approx, allocation_utilities, barrier_certificate,
    barrier_instance, c_star_approx, c_star_exact, equal_factor, feasible,
    flat_factor, fst_instance, max_welfare_under_mms, min_shared,
    mms_value, mms_values,
    random_instance, rowcol_instance, tight_instance,
)

T13 = flat_factor(Fraction(1, 3))
T12 = flat_factor(Fraction(1, 2))


def mms_brute(u, n):
    best = 0
    for a in product(range(n), repeat=len(u)):
        s = [0] * n
        for j, i in enumerate(a):
            s[i] += u[j]
        best = max(best, min(s))
    return best


class TestMMS(unittest.TestCase):
    def test_against_brute_force(self):
        rng = random.Random(1)
        for _ in range(120):
            u = [rng.randint(0, 6) for _ in range(8)]
            self.assertEqual(mms_value(u, 3), mms_brute(u, 3))

    def test_known_values(self):
        self.assertEqual(mms_value([4, 4, 4, 3, 3, 3], 3), 7)
        self.assertEqual(mms_value([10, 1, 1, 1], 2), 3)
        self.assertEqual(mms_value([0, 0, 5], 3), 0)
        self.assertEqual(mms_values([[5, 1, 1], [1, 5, 1], [1, 1, 5]]),
                         [1, 1, 1])


class TestFeasible(unittest.TestCase):
    def test_allocation_actually_meets_caps(self):
        rng = random.Random(2)
        for _ in range(30):
            U = random_instance(3, 10, 1, 6, rng)
            M = mms_values(U)
            st, alloc, _ = feasible(U, M, 2, T13, want_alloc=True)
            self.assertTrue(st)
            util = allocation_utilities(U, alloc, T13)
            for i in range(3):
                self.assertGreaterEqual(util[i], M[i])

    def test_theorem_directions_on_samples(self):
        # t=1/3 pairwise always works (Thm 1); equal-share works for n=3
        # (Thm 2).  Sample check, not a proof.
        rng = random.Random(3)
        for _ in range(20):
            U = random_instance(4, 14, 1, 6, rng)
            M = mms_values(U)
            self.assertTrue(feasible(U, M, 2, T13))
        for _ in range(40):
            U, M = tight_instance(3, 12, 15, rng)
            self.assertTrue(feasible(U, M, 2, equal_factor))

    def test_impossible_caps(self):
        U = [[5, 1], [1, 5]]
        self.assertFalse(feasible(U, [6, 6], 1, equal_factor))
        self.assertFalse(feasible(U, [6, 6], 2, equal_factor))

    def test_node_cap_returns_none(self):
        U, M, *_ = barrier_instance(4, 1)
        self.assertIsNone(feasible(U, [M] * 4, 1, equal_factor, node_cap=50))


class TestThresholds(unittest.TestCase):
    def test_c_star_exact_vs_bisection(self):
        rng = random.Random(4)
        for _ in range(6):
            U = random_instance(3, 6, 1, 6, rng)
            M = mms_values(U)
            exact = c_star_exact(U, M)
            approx, unresolved = c_star_approx(U, M, iters=20)
            self.assertFalse(unresolved)
            self.assertAlmostEqual(float(exact), approx, places=4)

    def test_c_star_at_least_one_third_samples(self):
        rng = random.Random(5)
        for _ in range(12):
            U = random_instance(4, 12, 1, 6, rng)
            M = mms_values(U)
            c, _ = c_star_approx(U, M, iters=14)
            self.assertGreaterEqual(c, 1 / 3 - 1e-9)

    def test_alpha_capped(self):
        rng = random.Random(6)
        U = random_instance(3, 10, 1, 6, rng)
        M = mms_values(U)
        a, unresolved = alpha_approx(U, M, 2, T13, iters=14)
        self.assertFalse(unresolved)
        self.assertEqual(a, 1.0)  # Thm 1: exact MMS reachable at t=1/3


class TestBarrier(unittest.TestCase):
    def test_certificate(self):
        for n, k in [(4, 1), (9, 2)]:
            checks = barrier_certificate(n, k, trials=50)
            for name, val in checks.items():
                if isinstance(val, bool):
                    self.assertTrue(val, f"{name} failed for n={n},k={k}")

    def test_below_threshold_feasible(self):
        # n=3 < (1+1)^2: the same construction does admit an MMS allocation.
        U, M, *_ = barrier_instance(3, 1)
        self.assertTrue(feasible(U, [M] * 3, 1, equal_factor,
                                 node_cap=200000))

    def test_mms_formula_small(self):
        # Row partition meets the average bound, so MMS is exact; verify the
        # total and one bundle value directly instead of searching.
        U, M, w, h, D, Q, L = barrier_instance(4, 1)
        for row in U:
            self.assertEqual(sum(row), 4 * M)
        self.assertEqual(sum(U[0][:4]), M)  # first row bundle, row-type


class TestFamilies(unittest.TestCase):
    def test_tight_mms_exact(self):
        rng = random.Random(7)
        U, M = tight_instance(3, 12, 16, rng)
        self.assertEqual(mms_values(U), M)
        self.assertTrue(all(sum(row) == 3 * 16 for row in U))

    def test_rowcol_mms(self):
        rng = random.Random(8)
        got = 0
        for _ in range(30):
            U, M = rowcol_instance(4, 2, 10, 3, rng)
            if U is None:
                continue
            got += 1
            self.assertTrue(all(sum(row) == 4 * M for row in U))
        self.assertGreater(got, 0)

    def test_min_shared_and_welfare(self):
        rng = random.Random(9)
        U, M = tight_instance(3, 12, 16, rng)
        ms = min_shared(U, M, equal_factor)
        self.assertIsNotNone(ms)
        self.assertGreaterEqual(ms, 0)
        U2 = random_instance(3, 8, 1, 6, rng)
        M2 = mms_values(U2)
        constrained, unconstrained = max_welfare_under_mms(U2, M2, 2, T13)
        self.assertIsNotNone(constrained)
        self.assertLessEqual(constrained, unconstrained)


class TestFST(unittest.TestCase):
    def test_knife_edge(self):
        U, M = fst_instance()
        self.assertEqual(mms_values(U), M)
        self.assertFalse(feasible(U, M, 1, equal_factor))
        self.assertTrue(feasible(U, [39, 39, 39], 1, equal_factor))
        self.assertTrue(feasible(U, M, 2, flat_factor(Fraction(3, 4))))
        self.assertFalse(feasible(U, M, 2, flat_factor(Fraction(4, 5))))
        # t* = 3/4 exactly: 88/117 is the next fraction above 3/4 with
        # denominator <= 120, and every allocation bound has denominator
        # at most the total shared value (<= 120).
        self.assertFalse(feasible(U, M, 2, flat_factor(Fraction(88, 117))))
        self.assertEqual(min_shared(U, M, T12), 1)
        con, unc = max_welfare_under_mms(U, M, 2, T12)
        self.assertEqual((con, unc), (Fraction(122), Fraction(122)))
        con, unc = max_welfare_under_mms(
            U, M, 2, flat_factor(Fraction(3, 4)))
        self.assertEqual((con, unc), (Fraction(120), Fraction(122)))


if __name__ == "__main__":
    unittest.main()
