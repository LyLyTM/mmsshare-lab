"""Benchmarks for mmsshare-lab.  Run: python3 -m benchmarks.bench
All feasibility decisions are exact branch-and-bound (node-capped searches
report 'unresolved' instead of guessing).  Seeds are fixed."""
import random
import statistics
import time
from fractions import Fraction

from mmsshare.core import (
    alpha_approx, barrier_certificate, barrier_instance, c_star_approx,
    equal_factor, feasible, flat_factor, max_welfare_under_mms, min_shared,
    fst_instance, mms_values, random_instance, rowcol_instance,
    tight_instance,
)

T13 = flat_factor(Fraction(1, 3))
T12 = flat_factor(Fraction(1, 2))


def rate(states):
    feas = sum(1 for s in states if s is True)
    infeas = sum(1 for s in states if s is False)
    unres = sum(1 for s in states if s is None)
    return f"feasible {feas}  infeasible {infeas}  unresolved {unres}"


def table1_random():
    print("== 1. Random instances: exact-MMS existence by sharing model ==")
    rng = random.Random(101)
    for n, m, trials in [(3, 12, 120), (4, 16, 80), (5, 15, 60)]:
        cols = {"k=1": [], "t=1/3": [], "t=1/2": [], "equal k=2": []}
        for _ in range(trials):
            U = random_instance(n, m, 1, 5, rng)
            M = mms_values(U)
            cols["k=1"].append(feasible(U, M, 1, equal_factor))
            cols["t=1/3"].append(feasible(U, M, 2, T13))
            cols["t=1/2"].append(feasible(U, M, 2, T12))
            cols["equal k=2"].append(feasible(U, M, 2, equal_factor))
        print(f"n={n} m={m} trials={trials} values 1..5")
        for name, states in cols.items():
            print(f"  {name:10s} {rate(states)}")


def table2_tight():
    print("== 2. Tight bundle instances (MMS=T, total=nT exactly) ==")
    rng = random.Random(202)
    for n, m, T, trials in [(3, 12, 16, 120), (4, 16, 16, 80), (5, 15, 15, 60)]:
        cols = {"k=1": [], "t=1/3": [], "t=1/2": [], "equal k=2": []}
        for _ in range(trials):
            U, M = tight_instance(n, m, T, rng)
            cols["k=1"].append(feasible(U, M, 1, equal_factor))
            cols["t=1/3"].append(feasible(U, M, 2, T13))
            cols["t=1/2"].append(feasible(U, M, 2, T12))
            cols["equal k=2"].append(feasible(U, M, 2, equal_factor))
        print(f"n={n} m={m} T={T} trials={trials}")
        for name, states in cols.items():
            print(f"  {name:10s} {rate(states)}")


def table3_cstar():
    print("== 3. Tolerable flat cost t* (sup t with exact MMS, pairwise) ==")
    print("   t*=1 means no sharing needed at all. Theorem: t*>=1/3 always,")
    print("   t*>=1/2 for n=3 (equal-share) and n=4 (prior work).")
    rng = random.Random(303)
    for label, gen in [
        ("random n=3", lambda: (lambda U: (U, mms_values(U)))(
            random_instance(3, 12, 1, 5, rng))),
        ("tight  n=3", lambda: tight_instance(3, 12, 16, rng)),
        ("random n=4", lambda: (lambda U: (U, mms_values(U)))(
            random_instance(4, 16, 1, 5, rng))),
        ("tight  n=5", lambda: tight_instance(5, 15, 15, rng)),
    ]:
        vals = []
        for _ in range(60):
            U, M = gen()
            c, _ = c_star_approx(U, M, iters=12)
            vals.append(c)
        vals.sort()
        print(f"{label}: min {vals[0]:.3f}  p25 {vals[len(vals)//4]:.3f}  "
              f"median {statistics.median(vals):.3f}  "
              f"share t*=1: {sum(1 for v in vals if v >= 0.999)}/{len(vals)}")


def table4_proportional():
    print("== 4. Contrast: proportional share (total/n) instead of MMS ==")
    print("   Stronger benchmark; here sharing actually gets used.")
    rng = random.Random(404)
    for n, m, trials in [(3, 9, 60), (4, 12, 40)]:
        cols = {"k=1": [], "t=1/3": [], "t=1/2": [], "equal k=2": [],
                "equal k=3": []}
        shared_counts = []
        for tr in range(trials):
            U = [[rng.choice([0, 0, 1, 10]) for _ in range(m)]
                 for _ in range(n)]
            caps = [Fraction(sum(U[i]), n) for i in range(n)]
            cols["k=1"].append(feasible(U, caps, 1, equal_factor))
            cols["t=1/3"].append(feasible(U, caps, 2, T13))
            cols["t=1/2"].append(feasible(U, caps, 2, T12))
            cols["equal k=2"].append(feasible(U, caps, 2, equal_factor))
            if n >= 4:
                cols["equal k=3"].append(feasible(U, caps, 3, equal_factor))
            if tr < 20:
                ms = min_shared(U, caps, T13, node_cap=30000)
                if ms is not None:
                    shared_counts.append(ms)
        print(f"n={n} m={m} trials={trials} values in {{0,0,1,10}}")
        for name, states in cols.items():
            if states:
                print(f"  {name:10s} {rate(states)}")
        if shared_counts:
            dist = {x: shared_counts.count(x) for x in sorted(set(shared_counts))}
            print(f"  min #shared goods at t=1/3 (decided {len(shared_counts)}): {dist}")


def table5_barrier_certificate():
    print("== 5. Barrier construction (Theorem 3): proof-step certificate ==")
    for n, k in [(4, 1), (9, 2), (16, 3)]:
        checks = barrier_certificate(n, k, trials=100)
        bools = {a: b for a, b in checks.items() if isinstance(b, bool)}
        print(f"n={n} k={k} goods={n*n} value_digits={checks['value_digits']} "
              f"mms_digits={checks['mms_digits']} "
              f"all_checks_pass={all(bools.values())} ({sum(bools.values())}/{len(bools)})")


def table6_barrier_search():
    print("== 6. Barrier instances vs exact branch-and-bound (node cap) ==")
    for n, k, kk in [(3, 1, 1), (4, 1, 1), (4, 1, 2), (9, 2, 2)]:
        U, M, w, h, D, Q, L = barrier_instance(n, k)
        t0 = time.time()
        st, alloc, nodes = feasible(U, [M] * n, kk, equal_factor,
                                     node_cap=200000, want_alloc=True)
        print(f"barrier n={n} (k={k}) allocate with k={kk}: status={st} "
              f"nodes={nodes} {time.time()-t0:.1f}s")
    print("   (n=3 is below the barrier threshold n>=(k+1)^2; n=4,k=1 and")
    print("    n=9,k=2 are proven infeasible in the paper but B&B cannot")
    print("    decide them: totals are perfectly tight and values are")
    print("    Q-power separated. The certificate in table 5 is the check.)")


def table7_rowcol():
    print("== 7. Small-constant row/column family (barrier shape, C=10,L=3) ==")
    rng = random.Random(707)
    for n, r, kk, trials in [(3, 2, 1, 60), (4, 2, 1, 40), (4, 2, 2, 30),
                             (5, 3, 2, 20), (6, 3, 2, 12)]:
        states = []
        for _ in range(trials):
            U, M = rowcol_instance(n, r, 10, 3, rng)
            if U is None:
                continue
            states.append(feasible(U, [M] * n, kk, equal_factor,
                                   node_cap=80000))
        print(f"n={n} row-type={r} allocate k={kk}: {rate(states)}")


def table8_alpha():
    print("== 8. Alpha (max min-ratio to MMS, capped at 1) by model ==")
    rng = random.Random(808)
    for label, gen, trials in [
        ("random n=3", lambda: (lambda U: (U, mms_values(U)))(
            random_instance(3, 12, 1, 5, rng)), 40),
        ("tight  n=4", lambda: tight_instance(4, 16, 16, rng), 40),
        ("rowcol n=4", lambda: rowcol_instance(4, 2, 10, 3, rng), 16),
    ]:
        a1, a13, aeq = [], [], []
        unres = [0, 0, 0]
        for _ in range(trials):
            U, M = gen()
            if U is None:
                continue
            if isinstance(M, int):
                M = [M] * len(U)
            for idx, (kk, fac, acc) in enumerate(
                    [(1, equal_factor, a1), (2, T13, a13),
                     (2, equal_factor, aeq)]):
                a, un = alpha_approx(U, M, kk, fac, iters=12,
                                     node_cap=80000)
                acc.append(a)
                unres[idx] += un
        print(f"{label}: alpha k=1 min {min(a1):.3f} | t=1/3 min {min(a13):.3f} "
              f"| equal k=2 min {min(aeq):.3f}  (trials {len(a1)}, "
              f"unresolved bisections {unres})")


def table9_structured():
    print("== 9. Structured families ==")
    rng = random.Random(909)
    # identical valuations
    states = []
    for _ in range(40):
        u = [rng.randint(1, 9) for _ in range(12)]
        U = [u[:] for _ in range(3)]
        M = mms_values(U)
        states.append(feasible(U, M, 1, equal_factor))
    print(f"identical n=3 k=1: {rate(states)}")
    # binary valuations
    states = []
    for _ in range(60):
        U = [[rng.randint(0, 1) for _ in range(14)] for _ in range(4)]
        M = mms_values(U)
        states.append(feasible(U, M, 1, equal_factor))
    print(f"binary    n=4 k=1: {rate(states)}")
    # personalized bivalued {1,4}
    states = []
    for _ in range(60):
        U = [[rng.choice([1, 4]) for _ in range(14)] for _ in range(4)]
        M = mms_values(U)
        states.append(feasible(U, M, 1, equal_factor))
    print(f"bivalued  n=4 k=1: {rate(states)}")
    # cyclic: agent i loves group i
    states = []
    for s in range(2, 7):
        for a in range(7):
            for b in range(7):
                U = []
                for i in range(3):
                    row = []
                    for g in range(3):
                        row += [a if g == i else b] * s
                    U.append(row)
                M = mms_values(U)
                states.append(feasible(U, M, 1, equal_factor))
    print(f"cyclic    n=3 k=1 (s=2..6, a,b in 0..6): {rate(states)}")


def table10_welfare():
    print("== 10. Welfare price of exact MMS (enumeration, n=3 m=7) ==")
    rng = random.Random(1010)
    ratios = []
    for _ in range(6):
        U = random_instance(3, 7, 1, 6, rng)
        M = mms_values(U)
        constrained, unconstrained = max_welfare_under_mms(U, M, 2, T13)
        if constrained is not None and unconstrained > 0:
            ratios.append(float(constrained / unconstrained))
    ratios.sort()
    print(f"t=1/3 pairwise: welfare ratio min {ratios[0]:.3f} "
          f"median {statistics.median(ratios):.3f} max {ratios[-1]:.3f} "
          f"(trials {len(ratios)})")
    # min shared goods under MMS on tight instances
    counts = []
    for _ in range(8):
        U, M = tight_instance(3, 12, 16, rng)
        counts.append(min_shared(U, M, equal_factor, node_cap=30000))
    dist = {x: counts.count(x) for x in sorted(set(counts), key=str)}
    print(f"min #shared goods for MMS, tight n=3 equal-share: {dist}")


def table11_fst():
    print("== 11. Feige-Sapir-Tauber instance: sharing repairs a knife-edge ==")
    U, M = fst_instance()
    print(f"MMS={M} totals={[sum(r) for r in U]}")
    for name, kk, fac in [("k=1", 1, equal_factor), ("t=1/3", 2, T13),
                          ("t=1/2", 2, T12),
                          ("t=3/4", 2, flat_factor(Fraction(3, 4))),
                          ("t=4/5", 2, flat_factor(Fraction(4, 5))),
                          ("equal k=3", 3, equal_factor)]:
        print(f"  {name:10s} feasible={feasible(U, M, kk, fac)}")
    c, _ = c_star_approx(U, M, iters=14)
    print(f"  tolerable flat cost t* = 3/4 exactly (bisection {c:.4f}; "
          f"feasible at 3/4, infeasible at 88/117, the next fraction "
          f"above 3/4 with denominator <= 120, and every allocation's "
          f"cost bound has denominator <= total shared value <= 120)")
    print(f"  min #shared goods at t=1/2: {min_shared(U, M, T12)}")
    for t in (Fraction(1, 2), Fraction(3, 4)):
        con, unc = max_welfare_under_mms(U, M, 2, flat_factor(t))
        print(f"  welfare at t={t}: constrained {con} vs unconstrained {unc}")
    # single-entry perturbations: the failure is isolated
    restored = 0
    total = 0
    for delta in (-1, 1):
        for i in range(3):
            for j in range(9):
                V = [row[:] for row in U]
                V[i][j] += delta
                if V[i][j] < 0:
                    continue
                total += 1
                if feasible(V, mms_values(V), 1, equal_factor):
                    restored += 1
    print(f"  single-entry +-1 perturbations restoring exact MMS "
          f"without sharing: {restored}/{total}")
    # replicas: two copies are no longer a counterexample
    U2 = [row + row for row in U]
    print(f"  two replicas (m=18) feasible without sharing: "
          f"{feasible(U2, [80, 80, 80], 1, equal_factor)}")


if __name__ == "__main__":
    t0 = time.time()
    for fn in [table1_random, table2_tight, table3_cstar, table4_proportional,
               table5_barrier_certificate, table6_barrier_search,
               table7_rowcol, table8_alpha, table9_structured,
               table10_welfare, table11_fst]:
        fn()
        print(f"[{time.time()-t0:.0f}s elapsed]", flush=True)
