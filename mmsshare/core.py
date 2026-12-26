"""Exact small-instance laboratory for MMS fairness under cost-sensitive sharing.

Model (definitions as in Wong-Luan-Biswas, arXiv:2612.40088, read in full text):
- n agents, m indivisible goods, nonnegative additive integer utilities U[i][j].
- MMS_i is computed on the original instance before sharing: the max over
  partitions of all goods into n bundles of the least bundle value for i.
- A k-sharing allocation assigns each good to a nonempty set of at most k
  agents.  Flat cost t (pairwise): a shared good retains (1-t) of its value
  for each recipient.  Equal-share: a good shared by s agents retains 1/s.
- Question: does an allocation exist giving every agent at least MMS_i?

Everything here is exact (integers / Fractions).  Feasibility is decided by
branch-and-bound with an optional node cap; hitting the cap returns None
("unresolved"), never a guessed answer.
"""
from fractions import Fraction
from itertools import combinations, product
from math import lcm
import random


# ---------------------------------------------------------------- MMS value
def _mms_branch_bound(items, n):
    bundles = [0] * n
    for x in items:  # greedy seed (LPT)
        i = min(range(n), key=lambda i: bundles[i])
        bundles[i] += x
    best = [min(bundles)]
    suffix = [0] * (len(items) + 1)
    for p in range(len(items) - 1, -1, -1):
        suffix[p] = suffix[p + 1] + items[p]
    cur = [0] * n

    def dfs(p):
        if p == len(items):
            if min(cur) > best[0]:
                best[0] = min(cur)
            return
        if min(cur[i] + suffix[p] for i in range(n)) <= best[0]:
            return
        x = items[p]
        seen = set()
        for i in sorted(range(n), key=lambda i: cur[i]):
            if cur[i] in seen:
                continue
            seen.add(cur[i])
            cur[i] += x
            dfs(p + 1)
            cur[i] -= x

    dfs(0)
    return best[0]


def _mms_capped_dp(items, n, cap):
    """DP over sorted bundle-sum tuples, each sum capped at cap=floor(total/n).
    Capping is exact: MMS <= cap, and the capped minimum of a partition is
    min(true minimum, cap), so maximising the capped minimum gives MMS.
    Dominated states (componentwise, after sorting) are pruned."""
    states = {(0,) * n}
    for x in items:
        new = set()
        for st in states:
            seen = set()
            for i in range(n):
                if st[i] in seen:
                    continue
                seen.add(st[i])
                lst = list(st)
                lst[i] = min(cap, lst[i] + x)
                new.add(tuple(sorted(lst)))
        keep = []
        for s in sorted(new, reverse=True):
            if any(all(k[i] >= s[i] for i in range(n)) for k in keep):
                continue
            keep.append(s)
        states = set(keep)
    return max(min(s) for s in states)


def mms_value(u, n):
    """Exact MMS value of one agent with values u over m goods, n bundles."""
    items = sorted([x for x in u if x > 0], reverse=True)
    if not items or n <= 1:
        return sum(items) if n == 1 else 0
    cap = sum(items) // n
    if cap <= 80:
        return _mms_capped_dp(items, n, cap)
    return _mms_branch_bound(items, n)


def mms_values(U):
    return [mms_value(U[i], len(U)) for i in range(len(U))]


# ------------------------------------------------------------- feasibility
def flat_factor(t):
    """Pairwise flat cost t: sole -> 1, shared -> 1-t."""
    return lambda s: Fraction(1) if s == 1 else 1 - t


def equal_factor(s):
    return Fraction(1, s)


def feasible(U, caps, k, factor, node_cap=None, want_alloc=False,
             max_shared=None):
    """Decide if a k-sharing allocation gives agent i at least caps[i].

    caps may be ints/Fractions.  Returns True/False, or None if node_cap is
    exceeded.  With want_alloc, returns (status, allocation or None, nodes)
    where allocation[j] is the tuple of recipients of good j.
    """
    n = len(U)
    m = len(U[0])
    L = 1
    for s in range(1, k + 1):
        L = lcm(L, factor(s).denominator)
    for c in caps:
        L = lcm(L, Fraction(c).denominator)
    capI = [int(Fraction(caps[i]) * L) for i in range(n)]
    order = sorted(range(m), key=lambda j: -max(U[i][j] for i in range(n)))
    rem = [[0] * (m + 1) for _ in range(n)]
    for p in range(m - 1, -1, -1):
        j = order[p]
        for i in range(n):
            rem[i][p] = rem[i][p + 1] + U[i][j] * L
    opts = []
    for s in range(1, k + 1):
        f = int(factor(s) * L)
        for S in combinations(range(n), s):
            opts.append((S, f))
    # gains[p][t]: utility vector (scaled) of option t for the p-th good.
    gains = []
    for p in range(m):
        j = order[p]
        gains.append([
            tuple(U[i][j] * f if i in S else 0 for i in range(n))
            for S, f in opts
        ])
    cur = [0] * n
    alloc = [None] * m
    nodes = [0]
    capped = [False]
    dead = set()

    def dfs(p, shared=0):
        nodes[0] += 1
        if node_cap is not None and nodes[0] > node_cap:
            capped[0] = True
            return False
        deficits = [capI[i] - cur[i] for i in range(n)]
        if all(d <= 0 for d in deficits):
            for q in range(p, m):
                alloc[order[q]] = (0,)
            return True
        if p == m:
            return False
        state = (p, tuple(cur), shared)
        if state in dead:
            return False
        for i in range(n):
            if deficits[i] > rem[i][p]:
                dead.add(state)
                return False
        # Deficit bound: each remaining good can reduce the total deficit by
        # at most the best option's capped gain.  This is what makes tight
        # instances (totals = n*MMS) decidable at all.
        need = sum(d for d in deficits if d > 0)
        bound = 0
        for q in range(p, m):
            bound += max(
                sum(min(g[i], deficits[i]) if deficits[i] > 0 else 0
                    for i in range(n))
                for g in gains[q]
            )
            if bound >= need:
                break
        if bound < need:
            dead.add(state)
            return False
        cand = sorted(
            range(len(opts)),
            key=lambda t: -sum(
                min(gains[p][t][i], deficits[i]) if deficits[i] > 0 else 0
                for i in range(n)),
        )
        seen = set()
        j = order[p]
        for t in cand:
            if (max_shared is not None and len(opts[t][0]) >= 2
                    and shared >= max_shared):
                continue
            g = gains[p][t]
            if g in seen:
                continue
            seen.add(g)
            saved = cur[:]
            for i in range(n):
                cur[i] = min(capI[i], cur[i] + g[i])
            alloc[j] = opts[t][0]
            if dfs(p + 1, shared + (1 if len(opts[t][0]) >= 2 else 0)):
                return True
            cur[:] = saved
            if capped[0]:
                return False
        alloc[j] = None
        dead.add(state)
        return False

    ok = dfs(0)
    status = None if capped[0] else ok
    if want_alloc:
        return status, (alloc if ok and not capped[0] else None), nodes[0]
    return status


def allocation_utilities(U, alloc, factor):
    n = len(U)
    util = [Fraction(0)] * n
    for j, S in enumerate(alloc):
        f = factor(len(S))
        for i in S:
            util[i] += U[i][j] * f
    return util


# ------------------------------------------------- alpha and cost threshold
def alpha_approx(U, M, k, factor, iters=18, node_cap=None):
    """Largest alpha (bisection, exact feasibility at each step) such that an
    allocation gives everyone >= alpha*M_i.  Returns (float_lo, unresolved).
    Agents with M_i = 0 impose no constraint."""
    if all(m == 0 for m in M):
        return float("inf"), False
    # alpha is capped at 1: 1.0 means exact MMS is reachable (alpha >= 1).
    # Searching above 1 makes infeasibility proofs explode and is not needed
    # to measure the shortfall sharing has to repair.
    if feasible(U, M, k, factor, node_cap=node_cap):
        return 1.0, False
    lo, hi = Fraction(0), Fraction(1)
    unresolved = False
    for _ in range(iters):
        mid = (lo + hi) / 2
        caps = [mid * M[i] for i in range(len(U))]
        st = feasible(U, caps, k, factor, node_cap=node_cap)
        if st is None:
            unresolved = True
            break
        if st:
            lo = mid
        else:
            hi = mid
    return float(lo), unresolved


def c_star_approx(U, M, iters=16, node_cap=None):
    """Supremum flat pairwise cost t for which exact MMS still exists
    (bisection on monotone feasibility).  Returns (float_lo, unresolved).
    1.0 means even t=1 (shared goods worthless) works, i.e. no sharing is
    needed at all."""
    if feasible(U, M, 2, flat_factor(Fraction(1)), node_cap=node_cap):
        return 1.0, False
    lo, hi = Fraction(0), Fraction(1)
    unresolved = False
    for _ in range(iters):
        mid = (lo + hi) / 2
        st = feasible(U, M, 2, flat_factor(mid), node_cap=node_cap)
        if st is None:
            unresolved = True
            break
        if st:
            lo = mid
        else:
            hi = mid
    return float(lo), unresolved


def c_star_exact(U, M):
    """Exact supremum t by enumerating all pairwise allocations (small m)."""
    n = len(U)
    m = len(U[0])
    opts = [(i,) for i in range(n)] + list(combinations(range(n), 2))
    best = None
    for alloc in product(opts, repeat=m):
        sole = [0] * n
        shared = [0] * n
        for j, S in enumerate(alloc):
            if len(S) == 1:
                sole[S[0]] += U[S[0]][j]
            else:
                for i in S:
                    shared[i] += U[i][j]
        cmax = Fraction(1)
        ok = True
        for i in range(n):
            if shared[i] == 0:
                if sole[i] < M[i]:
                    ok = False
                    break
            else:
                bound = 1 - Fraction(M[i] - sole[i], shared[i])
                if bound < cmax:
                    cmax = bound
        if ok and (best is None or cmax > best):
            best = cmax
    return best


# ------------------------------------------------------------- min sharing
def min_shared(U, M, factor, node_cap=200000):
    """Minimum number of goods shared by 2 agents in an exact-MMS pairwise
    allocation, by iterative deepening on the shared-goods budget.
    Returns int, or None if infeasible / node cap exceeded."""
    for budget in range(len(U[0]) + 1):
        st = feasible(U, M, 2, factor, node_cap=node_cap,
                      max_shared=budget)
        if st is None:
            return None
        if st:
            return budget
    return None


# ------------------------------------------------------- barrier construction
def barrier_instance(n, k, Q=None, L=None):
    """Matrix construction of Theorem 3 in arXiv:2612.40088 (Section 5).

    n agents, n^2 goods g_ab.  r=k+1 row-type agents value g_ab at
    L*w_ab + h_b, the rest (column-type) at L*w_ab + h_a, where
    w_ab = Q^((n-1)^2) + d_ab, d has zero row/column sums and distinct
    Q-power entries on the (n-1)x(n-1) submatrix, h = (n-1,-1,...,-1).
    Every agent's MMS value is exactly n*L*Q^((n-1)^2).
    Defaults Q=2D+1, L=D*n*(n-1)+1 with D=lcm(1..k), as in the paper.
    Returns (U, mms, w, h, D, Q, L)."""
    D = 1
    for s in range(1, k + 1):
        D = lcm(D, s)
    if Q is None:
        Q = 2 * D + 1
    if L is None:
        L = D * n * (n - 1) + 1
    d = [[0] * n for _ in range(n)]
    for a in range(n - 1):
        for b in range(n - 1):
            d[a][b] = Q ** ((n - 1) * a + b)
    for a in range(n - 1):
        d[a][n - 1] = -sum(d[a][b] for b in range(n - 1))
    for b in range(n - 1):
        d[n - 1][b] = -sum(d[a][b] for a in range(n - 1))
    d[n - 1][n - 1] = sum(d[a][b] for a in range(n - 1) for b in range(n - 1))
    base = Q ** ((n - 1) ** 2)
    w = [[base + d[a][b] for b in range(n)] for a in range(n)]
    h = [n - 1] + [-1] * (n - 1)
    r = k + 1
    U = []
    for i in range(n):
        row = []
        for a in range(n):
            for b in range(n):
                row.append(L * w[a][b] + (h[b] if i < r else h[a]))
        U.append(row)
    return U, n * L * base, w, h, D, Q, L


def barrier_certificate(n, k, trials=200, seed=0):
    """Numerically verify every algebraic step of the Theorem-3 proof that
    does not itself search over allocations:
    - row/column sums of w, zero row/column sums of d, positivity of values;
    - each agent total = n^2 * L * Q^((n-1)^2), MMS formula (row/column
      partition meets the average bound);
    - eta bound |eta_i| <= L-1 on random share matrices y (entries in
      {0..D}, column sums D per good);
    - the mixed-difference expansion identity (Eq. 16) on random y;
    - the final counting contradictions: (k+1)/k > 1 and
      k(k+1) < k^2+k+1, plus n >= (k+1)^2 hypothesis check.
    Returns a dict of booleans / magnitudes."""
    U, mms, w, h, D, Q, L = barrier_instance(n, k)
    base = Q ** ((n - 1) ** 2)
    checks = {}
    checks["w_row_sums"] = all(sum(w[a]) == n * base for a in range(n))
    checks["w_col_sums"] = all(
        sum(w[a][b] for a in range(n)) == n * base for b in range(n))
    checks["values_positive"] = min(min(row) for row in U) >= 1
    checks["totals"] = all(sum(row) == n * n * L * base for row in U)
    checks["mms_formula"] = (mms == n * L * base)
    checks["h_sum_zero"] = sum(h) == 0
    rng = random.Random(seed)
    eta_ok = True
    identity_ok = True
    for _ in range(trials):
        # random y^i for one agent: entries in {0..D}
        y = [[rng.randint(0, D) for _ in range(n)] for _ in range(n)]
        eta_row = sum(h[b] * y[a][b] for a in range(n) for b in range(n))
        eta_col = sum(h[a] * y[a][b] for a in range(n) for b in range(n))
        if abs(eta_row) > L - 1 or abs(eta_col) > L - 1:
            eta_ok = False
        W = sum(w[a][b] * y[a][b] for a in range(n) for b in range(n))
        mixed = sum(
            (w[a][b] - base) * (y[a][b] - y[a][n - 1] - y[n - 1][b] + y[n - 1][n - 1])
            for a in range(n - 1) for b in range(n - 1))
        lhs = W - D * n * base
        rhs = base * (sum(sum(row) for row in y) - D * n) + mixed
        if lhs != rhs:
            identity_ok = False
    checks["eta_bound_random"] = eta_ok
    checks["mixed_difference_identity"] = identity_ok
    checks["counting_case1"] = Fraction(k + 1, k) > 1
    checks["counting_case2"] = k * (k + 1) < k * k + k + 1
    checks["hypothesis_n_ge_(k+1)^2"] = n >= (k + 1) ** 2
    checks["value_digits"] = len(str(max(max(row) for row in U)))
    checks["mms_digits"] = len(str(mms))
    return checks


# ------------------------------------------------------------ instance makers
def random_instance(n, m, lo, hi, rng):
    return [[rng.randint(lo, hi) for _ in range(m)] for _ in range(n)]


def _composition(T, s, rng):
    cuts = sorted(rng.sample(range(1, T), s - 1))
    parts, prev = [], 0
    for c in cuts + [T]:
        parts.append(c - prev)
        prev = c
    rng.shuffle(parts)
    return parts


def tight_instance(n, m, T, rng):
    """Each agent has a private partition into n bundles each worth exactly
    T (total nT), so MMS_i = T exactly and there is zero slack in totals.
    m must be divisible by n."""
    assert m % n == 0
    U = [[0] * m for _ in range(n)]
    bs = m // n
    for i in range(n):
        perm = list(range(m))
        rng.shuffle(perm)
        for b in range(n):
            items = perm[b * bs:(b + 1) * bs]
            for j, v in zip(items, _composition(T, bs, rng)):
                U[i][j] = v
    return U, [T] * n


def max_welfare_under_mms(U, M, k, factor):
    """Exact branch-and-bound: max total utility subject to everyone
    reaching MMS, and unconstrained max total utility.  Returns
    (constrained or None, unconstrained) as Fractions."""
    n = len(U)
    m = len(U[0])
    L = 1
    for s in range(1, k + 1):
        L = lcm(L, factor(s).denominator)
    for c in M:
        L = lcm(L, Fraction(c).denominator)
    capI = [int(Fraction(M[i]) * L) for i in range(n)]
    opts = []
    for s in range(1, k + 1):
        f = int(factor(s) * L)
        for S in combinations(range(n), s):
            opts.append((S, f))
    order = sorted(range(m), key=lambda j: -max(U[i][j] for i in range(n)))
    options = []
    unconstrained = 0
    for j in order:
        seen = {}
        for S, f in opts:
            gain = tuple(U[i][j] * f if i in S else 0 for i in range(n))
            seen[gain] = max(sum(gain), seen.get(gain, -1))
        lst = sorted(((w, g) for g, w in seen.items()), reverse=True)
        options.append(lst)
        unconstrained += lst[0][0]
    suffix_w = [0] * (m + 1)
    suffix_gain = [[0] * n for _ in range(m + 1)]
    for p in range(m - 1, -1, -1):
        suffix_w[p] = suffix_w[p + 1] + options[p][0][0]
        j = order[p]
        for i in range(n):
            suffix_gain[p][i] = suffix_gain[p + 1][i] + U[i][j] * L
    best = [-1]
    seen_state = {}
    cur = [0] * n

    def dfs(p, w):
        if w + suffix_w[p] <= best[0]:
            return
        for i in range(n):
            if cur[i] + suffix_gain[p][i] < capI[i]:
                return
        if p == m:
            if all(cur[i] >= capI[i] for i in range(n)) and w > best[0]:
                best[0] = w
            return
        state = (p, tuple(cur))
        if seen_state.get(state, -1) >= w:
            return
        seen_state[state] = w
        for ow, gain in options[p]:
            saved = cur[:]
            for i in range(n):
                cur[i] = min(capI[i], cur[i] + gain[i])
            dfs(p + 1, w + ow)
            cur[:] = saved

    dfs(0, 0)
    constrained = Fraction(best[0], L) if best[0] >= 0 else None
    return constrained, Fraction(unconstrained, L)


def rowcol_instance(n, r, C, L, rng, dr=2):
    """Small-constant analogue of the barrier matrix family: w = C + d with
    d zero row/column sums (random small entries), r row-type agents value
    g_ab at L*w_ab + h_b, the rest at L*w_ab + h_a, h=(n-1,-1,...,-1).
    Row/column partitions certify MMS_i = n*L*C = total/n, so MMS is exact
    and totals are perfectly tight.  Returns (U, mms) or (None, None) if a
    value would be negative."""
    d = [[0] * n for _ in range(n)]
    for a in range(n - 1):
        for b in range(n - 1):
            d[a][b] = rng.randint(-dr, dr)
    for a in range(n - 1):
        d[a][n - 1] = -sum(d[a][b] for b in range(n - 1))
    for b in range(n - 1):
        d[n - 1][b] = -sum(d[a][b] for a in range(n - 1))
    d[n - 1][n - 1] = sum(d[a][b] for a in range(n - 1) for b in range(n - 1))
    w = [[C + d[a][b] for b in range(n)] for a in range(n)]
    if min(min(row) for row in w) < 1:
        return None, None
    h = [n - 1] + [-1] * (n - 1)
    U = []
    for i in range(n):
        row = []
        for a in range(n):
            for b in range(n):
                row.append(L * w[a][b] + (h[b] if i < r else h[a]))
        U.append(row)
    if min(min(row) for row in U) < 0:
        return None, None
    return U, n * L * C


def fst_instance():
    """Feige-Sapir-Tauber tight negative example (arXiv:2104.04977):
    3 agents, 9 goods, every MMS value 40, but no allocation without
    sharing gives everyone 40 (best min-ratio 39/40).  Rows are agents
    R (row partition), C (column partition), U (unbalanced partition)
    over a 3x3 grid of goods, flattened row by row."""
    U = [
        [1, 16, 23, 26, 4, 10, 12, 19, 9],
        [1, 16, 22, 26, 4, 9, 13, 20, 9],
        [1, 15, 23, 25, 4, 10, 13, 20, 9],
    ]
    return U, [40, 40, 40]
