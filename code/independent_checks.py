"""Independent checks of claims in the paper that the other programs do not test directly.
Exact fractions where the claim is exact; linear programs elsewhere.
Run: python independent_checks.py
"""
from fractions import Fraction as F
import itertools
import numpy as np
from scipy.optimize import linprog

rng = np.random.default_rng(7)


def pv(c, q):
    return sum(x * q ** t for t, x in enumerate(c))


def K(c, qi, qj, k):
    return sum(qi ** t * ct * max(F(0), (qj / qi) ** t - k) for t, ct in enumerate(c))


def feasible(c, qs, d, tol=1e-9):
    """Direct LP: is there x >= 0 with sum_i x_it <= c_t and sum_t q_i^t x_it >= d_i ?"""
    n, T = len(qs), len(c)
    M, b = [], []
    for t in range(T):
        row = np.zeros(n * T); row[t:n * T:T] = 1; M.append(row); b.append(float(c[t]))
    for i in range(n):
        row = np.zeros(n * T); row[i * T:(i + 1) * T] = -np.array([float(qs[i]) ** t for t in range(T)])
        M.append(row); b.append(-float(d[i]) + tol)
    sol = linprog(np.zeros(n * T), A_ub=M, b_ub=b, bounds=(0, None), method="highs")
    return sol.status == 0


def frontier_vertices(c, qi, qj):
    """Vertices of the two-creditor frontier: give dates to j in decreasing order of u_t."""
    T = len(c)
    order = sorted(range(T), key=lambda t: -(qj / qi) ** t)
    Zi = pv(c, qi)
    di, dj = Zi, F(0)
    out = [(di, dj)]
    for t in order:
        di -= qi ** t * c[t]
        dj += qj ** t * c[t]
        out.append((di, dj))
    return out


# 1. Theorem 1(i): inclusion of two-creditor sets <=> ordering of the K transforms.
#    Profiles with the same two present values, T = 3 or 4 dates, random rational data.
n_incl = n_not = 0
for trial in range(400):
    T = int(rng.integers(3, 6))
    qi, qj = F(1), F(int(rng.integers(2, 10)), 10)
    if rng.random() < 0.5:
        qi = F(int(rng.integers(6, 10)), 10); qj = qi * F(int(rng.integers(2, 9)), 10)
    base = [F(int(rng.integers(0, 9))) for _ in range(T)]
    # perturbation in the null space of the two PV conditions: coefficients of (z-qi)(z-qj)*z^s
    s = int(rng.integers(0, T - 2))
    pert = [F(0)] * T
    for j, v in enumerate([qi * qj, -(qi + qj), F(1)]):
        pert[s + j] += v
    scale = F(int(rng.integers(-6, 7)), 4)
    alt = [x + scale * v for x, v in zip(base, pert)]
    if min(alt) < 0 or alt == base or pv(base, qi) == 0:
        continue
    assert pv(base, qi) == pv(alt, qi) and pv(base, qj) == pv(alt, qj)
    knots = sorted(set([(qj / qi) ** t for t in range(T)]))
    diff = [K(base, qi, qj, k) - K(alt, qi, qj, k) for k in knots]
    k_dominates = min(diff) >= 0            # K_base >= K_alt everywhere (piecewise linear: knots suffice)
    # direct test of F(base) containing F(alt): every frontier vertex of alt is feasible under base
    contains = all(feasible(base, [qi, qj], v) for v in frontier_vertices(alt, qi, qj))
    assert contains == k_dominates, (base, alt, qi, qj)
    n_incl += contains; n_not += (not contains)
print(f"1. Theorem 1(i): {n_incl + n_not} profile pairs, inclusion by direct LP agrees with the K ordering "
      f"({n_incl} nested, {n_not} not nested).")

# 2. Corollary 1 on the paper's own three-creditor example, all three pairs, by direct LP.
c, ct = [F(0), F(7), F(0), F(8)], [F(1), F(0), F(14), F(0)]
qs3 = [F(1), F(1, 2), F(1, 4)]
for qi, qj in itertools.combinations(qs3, 2):
    a_in_b = all(feasible(ct, [qi, qj], v) for v in frontier_vertices(c, qi, qj))
    b_in_a = all(feasible(c, [qi, qj], v) for v in frontier_vertices(ct, qi, qj))
    assert not a_in_b and not b_in_a
print("2. Corollary 1: in the example with factors 1, 1/2, 1/4 no pair's sets are nested (direct LP, all three pairs).")

# 3. Appendix A example: weights (1,2,1), required 37/8 against 36/8, repair 1/8 by a direct LP.
#    Nodes: A0, A1, A2, B0, B1, B2 (+ optional root). P's root row weights 1/2 per node (1 at the root);
#    I's A row weights (1, 1/2, 1/4) on A nodes; I's B row likewise on B nodes.
def tree_gap(extra_root=0.0, extra_B0=0.0, minimize=None):
    cap = [1, 0, 2, 0 + extra_B0, 3, 0, extra_root]          # last node is the root
    nv = 7
    # variables: xP[7], xI[7], (z_root, z_B0 when minimizing)
    nz = 2 if minimize else 0
    M, b = [], []
    for v in range(nv):
        row = np.zeros(2 * nv + nz); row[v] = 1; row[nv + v] = 1
        if minimize and v == 6: row[2 * nv] = -1
        if minimize and v == 3: row[2 * nv + 1] = -1
        M.append(row); b.append(cap[v])
    row = np.zeros(2 * nv + nz); row[0:6] = -0.5; row[6] = -1; M.append(row); b.append(-7 / 8)   # P root row
    row = np.zeros(2 * nv + nz); row[nv + 0:nv + 3] = [-1, -.5, -.25]; M.append(row); b.append(-5 / 4)
    row = np.zeros(2 * nv + nz); row[nv + 3:nv + 6] = [-1, -.5, -.25]; M.append(row); b.append(-5 / 4)
    obj = np.zeros(2 * nv + nz)
    if minimize == "root": obj[2 * nv] = 1; obj[2 * nv + 1] = 1e3
    if minimize == "B0": obj[2 * nv + 1] = 1; obj[2 * nv] = 1e3
    sol = linprog(obj, A_ub=M, b_ub=b, bounds=(0, None), method="highs")
    return sol
assert tree_gap().status == 2                                 # infeasible as it stands
assert abs(tree_gap(minimize="root").x[14] - 1 / 8) < 1e-9
assert abs(tree_gap(minimize="B0").x[15] - 1 / 8) < 1e-9
assert F(7, 8) + 2 * F(5, 4) + F(5, 4) == F(37, 8)
assert 1 * max(F(1, 2), 2 * F(1)) + 2 * max(F(1, 2), 2 * F(1, 4)) + 3 * max(F(1, 2), F(1, 2)) == F(36, 8)
print("3. Appendix A: the renewed example is infeasible; minimum repair is 1/8 at the root and 1/8 at date 0 of B (direct LPs).")

# 4. Appendix B coupon example: c=1, m=6, q=3/4, gbar=6/5, e=4 gives [0,1] U [13/3,7].
cc, m, q, gbar, e = F(1), F(6), F(3, 4), F(6, 5), F(4)
def best_value(bal):
    if bal > cc + m: return None
    if bal <= cc: return bal
    return cc + q * min(gbar * (bal - cc), m)
ok = []
for i in range(0, 7001):
    bal = F(i, 1000)
    v = best_value(bal)
    ok.append(v is not None and v >= min(bal, e))
# brute force over x and g on a grid confirms the closed form at a few balances
for bal in [F(1, 2), F(2), F(4), F(13, 3), F(5), F(7)]:
    best = F(-1)
    for xi in range(0, 101):
        x = min(cc, bal) * F(xi, 100)
        for gi in range(0, 101):
            g = 1 + (gbar - 1) * F(gi, 100)
            for g2 in (g, (m / (bal - x)) if bal > x else g):
                if 1 <= g2 <= gbar and g2 * (bal - x) <= m:
                    best = max(best, x + q * g2 * (bal - x))
    assert best == best_value(bal), (bal, best, best_value(bal))
first_gap = next(i for i, v in enumerate(ok) if not v)
back = next(i for i in range(first_gap, 7001) if ok[i])
assert first_gap == 1001 and back == 4334 and all(ok[back:]) and all(ok[:first_gap])
assert best_value(F(13, 3)) == 4
print("4. Appendix B: feasible balances are [0,1] and [13/3,7] (grid of 0.001 and the exact endpoint 13/3).")

# 5. Figure 2 switch points and the reserve frontier end points.
U = {"coll": {F(6, 5): F(441, 50), F(4, 3): F(817, 90), F(3, 2): F(93, 10)},
     "ind": {F(6, 5): F(441, 50), F(4, 3): F(829, 90), F(3, 2): F(48, 5)}}
pi = {F(6, 5): F(0), F(4, 3): F(1, 2), F(3, 2): F(1)}
for reg, hi_mid, mid_safe in [("coll", F(4, 9), F(116, 225)), ("ind", F(7, 9), F(176, 225))]:
    u = U[reg]
    assert (u[F(3, 2)] - u[F(4, 3)]) / (pi[F(3, 2)] - pi[F(4, 3)]) == hi_mid
    assert (u[F(4, 3)] - u[F(6, 5)]) / pi[F(4, 3)] == mid_safe
    assert hi_mid < mid_safe      # so the middle issue is optimal on an interval
assert 4 * (3 + F(12)) / 5 == 12 and (12 + 16 * F(2)) / 11 == 4 == 4 * (3 + F(2)) / 5
print("5. Figure 2 switch points 4/9, 116/225 and 7/9, 176/225; reserve frontier joins at r = 2 and ends at r = 12.")

# 6. Trading paragraph: all-renewal ceiling min{3/2, 2(3+W)/5} by direct LP with a side payment.
def ceiling_with_W(cap, W):
    # variables: xP[3], xI[3], y, L ; maximize L
    M, b = [], []
    for t in range(3):
        row = np.zeros(8); row[t] = 1; row[3 + t] = 1; M.append(row); b.append(cap[t])
    row = np.zeros(8); row[0:3] = -1; row[6] = 1; row[7] = .5; M.append(row); b.append(0)           # P: value - y >= L/2
    row = np.zeros(8); row[3:6] = [-1, -.5, -.25]; row[6] = -1; row[7] = 1; M.append(row); b.append(0)  # I: value + y >= L
    row = np.zeros(8); row[6] = 1; M.append(row); b.append(W)
    row = np.zeros(8); row[7] = 1; M.append(row); b.append(1.5)                                    # issue domain
    obj = np.zeros(8); obj[7] = -1
    return -linprog(obj, A_ub=M, b_ub=b, bounds=(0, None), method="highs").fun
for W in [0, .1, .25, .5, .75, 1, 2]:
    lb = ceiling_with_W([0, 3, 0], W); la = ceiling_with_W([1, 0, 2], W)
    assert abs(min(la, lb) - min(1.5, 2 * (3 + W) / 5)) < 1e-9, (W, la, lb)
print("6. Trading example: the ceiling with liquidity W is min{3/2, 2(3+W)/5} (direct LPs, both profiles).")
print("All independent checks passed.")
