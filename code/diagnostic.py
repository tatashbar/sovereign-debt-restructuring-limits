#!/usr/bin/env python3
"""Standalone local joint-feasibility diagnostic for the final theoretical paper.

Usage: python diagnostic.py example_input.json
Inputs: capacities c, creditor discount factors q, reservation values d,
        optional positive claim-per-unit-issue coefficients a.
All cash and immediate transfers are in a common unit at date zero.
This program does not estimate creditor outside options or apply legal CoT rules.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

TOL = 1e-8


def normalized_support(c, q, d, trade=False):
    """Maximize lambda*d-h(c,lambda) with max lambda <= 1 (fiscal repair)
    or max(0, lambda_i-lambda_P) <= 1 (intercreditor liquidity repair).
    For trade, creditor 0 must have the largest discount factor.
    """
    n, T = len(q), len(c)
    rows, rhs = [], []
    for i in range(n):
        for t in range(T):
            row = np.zeros(n+T)
            row[i], row[n+t] = q[i]**t, -1
            rows.append(row)
            rhs.append(0.)
    if trade:
        for i in range(1, n):
            row = np.zeros(n+T)
            row[i], row[0] = 1, -1
            rows.append(row)
            rhs.append(1.)
    bounds = [(0, None)]*(n+T) if trade else [(0, 1)]*n+[(0, None)]*T
    sol = linprog(np.r_[-d, c], A_ub=rows, b_ub=rhs, bounds=bounds, method='highs')
    if not sol.success:
        raise RuntimeError(sol.message)
    return max(0., -float(sol.fun)), sol.x[:n]


def local_ceiling(c, q, a):
    """Direct primal LP for max L with reservation vector a*L."""
    n, T = len(q), len(c)
    rows, rhs = [], []
    for t in range(T):
        row = np.zeros(n*T+1)
        row[t:n*T:T] = 1
        rows.append(row)
        rhs.append(c[t])
    for i in range(n):
        row = np.zeros(n*T+1)
        row[i*T:(i+1)*T] = -q[i]**np.arange(T)
        row[-1] = a[i]
        rows.append(row)
        rhs.append(0.)
    sol = linprog(np.r_[np.zeros(n*T), -1.], A_ub=rows, b_ub=rhs,
                  bounds=(0, None), method='highs')
    if not sol.success:
        raise RuntimeError(sol.message)
    return float(-sol.fun)


def diagnose(capacities, discount_factors, reservations, claim_coefficients=None):
    c, q, d = (np.asarray(v, dtype=float) for v in
               (capacities, discount_factors, reservations))
    if any(v.ndim != 1 or not len(v) or not np.isfinite(v).all() for v in (c,q,d)):
        raise ValueError('c, q and d must be nonempty finite vectors')
    if len(q) != len(d) or (c < 0).any() or (d < 0).any() or (q <= 0).any() or (q > 1).any():
        raise ValueError('Require nonnegative c and d; 0 < q <= 1; len(q) == len(d)')
    z = (q[:, None]**np.arange(len(c))) @ c
    repair, weights = normalized_support(c,q,d)
    result = {
        'separate_pv': z.tolist(),
        'all_separate_tests_pass': bool(np.all(d <= z+TOL)),
        'jointly_feasible': bool(repair <= TOL),
        'minimum_extra_date_zero_fiscal_cash': repair,
        'fiscal_repair_certificate_weights': weights.tolist(),
    }
    patient = int(np.argmax(q))
    order = [patient]+[j for j in range(len(q)) if j != patient]
    if float(d.sum()) > z[patient]+TOL:
        result['intercreditor_transfer'] = {'possible_even_with_unlimited_liquidity': False, 'minimum_liquidity': None}
    elif len(q)==1:
        result['intercreditor_transfer'] = {'possible_even_with_unlimited_liquidity': True, 'minimum_liquidity': 0.0}
    else:
        cash, _ = normalized_support(c, q[order], d[order], trade=True)
        result['intercreditor_transfer'] = {'possible_even_with_unlimited_liquidity': True, 'patient_creditor_index': patient, 'minimum_liquidity': cash}
    if len(q)==2 and q[order[0]] > q[order[1]]:
        i,j=order
        u=(q[j]/q[i])**np.arange(len(c))
        mu=c*q[i]**np.arange(len(c))
        knots=sorted(set([0.,1.]+u.tolist()))
        rows=[]
        for k in knots:
            K=float(np.dot(mu,np.maximum(u-k,0)))
            demand=float(k*d[i]+d[j]); cap=float(k*z[i]+K)
            rows.append({'k': k, 'K': K, 'weighted_demand': demand,
                         'weighted_capacity': cap, 'violation': max(0.,demand-cap)})
        result['two_class_knots'] = rows
    if claim_coefficients is not None:
        a=np.asarray(claim_coefficients,dtype=float)
        if a.shape != q.shape or not np.isfinite(a).all() or (a<=0).any():
            raise ValueError('a must match q and contain strictly positive finite coefficients')
        result['maximum_local_no_enforcement_issue']=local_ceiling(c,q,a)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path)
    args=parser.parse_args()
    x=json.loads(args.input.read_text())
    print(json.dumps(diagnose(x['c'],x['q'],x['d'],x.get('a')),indent=2,allow_nan=False))


if __name__=='__main__':
    main()
