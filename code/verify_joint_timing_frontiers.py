"""Verification of exact examples and LP certificates for the theoretical paper.
All constructed inputs are mathematical examples, not observations.
"""
from fractions import Fraction as F
from itertools import combinations
import numpy as np
from scipy.optimize import linprog


def call(c, qi, qj, k):
    return sum(qi**t * ct * max(F(0), (qj/qi)**t-k) for t, ct in enumerate(c))


def poly_roots(roots):
    coeff = [F(1)]
    for root in roots:
        nxt = [F(0)]*(len(coeff)+1)
        for t, v in enumerate(coeff):
            nxt[t] -= root*v
            nxt[t+1] += v
        coeff = nxt
    return coeff


def pv(c, q):
    return sum(x*q**t for t,x in enumerate(c))


def fA(z):
    return z if z <= 1 else 4*z-3


def fB(z):
    return 2*z

A = [F(1),F(0),F(2)]
B = [F(0),F(3),F(0)]
q=F(1,2)
assert [pv(A,x) for x in [F(1),q]] == [pv(B,x) for x in [F(1),q]] == [F(3),F(3,2)]
assert F(3,4)+fA(F(5,4)) == F(11,4)
assert F(3,4)+fB(F(5,4)) == F(13,4)
assert (6-fA(F(5,4))-fB(F(5,4)))/2 == F(3,4)
assert (6-fA(F(1))-fB(F(3,2)))/2 == 1
assert F(7,8)+3*F(5,4) == F(37,8)
assert F(2)+2*F(1,2)+3*F(1,2) == F(36,8)
assert F(7,8)-F(3,4)==F(1,8)
assert F(1,8)*2*F(1,2)==F(1,8)
C=[F(0),F(7),F(0),F(8)]; Ct=[F(1),F(0),F(14),F(0)]
assert [pv(C,x) for x in [F(1),q,F(1,4)]] == [pv(Ct,x) for x in [F(1),q,F(1,4)]] == [F(15),F(9,2),F(15,8)]
assert call(C,1,q,F(3,4)) == 0 and call(Ct,1,q,F(3,4)) == F(1,4)
assert call(C,1,q,F(3,8)) == F(7,8) and call(Ct,1,q,F(3,8)) == F(5,8)
assert [x-y for x,y in zip(C,Ct)] == [8*x for x in poly_roots([F(1),q,F(1,4)])]


def pooling_cost(l):
    return l if l<=F(1,2) else 2*l-F(1,2) if l<=F(5,4) else 4*l-3

lall,lone,lroot=F(6,5),F(9,7),F(4,3)
assert lall/2+fB(lall)==3
assert lroot/2+fA(lroot)==3
assert lone/2+(fA(lone)+fB(lone))/2==3
assert lroot/2+pooling_cost(lroot)==3


r=F(1,4)
assert F(11,4)*F(12,11)==3
assert F(11,4)*F(16,11)-4*r==3
assert F(16,11)/2>=r
assert F(16,11)-r==F(53,44)>F(12,11)
assert 1+F(3,4)*F(6,5)*(F(13,3)-1)==4
print('Exact arithmetic: all displayed timing, pooling, financing, reserve and coupon examples passed.')

# Direct primal versus a separate dual program.  Normalize lambda dot a = 1.
def ceiling_primal(c, qs, a):
    c=np.array(c,float); qs=np.array(qs,float); a=np.array(a,float)
    n,T=len(qs),len(c); nvars=n*T+1
    M=[]; b=[]
    for t in range(T):
        row=np.zeros(nvars); row[t:n*T:T]=1; M.append(row); b.append(c[t])
    for i in range(n):
        row=np.zeros(nvars); row[i*T:(i+1)*T]=-qs[i]**np.arange(T); row[-1]=a[i]; M.append(row); b.append(0)
    obj=np.zeros(nvars); obj[-1]=-1
    sol=linprog(obj,A_ub=M,b_ub=b,bounds=(0,None),method='highs')
    assert sol.success,sol.message
    return -sol.fun


def ceiling_dual(c, qs, a):
    c=np.array(c,float); qs=np.array(qs,float); a=np.array(a,float)
    n,T=len(qs),len(c); M=[]
    for i in range(n):
        for t in range(T):
            row=np.zeros(n+T); row[i]=qs[i]**t; row[n+t]=-1; M.append(row)
    obj=np.r_[np.zeros(n),c]
    sol=linprog(obj,A_ub=M,b_ub=np.zeros(n*T),A_eq=[np.r_[a,np.zeros(T)]],b_eq=[1],bounds=(0,None),method='highs')
    assert sol.success,sol.message
    return sol.fun

rng=np.random.default_rng(20261205)
err=0
for _ in range(200):
    n=int(rng.integers(2,7)); T=int(rng.integers(2,9)); qs=rng.uniform(.35,1,n); c=rng.uniform(.0,8,T); c[rng.random(T)<.25]=0
    alpha=rng.dirichlet(np.ones(n)); a=alpha/qs
    p=ceiling_primal(c,qs,a); d=ceiling_dual(c,qs,a); err=max(err,abs(p-d))
    assert abs(p-d)<1e-7
print(f'200 direct primal versus normalized support-dual issuance ceilings: passed; maximum discrepancy {err:.3e}.')

# Direct LP for all-renewal, one-renewal, and root-only constraints.
def two_state_ceiling(regime):
    # variables indexed by state, creditor, date, then L; both states equally likely
    nvars=13; rows=[]; rhs=[]; cs=[A,B]
    for s in range(2):
        for t in range(3):
            row=np.zeros(nvars); row[s*6+t]=row[s*6+3+t]=1; rows.append(row); rhs.append(float(cs[s][t]))
    for i,qi,ai in [(0,1.,.5),(1,.5,1.)]:
        groups=[[0],[1]] if regime=='all' or (regime=='one' and i==1) else [[0,1]]
        for group in groups:
            row=np.zeros(nvars)
            for s in group: row[s*6+i*3:s*6+i*3+3]=-(qi**np.arange(3))/len(group)
            row[-1]=ai; rows.append(row); rhs.append(0)
    obj=np.zeros(nvars); obj[-1]=-1
    sol=linprog(obj,A_ub=rows,b_ub=rhs,bounds=(0,None),method='highs')
    assert sol.success
    return -sol.fun
for regime,l in [('all',lall),('one',lone),('root',lroot)]:
    assert abs(two_state_ceiling(regime)-float(l))<1e-9
assert abs(ceiling_primal([0,0,3],[1,.5],[.75,.5])-float(F(12,11)))<1e-9
assert abs(ceiling_primal([.25,0,3],[1,.5],[.75,.5])-float(F(16,11)))<1e-9
print('All three commitment-regime ceilings and both reserve ceilings match direct LPs.')

# Exact rational polynomial perturbations. At distinct pair knots the piecewise-linear
# positive-part difference has opposite signs for every pair once >=3 rates are matched.
count=0
for _ in range(150):
    m=int(rng.integers(3,7))
    qs=sorted([F(int(j),20) for j in rng.choice(np.arange(3,21),m,replace=False)],reverse=True)
    coeff=poly_roots(qs)
    base=[F(2)+abs(v) for v in coeff]
    alt=[x+v for x,v in zip(base,coeff)]
    assert min(alt)>0 and alt!=base
    assert all(pv(base,z)==pv(alt,z) for z in qs)
    for qi,qj in combinations(qs,2):
        knots=[(qj/qi)**t for t in range(len(base))]
        ds=[call(base,qi,qj,k)-call(alt,qi,qj,k) for k in knots]
        assert min(ds)<0<max(ds)
        count+=1
print(f'150 exact PV-matched polynomial perturbations; all {count} distinct-rate pairs exhibit both signs at the support knots.')
print('All checks passed.')
