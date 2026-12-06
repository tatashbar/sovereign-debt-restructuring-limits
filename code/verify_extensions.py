"""Verification of trading, independent enforcement, repeated shocks and diagnostics.
All inputs are synthetic mathematical constructions. No empirical data or network access.
"""
from fractions import Fraction as F
from itertools import combinations
from math import inf
import numpy as np
from scipy.optimize import linprog

SEED = 420262605
rng = np.random.default_rng(SEED)
A = [F(1), F(0), F(2)]
B = [F(0), F(3), F(0)]
qs = [1., .5]
Lsafe, Lmid, Lcap = F(6,5), F(4,3), F(3,2)


def solve(*args, **kwargs):
    sol = linprog(*args, method='highs', **kwargs)
    assert sol.success, sol.message
    return sol


def pv(c, q):
    return sum(ct*q**t for t, ct in enumerate(c))


def full_cost(s, L):
    if L > (Lmid if s == 'A' else Lsafe):
        return inf
    return L/2 + i_cost(s, L)


def i_cost(s, L):
    return L if s == 'A' and L <= 1 else 4*L-3 if s == 'A' else 2*L


def benefit(L):
    return 12*L-2*L*L


def state_cost(s, L, chi, independent):
    if L == 0:
        return F(0)
    dp, di = F(3,5)*L, F(11,5)*L
    # Subset enumeration, rather than the analytical winning-subset formula.
    costs = [full_cost(s,L), dp+di+chi]
    if independent:
        costs += [L/2+di+chi, i_cost(s,L)+dp+chi]
    return min(costs)


def welfare(L, chi, independent, p=F(1,2)):
    return benefit(L)-(1-p)*state_cost('A',L,chi,independent)-p*state_cost('B',L,chi,independent)


# Exact robust preferences and candidate values.
assert welfare(Lsafe,0,False)==welfare(Lsafe,0,True)==F(441,50)
assert welfare(Lmid,0,False)==F(817,90)
assert welfare(Lmid,0,True)==F(829,90)
assert welfare(Lcap,0,False)==F(93,10)
assert welfare(Lcap,0,True)==F(48,5)

def threshold(p, independent):
    safe=welfare(Lsafe,0,independent,p)
    return max((welfare(Lmid,0,independent,p)-safe)/p,
               welfare(Lcap,0,independent,p)-safe)

assert threshold(F(1,2),False)==F(116,225)
assert threshold(F(1,2),True)==F(176,225)
assert threshold(F(3,4),False)==F(63,100)
assert threshold(F(3,4),True)==F(93,100)
assert welfare(Lcap,F(3,5),True)==9
assert welfare(Lmid,F(3,5),True)==F(401,45)
assert welfare(Lsafe,F(9,10),True,F(3,4))==F(867,100)
assert welfare(Lcap,F(9,10),True,F(3,4))==F(87,10)
# Also independently compare against a dense rational grid, including all breakpoints.
checks=0
candidates=[Lsafe,Lmid,Lcap]
grid=sorted(set([F(i,600) for i in range(901)]+candidates))
for p in [F(1,10),F(1,2),F(3,4),F(9,10)]:
    for ind in [False,True]:
        for chi in [F(0),F(1,5),F(3,5),F(9,10),F(1),threshold(p,ind)]:
            exact=max(welfare(l,chi,ind,p) for l in candidates)
            brute=max(welfare(l,chi,ind,p) for l in grid)
            assert exact==brute
            checks+=1
for chi, ind, p, expected in [(F(3,5),False,F(1,2),Lsafe),(F(3,5),True,F(1,2),Lcap),
                              (F(1),False,F(1,2),Lsafe),(F(1),True,F(1,2),Lsafe),
                              (F(1,5),False,F(1,2),Lcap),(F(1,5),True,F(1,2),Lcap),
                              (F(9,10),True,F(1,2),Lsafe),(F(9,10),True,F(3,4),Lcap)]:
    vals={l:welfare(l,chi,ind,p) for l in candidates}
    assert [l for l in candidates if vals[l]==max(vals.values())]==[expected]
print(f'Exact strict welfare values, both protocol thresholds, repeated-shock thresholds and {checks} rational-grid comparisons passed.')


def fiscal_lp(c,q,d,objective=None):
    """Minimum domestic fiscal cost of meeting a specified subset's reservations."""
    c=np.asarray(c,float); q=np.asarray(q,float); d=np.asarray(d,float)
    n,T=len(q),len(c); M=[]; b=[]
    for t in range(T):
        row=np.zeros(n*T); row[t:n*T:T]=1; M.append(row); b.append(c[t])
    for i in range(n):
        row=np.zeros(n*T); row[i*T:(i+1)*T]=-q[i]**np.arange(T); M.append(row); b.append(-d[i])
    sol=linprog(np.ones(n*T) if objective is None else objective,A_ub=M,b_ub=b,bounds=(0,None),method='highs')
    if sol.status==2: return inf
    assert sol.success,sol.message
    return sol.fun


# Independently solve the settlement subsets and compare to the formula at 121 issue levels.
subset_checks=0
for L in sorted(set([F(i,80) for i in range(121)]+candidates)):
    for s,c in [('A',A),('B',B)]:
        dp,di=float(F(3,5)*L),float(F(11,5)*L)
        demands=[float(L/2),float(L)]
        full=fiscal_lp(c,qs,demands)
        p_cost=fiscal_lp(c,qs,[demands[0],0])
        i_only=fiscal_lp(c,qs,[0,demands[1]])
        if full==inf: assert full_cost(s,L)==inf
        else: assert abs(full-float(full_cost(s,L)))<1e-8
        for chi in [0,.6,1]:
            ind=min(full, p_cost+di+chi, i_only+dp+chi, dp+di+chi) if L>0 else 0
            coll=min(full, dp+di+chi) if L>0 else 0
            assert abs(ind-float(state_cost(s,L,F(str(chi)),True)))<1e-8
            assert abs(coll-float(state_cost(s,L,F(str(chi)),False)))<1e-8
            subset_checks+=1
print(f'{subset_checks} independent LP-based settlement comparisons passed (both protocols at each input).')


def trade_primal(c,q,d):
    """Patient creditor index 0. Minimize its total contemporaneous transfers."""
    c=np.asarray(c,float);q=np.asarray(q,float);d=np.asarray(d,float)
    n,T=len(q),len(c);v=n*T+n-1; M=[];b=[]
    for t in range(T):
        row=np.zeros(v);row[t:n*T:T]=1;M.append(row);b.append(c[t])
    for i in range(n):
        row=np.zeros(v);row[i*T:(i+1)*T]=-q[i]**np.arange(T)
        if i==0: row[n*T:]=1
        else: row[n*T+i-1]=-1
        M.append(row);b.append(-d[i])
    obj=np.r_[np.zeros(n*T),np.ones(n-1)]
    sol=linprog(obj,A_ub=M,b_ub=b,bounds=(0,None),method='highs')
    if sol.status==2:return inf
    assert sol.success,sol.message
    return sol.fun


def support_dual(c,q,d,repair):
    """Maximize lambda*d-h_c; normalize max(lambda)<=1 or tau(lambda)<=1."""
    c=np.asarray(c,float);q=np.asarray(q,float);d=np.asarray(d,float)
    n,T=len(q),len(c); M=[]; b=[]
    for i in range(n):
        for t in range(T):
            row=np.zeros(n+T);row[i]=q[i]**t;row[n+t]=-1;M.append(row);b.append(0)
    if repair=='trade':
        for i in range(1,n):
            row=np.zeros(n+T);row[i]=1;row[0]=-1;M.append(row);b.append(1)
        bounds=(0,None)
    else:
        bounds=[(0,1)]*n+[(0,None)]*T
    sol=solve(np.r_[-d,c],A_ub=M,b_ub=b,bounds=bounds)
    return max(0,-sol.fun)

# Liquidity needed to buy out part of the impatient creditor's reservation.
for L in [F(i,40) for i in range(61)]:
    d=[L/2,L];pred=max(F(0),F(5,2)*L-3)
    assert abs(trade_primal(B,qs,d)-float(pred))<1e-9
    assert trade_primal(A,qs,d)<=float(pred)+1e-9
assert trade_primal(B,qs,[1.,2.1])==inf
trade_err=0;positive=0
for _ in range(200):
    n=int(rng.integers(2,7));T=int(rng.integers(2,9))
    q=np.sort(rng.uniform(.35,1,n))[::-1];c=rng.uniform(0,8,T);c[rng.random(T)<.3]=0
    if not c.any():c[-1]=1
    zp=float(pv(c,q[0]));d=rng.dirichlet(np.ones(n))*zp*rng.uniform(.35,1)
    p=trade_primal(c,q,d);dual=support_dual(c,q,d,'trade')
    trade_err=max(trade_err,abs(p-dual));positive+=p>1e-8
    assert abs(p-dual)<1e-7
    assert p<=sum(d[1:])+1e-8
print(f'200 direct LP versus transfer-support liquidity comparisons passed ({positive} require positive liquidity); max error {trade_err:.3e}.')


def date0_repair(c,q,d):
    c=np.asarray(c,float);q=np.asarray(q,float);d=np.asarray(d,float)
    n,T=len(q),len(c); M=[]; b=[]
    for t in range(T):
        row=np.zeros(n*T+1);row[t:n*T:T]=1;row[-1]=-float(t==0);M.append(row);b.append(c[t])
    for i in range(n):
        row=np.zeros(n*T+1);row[i*T:(i+1)*T]=-q[i]**np.arange(T);M.append(row);b.append(-d[i])
    obj=np.r_[np.zeros(n*T),1.]
    return solve(obj,A_ub=M,b_ub=b,bounds=(0,None)).fun


def knot_repair(c,q,d):
    c=np.asarray(c,float);q=np.asarray(q,float);d=np.asarray(d,float)
    u=(q[1]/q[0])**np.arange(len(c));mu=c*q[0]**np.arange(len(c));z=mu.sum()
    return max(0.,d[0]-z,max(k*d[0]+d[1]-k*z-np.dot(mu,np.maximum(u-k,0)) for k in np.r_[0.,1.,u]))
assert abs(date0_repair(B,qs,[.75,1.25])-.125)<1e-9
assert date0_repair(A,qs,[.75,1.25])<1e-9
kerr=0
for _ in range(200):
    T=int(rng.integers(2,10));q=np.sort(rng.uniform(.25,1,2))[::-1];c=rng.uniform(0,8,T);d=rng.uniform(0,18,2)
    p=date0_repair(c,q,d);k=knot_repair(c,q,d);dual=support_dual(c,q,d,'fiscal')
    kerr=max(kerr,abs(p-k),abs(p-dual));assert abs(p-k)<1e-7 and abs(p-dual)<1e-7
for _ in range(100):
    n=int(rng.integers(3,8));T=int(rng.integers(2,9));q=rng.uniform(.25,1,n);c=rng.uniform(0,8,T);d=rng.uniform(0,18,n)
    p=date0_repair(c,q,d);dual=support_dual(c,q,d,'fiscal')
    kerr=max(kerr,abs(p-dual));assert abs(p-dual)<1e-7
print(f'200 two-class finite-knot diagnostics and 100 multilateral fiscal repair primal-dual comparisons passed; max error {kerr:.3e}.')


def ceiling_lp(c,q,a):
    c=np.asarray(c,float);q=np.asarray(q,float);a=np.asarray(a,float)
    n,T=len(q),len(c); M=[]; b=[]
    for t in range(T):
        row=np.zeros(n*T+1);row[t:n*T:T]=1;M.append(row);b.append(c[t])
    for i in range(n):
        row=np.zeros(n*T+1);row[i*T:(i+1)*T]=-q[i]**np.arange(T);row[-1]=a[i];M.append(row);b.append(0)
    return -solve(np.r_[np.zeros(n*T),-1.],A_ub=M,b_ub=b,bounds=(0,None)).fun

# Full reserve curve, including the turning point and issue-financed boundary.
for r in [F(i,20) for i in range(241)]:
    pred=(12+16*r)/11 if r<=2 else 4*(3+r)/5
    assert abs(ceiling_lp([r,0,3],qs,[.75,.5])-float(pred))<1e-8
assert F(12+16*2,11)-2==2
print('241 LP checks of the full reserve frontier passed; exact net maximum 2 at reserve 2.')


def tree_ceiling_primal(c,rows,n,beta):
    c=np.asarray(c,float);beta=np.asarray(beta,float);v=len(c)
    M=[]; b=[]
    for j in range(v):
        line=np.zeros(n*v+1);line[j:n*v:v]=1;M.append(line);b.append(c[j])
    for k,(i,a) in enumerate(rows):
        line=np.zeros(n*v+1);line[i*v:(i+1)*v]=-a;line[-1]=beta[k];M.append(line);b.append(0)
    return -solve(np.r_[np.zeros(n*v),-1.],A_ub=M,b_ub=b,bounds=(0,None)).fun


def tree_ceiling_dual(c,rows,n,beta):
    c=np.asarray(c,float);beta=np.asarray(beta,float);v=len(c);m=len(rows)
    M=[]
    for i in range(n):
        for j in range(v):
            line=np.zeros(m+v)
            for r,(owner,a) in enumerate(rows):
                if owner==i:line[r]=a[j]
            line[m+j]=-1;M.append(line)
    return solve(np.r_[np.zeros(m),c],A_ub=M,b_ub=np.zeros(n*v),A_eq=[np.r_[beta,np.zeros(v)]],b_eq=[1],bounds=(0,None)).fun

# All nodes in full binary trees are observed histories, each has one common cash decision.
# Participation rows use conditional discounted probabilities of descendants.
tree_err=0
for _ in range(120):
    depth=int(rng.integers(2,4));v=2**(depth+1)-1;n=int(rng.integers(2,4));c=rng.uniform(.1,4,v);q=rng.uniform(.4,1,n)
    # binary heap nodes: parent (j-1)//2; depth floor(log2(j+1))
    depths=[(j+1).bit_length()-1 for j in range(v)]
    rows=[];beta=[]
    for root in range(v):
        for i in range(n):
            a=np.zeros(v)
            for j in range(v):
                ancestor=j
                while depths[ancestor]>depths[root]:ancestor=(ancestor-1)//2
                if ancestor==root:a[j]=(q[i]/2)**(depths[j]-depths[root])
            rows.append((i,a));beta.append(rng.uniform(.2,1.5))
    primal=tree_ceiling_primal(c,rows,n,beta);dual=tree_ceiling_dual(c,rows,n,beta)
    tree_err=max(tree_err,abs(primal-dual));assert abs(primal-dual)<1e-7
    # Removing later renewal rights cannot shrink the safe ceiling.
    root_only=tree_ceiling_primal(c,rows[:n],n,beta[:n])
    assert root_only+1e-8>=primal
print(f'120 multistage binary-tree primal-dual ceiling comparisons and root-only relaxation checks passed; max error {tree_err:.3e}.')
print('All extension checks passed.')
