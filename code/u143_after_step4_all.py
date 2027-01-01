"""u143_after_step4_all.py -- every step-2 certification under an estimated weight, followed through step 4.

Protocol, written 2027-01-01 before the table was computed (post-review; Reviewer PVp6, W3c).
Question.  At a new place or time the weight is estimated from unlabeled deployment records, and a
certification at step 2 can be wrong.  The tree does not stop at step 2: it sends the choice to the
labeled spot-check.  What do the certified choices cost at the end of the tree?
Data.  Existing files only, no new fit and no new weight: the three studies with a new place or
time (census income, census commute, weather), each with its three estimated weights.
Choices.  Every (choice, weight) certified by the regret test at a 5 percent tolerance, under every
one of the three weights of each study, not only the weight that certifies most.  A certified choice
is costly when its realized regret exceeds 5 percent of benchmark risk.
Read-out, per study and pooled: certified choices, costly ones, and the mean realized regret
(percent of benchmark risk) if the benchmark winner is kept and at the end of the tree with 500 and
1,000 labeled records (existing end-to-end draws), for the costly ones, the others and all.
A choice certified under two weights counts once per weight.
"""
import pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parent.parent / 'results' / 'universal'
S = dict(income=('acs_problems_u78.csv', 'e2e_income.csv', ['state', 'year', 'seed']), commute=('commute_problems.csv', 'e2e_commute.csv', ['state', 'year', 'seed']), weather=('weather_problems.csv', 'e2e_weather.csv', ['cell', 'seed']))
import sys
if len(sys.argv) > 1: S['income'] = (sys.argv[1],) + S['income'][1:]
out = []; allrows = []
for name, (pf, ef, k) in S.items():
    p = pd.read_csv(R / pf); e = pd.read_csv(R / ef); e = e[e.n.isin([500, 1000])]
    a = p[p['cert_j_0.05'] == 1][k + ['weight', 'rr_true']].copy(); a['costly'] = a.rr_true > 0.05; a['study'] = name
    m = e.merge(a, on=k); allrows.append(m[['study', 'n', 'costly', 'rr_keep', 'rr_tree']])
    for n in (500, 1000):
        for lab, g in (('costly', m[(m.n == n) & m.costly]), ('others', m[(m.n == n) & ~m.costly]), ('all', m[m.n == n])):
            out.append(dict(study=name, labels=n, group=lab, choices=int({'costly': a.costly.sum(), 'others': (~a.costly).sum(), 'all': len(a)}[lab]), keep=round(100 * g.rr_keep.mean(), 1) if len(g) else None, tree=round(100 * g.rr_tree.mean(), 1) if len(g) else None))
M = pd.concat(allrows); A = pd.concat([pd.read_csv(R / S[s][0]).assign(study=s) for s in S]); A = A[A['cert_j_0.05'] == 1]
for n in (500, 1000):
    for lab, g, c in (('costly', M[(M.n == n) & M.costly], int((A.rr_true > 0.05).sum())), ('others', M[(M.n == n) & ~M.costly], int((A.rr_true <= 0.05).sum())), ('all', M[M.n == n], len(A))):
        out.append(dict(study='pooled', labels=n, group=lab, choices=c, keep=round(100 * g.rr_keep.mean(), 1), tree=round(100 * g.rr_tree.mean(), 1)))
t = pd.DataFrame(out); t.to_csv(R / 'after_step4_all.csv', index=False); print(t.to_string(index=False))

# Second read-out, added 2027-01-01 after the first: per costly choice (one per choice and weight),
# the mean over draws of the regret at the end of the tree with 1,000 labels; the number at or below
# the tolerance and the median; and the mean regret on the draws that step 4 flags.
C = []
for name, (pf, ef, k) in S.items():
    p = pd.read_csv(R / pf); e = pd.read_csv(R / ef); e = e[e.n == 1000]
    a = p[(p['cert_j_0.05'] == 1) & (p.rr_true > 0.05)][k + ['weight']]; m = e.merge(a, on=k); m['id'] = name + '|' + m[k].astype(str).agg('|'.join, axis=1) + '|' + m.weight; C.append(m[['id', 'flag', 'rr_tree']])
C = pd.concat(C); c = C.groupby('id').rr_tree.mean()
o = dict(costly=len(c), below=int((c <= 0.05).sum()), median=round(100 * float(c.median()), 1), flagged_share=round(100 * float(C.flag.mean())), flagged_cost=round(100 * float(C[C.flag == 1].rr_tree.mean()), 1))
import json; json.dump(o, open(R / 'after_step4_all_choices.json', 'w')); print(o)

# Third read-out, added 2027-01-01: medians over choices (one per choice and weight; each choice's
# value is its mean over the 20 draws), if the winner is kept and at the end of the tree.
Q = []
for name, (pf, ef, k) in S.items():
    p = pd.read_csv(R / pf); e = pd.read_csv(R / ef); e = e[e.n.isin([500, 1000])]
    a = p[p['cert_j_0.05'] == 1][k + ['weight', 'rr_true']].copy(); a['costly'] = a.rr_true > 0.05; m = e.merge(a, on=k); m['id'] = name + '|' + m[k].astype(str).agg('|'.join, axis=1) + '|' + m.weight
    Q.append(m.groupby(['id', 'n', 'costly'])[['rr_keep', 'rr_tree']].mean().reset_index())
Q = pd.concat(Q); md = {}
for n in (500, 1000):
    for lab, g in (('costly', Q[(Q.n == n) & Q.costly]), ('others', Q[(Q.n == n) & ~Q.costly]), ('all', Q[Q.n == n])):
        md[f'{lab}_{n}'] = dict(choices=len(g), keep=round(100 * float(g.rr_keep.median()), 1), tree=round(100 * float(g.rr_tree.median()), 1), below=int((g.rr_tree <= 0.05).sum()), keep_below=int((g.rr_keep <= 0.05).sum()))
json.dump(md, open(R / 'after_step4_all_medians.json', 'w'), indent=1); print(md)
