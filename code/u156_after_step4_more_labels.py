"""u156_after_step4_more_labels.py -- the costly step-2 certifications of u143, followed to the end of the tree with more labels.

Protocol, written 2027-01-01 before the runs (post-review; Reviewer PVp6, W3c).  u143 follows every
step-2 certification under an estimated weight to the end of the tree with 500 and 1,000 labeled
records; 70 certifications are costly and 46 of them end below the tolerance with 1,000.  Here the
three end-to-end scripts are rerun unchanged except for the number of labeled records, 2,000 and
5,000 (u106/u107/u108 *_more.py; a deployment with a smaller labeled pool is skipped at that size).
Read-out, as in u143's second and third: per costly certification (one per choice and weight; its
value is the mean over the 20 draws), the number with a result at that size, the number at or below
the 5 percent tolerance and the median, per study and pooled; the same at 1,000 on the
certifications that have a result at the larger size.
"""
import json, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parent.parent / 'results' / 'universal'
S = dict(income=('acs_problems_u78.csv', 'e2e_income', ['state', 'year', 'seed']), commute=('commute_problems.csv', 'e2e_commute', ['state', 'year', 'seed']), weather=('weather_problems.csv', 'e2e_weather', ['cell', 'seed']))
Q = []
for name, (pf, ef, k) in S.items():
    if not (R / f'{ef}_more.csv').exists(): print('missing', ef + '_more.csv'); continue
    p = pd.read_csv(R / pf); e = pd.concat([pd.read_csv(R / f'{ef}.csv'), pd.read_csv(R / f'{ef}_more.csv')])
    a = p[(p['cert_j_0.05'] == 1) & (p.rr_true > 0.05)][k + ['weight']]; m = e.merge(a, on=k); m['id'] = name + '|' + m[k].astype(str).agg('|'.join, axis=1) + '|' + m.weight; m['study'] = name
    Q.append(m.groupby(['study', 'id', 'n'])[['rr_keep', 'rr_tree', 'flag']].mean().reset_index())
Q = pd.concat(Q); out = {}
for st in list(Q.study.unique()) + ['pooled']:
    g0 = Q if st == 'pooled' else Q[Q.study == st]
    for n in (2000, 5000):
        ids = set(g0[g0.n == n].id); row = dict(costly=g0.id.nunique(), with_result=len(ids))
        for m_ in (1000, n):
            g = g0[(g0.n == m_) & g0.id.isin(ids)]; row[f'below_{m_}'] = int((g.rr_tree <= 0.05).sum()); row[f'median_{m_}'] = round(100 * float(g.rr_tree.median()), 1)
        row['median_keep'] = round(100 * float(g0[(g0.n == 1000) & g0.id.isin(ids)].rr_keep.median()), 1); out[f'{st}_{n}'] = row
json.dump(out, open(R / 'after_step4_more_labels.json', 'w'), indent=1)
for k_, v in out.items(): print(k_, v)
