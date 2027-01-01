"""u132_weather_after_step4.py -- the choices PVp6-W3b names, followed through step 4.

Protocol, written 2026-12-31 before the table was computed (post-review).  The reviewer cites the
weather study: under the raked (marginals) weight at a 5 percent tolerance, step 2 certified 57
choices and 25 of them cost more than the tolerance.  The tree does not stop there: a new time is
sent to the labeled spot-check.  This script takes exactly those 57 choices and reads, from the
existing spot-check draws (weather_spot.csv, 20 draws per choice at 500 and 1,000 labels), how many
of the 25 costly ones step 4 flags and how many of the 32 others it flags.  No new fit, no new
weight; existing files only.  A choice counts as flagged when more than half of its draws flag it.
Read-out: at 500 and 1,000 labels, costly choices flagged out of 25, other choices flagged out of
32, and the mean share of draws that flag, for each group.  Reported whatever the outcome.
"""
import pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parent.parent / 'results' / 'universal'
w = pd.read_csv(R / 'weather_problems.csv'); s = pd.read_csv(R / 'weather_spot.csv')
a = w[(w.weight == 'marginals') & (w['cert_j_0.05'] == 1)][['cell', 'seed', 'rr_true']]; a['costly'] = a.rr_true > 0.05
print('certified', len(a), 'costly', int(a.costly.sum()))
fl = s.groupby(['cell', 'seed', 'n']).reject.mean().reset_index().merge(a, on=['cell', 'seed'])
out = []
for n, g in fl.groupby('n'):
    for c, h in g.groupby('costly'):
        out.append(dict(labels=n, group='costly' if c else 'within tolerance', choices=len(h), flagged=int((h.reject > 0.5).sum()), mean_share_of_draws=round(float(h.reject.mean()), 3), median_regret=round(float(h.rr_true.median()), 3)))
t = pd.DataFrame(out); t.to_csv(R / 'weather_after_step4.csv', index=False); print(t.to_string(index=False))
c = fl[(fl.n == 1000) & fl.costly]; print('costly not flagged at 1000:', c[c.reject <= 0.5][['cell', 'seed', 'rr_true', 'reject']].round(3).to_string(index=False))

# Second read-out, added 2026-12-31 before it was computed: on the same 57 choices, the realized
# regret (percent of benchmark risk) if the winner is kept and at the end of the tree, from the
# existing end-to-end draws (e2e_weather.csv), mean over choices and draws, at 500 and 1,000 labels.
e = pd.read_csv(R / 'e2e_weather.csv').merge(a, on=['cell', 'seed'])
o2 = e[e.n.isin([500, 1000])].groupby(['n', 'costly']).agg(choices=('cell', lambda x: len(set(zip(x, e.loc[x.index, 'seed'])))), keep=('rr_keep', 'mean'), tree=('rr_tree', 'mean')).reset_index()
o2['keep'] = (100 * o2.keep).round(1); o2['tree'] = (100 * o2.tree).round(1); o2.to_csv(R / 'weather_after_step4_regret.csv', index=False); print(o2.to_string(index=False))
al = e[e.n.isin([500, 1000])].groupby('n').agg(keep=('rr_keep', 'mean'), tree=('rr_tree', 'mean')); print((100 * al).round(1).to_string())

# Third read-out, added 2027-01-01: medians over the same choices (each choice's value is its mean
# over the 20 draws), if the winner is kept and at the end of the tree.
import json
q = e[e.n.isin([500, 1000])].groupby(['cell', 'seed', 'n', 'costly'])[['rr_keep', 'rr_tree']].mean().reset_index(); md = {}
for n in (500, 1000):
    for lab, g in (('costly', q[(q.n == n) & q.costly]), ('others', q[(q.n == n) & ~q.costly]), ('all', q[q.n == n])):
        md[f'{lab}_{n}'] = dict(choices=len(g), keep=round(100 * float(g.rr_keep.median()), 1), tree=round(100 * float(g.rr_tree.median()), 1), below=int((g.rr_tree <= 0.05).sum()), keep_below=int((g.rr_keep <= 0.05).sum()))
json.dump(md, open(R / 'weather_after_step4_medians.json', 'w'), indent=1); print(md)
