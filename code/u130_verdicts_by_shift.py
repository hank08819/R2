"""u130_verdicts_by_shift.py -- are benchmark-only verdicts right when the shift is large?

Protocol, written 2026-12-31 before the table was computed (post-review).  Purpose: PVp6-W3c says
the benchmark-only step is least reliable where it is needed.  This script tabulates every
existing step-2 verdict against the regret realized on held-out data, by the size of the shift.
No new experiment; existing result files only, every one of them, none dropped.
Bins of the mismatch sd_mu(r), fixed here: below 1, 1 to 2, above 2.  Tolerances 5 and 10 percent.
Two groups, by the source of the weight:
  stated on the benchmark's own cases (the deployment reweights cases the benchmark holds):
     compas_replay, lending_size, agent_scale (single-repository and all-but-django rows);
  estimated for a new place or time (the weight comes from deployment inputs or margins):
     lending_time, commute_problems, acs_problems_u78b, weather_problems, beijing_problems_u79b.
For a 0/1 subset weight the mismatch is sqrt(N/n - 1).
Read-out: per group and bin, determinate verdicts, and how many agree with held-out regret.
Reported whatever the outcome.  Writes results/universal/verdicts_by_shift.csv.
"""
import numpy as np, pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parent.parent / 'results' / 'universal'; out = []
def add(group, src, sd, rr, c, x, eps):
    for s, r, ci, xi in zip(sd, rr, c, x): out.append(dict(group=group, source=src, eps=eps, sd_r=s, rr=r, cert=int(ci), exc=int(xi)))
d = pd.read_csv(R / 'compas_replay.csv')
for e, k in ((0.05, '05'), (0.1, '10')): add('stated', 'compas', d.sd_r, d.rr, d['c' + k], d['x' + k], e)
d = pd.read_csv(R / 'lending_size.csv'); sd = np.sqrt(d.NB / d.n_b - 1)
for e, k in ((0.05, '05'), (0.1, '10')): add('stated', 'lending_size', sd, d.rr, d['c' + k], d['x' + k], e)
d = pd.read_csv(R / 'agent_scale.csv'); d = d[d.deployment != 'repositories equally']; sd = np.sqrt(d.n_bench / d.n_weighted - 1)
for e, k in ((0.05, '05'), (0.1, '10')): add('stated', 'agent_scale', sd, d.rr, d['c' + k], d['x' + k], e)
d = pd.read_csv(R / 'lending_time.csv')
for e, k in ((0.05, '05'), (0.1, '10')): add('estimated', 'lending_time', d.sd_r, d.rr, d['c' + k], d['x' + k], e)
for f in ('commute_problems', 'acs_problems_u78b', 'weather_problems', 'beijing_problems_u79b'):
    d = pd.read_csv(R / f'{f}.csv')
    for e in (0.05, 0.1): add('estimated', f, d.sd_r, d.rr_true, d[f'cert_j_{e}'], d[f'exceed_j_{e}'], e)
t = pd.DataFrame(out); t['bin'] = pd.cut(t.sd_r, [-1, 1, 2, 1e9], labels=['below 1', '1 to 2', 'above 2'])
t['det'] = t.cert + t.exc; t['ok'] = ((t.cert == 1) & (t.rr <= t.eps)) | ((t.exc == 1) & (t.rr > t.eps)); t.to_csv(R / 'verdicts_by_shift.csv', index=False)
def show(g, by):
    a = g.groupby(by, observed=True).apply(lambda x: pd.Series(dict(tests=len(x), determinate=int(x.det.sum()), certified=int(x.cert.sum()), exceeds=int(x.exc.sum()), agree=int((x.ok & (x.det == 1)).sum()), wrong=int(((~x.ok) & (x.det == 1)).sum())))); print(a.to_string())
print('BY GROUP AND BIN'); show(t, ['group', 'bin']); print('\nBY SOURCE'); show(t, ['group', 'source']); print('\nSTATED BY SOURCE AND BIN'); show(t[t.group == 'stated'], ['source', 'bin'])
