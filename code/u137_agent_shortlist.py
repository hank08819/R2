"""u137_agent_shortlist.py -- verdicts when the choice is among a shortlist of the best agents.

Protocol, written 2027-01-01 before the run.  An auditor usually chooses among a few leading
candidates, not among every entry.  Shortlists: the 3, 6 and 12 agents with the lowest benchmark
risk, and all 24.  Two designs.
(a) Held-out: the five splits of u129 (benchmark pool of about 1,144 tasks, held-out half); the
    shortlist is picked on the pool; a verdict is checked against the held-out half.
(b) Whole split: all 2,294 tasks as the benchmark, checked against the full-table regret.
Nine deployments, tolerances 5, 10, 20 percent, DRT seeded as in u129.  Read-out: determinate
verdicts and how many agree, per shortlist size and tolerance.  Reported whatever the outcome.
Writes agent_shortlist.csv.
"""
import numpy as np, pandas as pd, io, contextlib
from pathlib import Path
src = open('u129_agent_scale.py').read(); body = src[src.index('"""', 10) + 3:]; ns = {'__file__': str(Path('u129_agent_scale.py').resolve())}
with contextlib.redirect_stdout(io.StringIO()): exec(body[:body.index("EPS = (0.05, 0.1, 0.2); rows = []")], ns)
L, repo, cnt, u77, weights, R = ns['L'], ns['repo'], ns['cnt'], ns['u77'], ns['weights'], ns['R']
EPS = (0.05, 0.1, 0.2); rows = []
def run(bn, tu, seed, design, k):
    top = np.argsort(L[:, bn].mean(1), kind='stable')[:k]; Lb = L[np.ix_(top, bn)]; Lt = L[np.ix_(top, tu)]
    f = int(np.argmin(Lb.mean(1))); risk = float(Lb[f].mean()); Wb, Wt = weights(repo[bn]), weights(repo[tu])
    for name in Wb:
        w, wt = Wb[name], Wt[name]
        if w.sum() == 0 or wt.sum() == 0: continue
        dep = (Lt * wt).sum(1) / wt.sum(); rr = float((dep[f] - dep.min()) / risk)
        with contextlib.redirect_stdout(io.StringIO()): out = u77.regret_test_joint(Lb, w / w.mean(), rng=np.random.default_rng(seed), eps=EPS)
        rows.append(dict(design=design, seed=seed, k=k, deployment=name, rr=rr, rr_ucb=out['rr_ucb_j'], **{f'c{int(100*e):02d}': out[f'cert_j_{e}'] for e in EPS}, **{f'x{int(100*e):02d}': out[f'exceed_j_{e}'] for e in EPS}))
for seed in range(5):
    g = np.random.default_rng(seed); pool, truth = [], []
    for rp in cnt.index:
        j = g.permutation(np.where(repo == rp)[0]); h = len(j) // 2; pool += list(j[:h]); truth += list(j[h:])
    for k in (3, 6, 12, 24): run(np.array(pool), np.array(truth), seed, 'held-out', k)
allt = np.arange(L.shape[1])
for k in (3, 6, 12, 24): run(allt, allt, 0, 'whole', k)
d = pd.DataFrame(rows); d.to_csv(R / 'agent_shortlist.csv', index=False)
for (des, k), g in d.groupby(['design', 'k'], sort=False):
    line = f"{des:9s} k {k:2d} cells {len(g):2d} |"
    for e, kk in zip(EPS, ('05', '10', '20')):
        c = g['c' + kk] == 1; x = g['x' + kk] == 1; ok = int((c & (g.rr <= e)).sum() + (x & (g.rr > e)).sum())
        line += f" {kk}: det {int((c | x).sum())} ({100 * (c | x).mean():.0f}%) cert {int(c.sum())} exc {int(x.sum())} agree {ok} |"
    print(line)
