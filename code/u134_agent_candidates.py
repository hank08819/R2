"""u134_agent_candidates.py -- does the number of candidates move the verdict rate, off the floor?

Protocol, written 2026-12-31 before the run.  u131(b) compared 173 and 24 agents on 500 tasks, where
both rates sit near zero.  Here the benchmark is all 2,294 tasks, where the rate is not at the floor.
Candidate sets: 6 and 12 agents drawn at random from the 24 (five draws each, seeds 0-4) and all 24.
Same nine deployments, tolerances 5, 10, 20 percent, DRT with seed 0.  Read-out: determinate verdicts
out of all deployment-by-draw cells, per K and tolerance, and how many agree with the full-table
regret of that candidate set.  Reported whatever the outcome.  Writes agent_candidates.csv.
"""
import numpy as np, pandas as pd, io, contextlib
from pathlib import Path
src = open('u131_agent_scale2.py').read(); body = src[src.index('"""', 10) + 3:]; ns = {'__file__': str(Path('u131_agent_scale2.py').resolve())}
with contextlib.redirect_stdout(io.StringIO()): exec(body[:body.index("EPS = (0.05, 0.1, 0.2); rows = []")], ns)
L, repo, big, u77 = ns['L'], ns['repo'], ns['big'], ns['u77']; R = Path(ns['__file__']).parent.parent / 'results' / 'universal'
EPS = (0.05, 0.1, 0.2); rows = []
def run(Lm, K, draw):
    f = int(np.argmin(Lm.mean(1))); risk = float(Lm[f].mean()); W = {f'{r} alone': (repo == r).astype(float) for r in big}
    eq = np.zeros(len(repo))
    for r in pd.Series(repo).unique(): eq[repo == r] = 1.0 / (repo == r).sum()
    W['repositories equally'] = eq; W['all but django'] = (repo != 'django').astype(float)
    for name, w0 in W.items():
        dep = (Lm * w0).sum(1) / w0.sum(); rr = float((dep[f] - dep.min()) / risk)
        with contextlib.redirect_stdout(io.StringIO()): out = u77.regret_test_joint(Lm, w0 / w0.mean(), rng=np.random.default_rng(0), eps=EPS)
        rows.append(dict(K=K, draw=draw, deployment=name, rr_table=rr, crit=out['crit_j'], **{f'c{int(100*e):02d}': out[f'cert_j_{e}'] for e in EPS}, **{f'x{int(100*e):02d}': out[f'exceed_j_{e}'] for e in EPS}))
for K in (6, 12):
    for s in range(5): run(L[np.sort(np.random.default_rng(s).choice(L.shape[0], K, replace=False))], K, s)
run(L, 24, 0)
d = pd.DataFrame(rows); d.to_csv(R / 'agent_candidates.csv', index=False)
for K, g in d.groupby('K'):
    line = f"K {K:3d} cells {len(g):3d} mean crit {g.crit.mean():.2f} |"
    for e, k in zip(EPS, ('05', '10', '20')):
        c = g['c' + k] == 1; x = g['x' + k] == 1; ok = int((c & (g.rr_table <= e)).sum() + (x & (g.rr_table > e)).sum())
        line += f" eps {k}: det {int((c | x).sum())} ({100 * (c | x).mean():.0f}%) agree {ok} |"
    print(line)
