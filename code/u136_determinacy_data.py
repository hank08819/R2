"""u136_determinacy_data.py -- does the index of Proposition "When a verdict is determinate" order the agent verdicts?

Protocol, written 2026-12-31 before the run.  Same design as u129 (24 agents, 2,294 tasks, five splits
into a benchmark pool and a held-out half, nested benchmarks of 250, 500 and all pool tasks, nine
deployments, tolerances 5, 10, 20 percent; 405 cells).  For each cell compute, from the benchmark,
the band half-width B = 2*lam*(max_g se_fg + eps*se_m) of part (i), and from the held-out half the
margin Delta = eps*m_f - max(0, max_g theta_fg) (m_f and theta_fg measured on the held-out half).
Index S = |Delta| / B.  Part (i) says S > 1 gives a correct determinate verdict when the band holds.
Read-out, fixed in advance: cells, determinate share and wrong determinate verdicts in the bins
S < 0.25, 0.25-0.5, 0.5-1, >= 1; and the Spearman correlation of S with the determinate indicator.
The held-out margin is itself an estimate, so S >= 1 cells that are undetermined are reported, not hidden.
Reported whatever the outcome.  Writes determinacy_data.csv.
"""
import numpy as np, pandas as pd, io, contextlib
from pathlib import Path
from scipy.stats import spearmanr
src = open('u129_agent_scale.py').read(); body = src[src.index('"""', 10) + 3:]; ns = {'__file__': str(Path('u129_agent_scale.py').resolve())}
with contextlib.redirect_stdout(io.StringIO()): exec(body[:body.index("EPS = (0.05, 0.1, 0.2); rows = []")], ns)
L, repo, cnt, u77, weights, R = ns['L'], ns['repo'], ns['cnt'], ns['u77'], ns['weights'], ns['R']
EPS = (0.05, 0.1, 0.2); rows = []
def run(bn, tu, seed, label):
    Lb, Lt = L[:, bn], L[:, tu]; K, n = Lb.shape; f = int(np.argmin(Lb.mean(1))); Wb, Wt = weights(repo[bn]), weights(repo[tu])
    for name in Wb:
        w = Wb[name]; wt = Wt[name]
        if w.sum() == 0 or wt.sum() == 0: continue
        r = w / w.mean()
        with contextlib.redirect_stdout(io.StringIO()): out = u77.regret_test_joint(Lb, r, rng=np.random.default_rng(seed), eps=EPS)
        d = Lb[f][None, :] - Lb; th = (d * r).mean(1); se_t = np.sqrt(((r * (d - th[:, None])) ** 2).sum(1) * n / (n - 1)) / n
        se_m = float(np.sqrt(((Lb[f] - Lb[f].mean()) ** 2).sum() * n / (n - 1)) / n); lam = out['crit_j']
        rt = wt / wt.mean(); tht = ((Lt[f][None, :] - Lt) * rt).mean(1); mt = float(Lt[f].mean())
        for e in EPS:
            Delta = e * mt - max(0.0, float(tht.max())); B = 2 * lam * (float(se_t.max()) + e * se_m)
            c, x = out[f'cert_j_{e}'], out[f'exceed_j_{e}']
            rows.append(dict(seed=seed, benchmark=label, n=n, deployment=name, eps=e, kap2=float((r ** 2).mean() - 1), lam=lam, Delta=Delta, B=B, S=abs(Delta) / B,
                             det=int(c or x), wrong=int((c and Delta < 0) or (x and Delta > 0))))
for seed in range(5):
    g = np.random.default_rng(seed); pool, truth = [], []
    for rp in cnt.index:
        j = g.permutation(np.where(repo == rp)[0]); h = len(j) // 2; pool += list(j[:h]); truth += list(j[h:])
    pool = np.array(pool); truth = np.array(truth); order = np.concatenate([g.permutation(pool[repo[pool] == rp]) for rp in cnt.index])
    for n in (250, 500, len(pool)):
        keep = np.concatenate([order[repo[order] == rp][: max(1, int(round(n * (repo[pool] == rp).sum() / len(pool))))] for rp in cnt.index]) if n < len(pool) else pool
        run(keep, truth, seed, {250: '250', 500: '500'}.get(n, 'all pool'))
d = pd.DataFrame(rows); d.to_csv(R / 'determinacy_data.csv', index=False)
old = pd.read_csv(R / 'agent_scale.csv'); old = old[old.benchmark != 'Verified (reference)']
print('cells', len(d), 'determinate', int(d.det.sum()), '(u129 had', int(sum((old[f'c{k}'] + old[f'x{k}']).sum() for k in ('05', '10', '20'))), ') wrong', int(d.wrong.sum()))
d['bin'] = pd.cut(d.S, [-1, 0.25, 0.5, 1, np.inf], labels=['<0.25', '0.25-0.5', '0.5-1', '>=1'], right=False)
print(d.groupby('bin', observed=False).agg(cells=('det', 'size'), determinate=('det', 'sum'), share=('det', lambda x: round(100 * x.mean())), wrong=('wrong', 'sum')).to_string())
print('spearman S vs determinate: %.2f' % spearmanr(d.S, d.det)[0]); print('S>=1 and undetermined:', int(((d.S >= 1) & (d.det == 0)).sum()), '| S<1 and determinate:', int(((d.S < 1) & (d.det == 1)).sum()))
