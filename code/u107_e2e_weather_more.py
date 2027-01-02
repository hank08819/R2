"""u107_e2e_weather.py -- post-review end-to-end comparison of four selection rules, Shifts weather.

Protocol, written 2026-12-29 before the run (post-review, not pre-registered).  Same question,
rules, label sizes, draws and flag action as u106_e2e_commute.py; case, data, seeds, sizes,
learners and the three weights are exactly those of u86.  Realized regret is scored on the
deployment's truth sample, disjoint from the labeled pool.  Reported whatever the outcome.
Writes results/universal/e2e_weather_more.csv (one row per seed, cell, n, draw).

    python u107_e2e_weather.py [pilot]
"""
import sys, time, importlib.util, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
def mod(name, fn):
    s = importlib.util.spec_from_file_location(name, HERE / fn); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
u86 = mod('u86', 'u86_weather_prereg.py'); u77 = u86.u77
R = u86.R; SIZES, NREP = [2000, 5000], 20

def run(seeds, deps, d, feat):
    ci = {c: feat.index(c) for c in feat}; rows = []; t0 = time.time()
    B = d[d.cell.isin(u86.BENCH)]; Xb, yb = B[feat].values, B[u86.TARGET].values
    NT, NE, NP, NU = u86.N_TRAIN, u86.N_TEST, u86.N_POOL, u86.N_TRUTH
    for seed in seeds:
        rng = np.random.default_rng(seed)                      # same stream as u86 up to the pool draw
        idx = rng.permutation(len(yb))
        tr, te, pb = idx[:NT], idx[NT:NT + NE], idx[NT + NE:NT + NE + NP]
        models = u86.u65.learners13(seed, len(feat), u86.u58.learners)[:12]
        for m in models: m.fit(Xb[tr], yb[tr])
        Lb = np.array([(m.predict(Xb[te]) - yb[te]) ** 2 for m in models])
        f = int(np.argmin(Lb.mean(1))); risk = float(Lb[f].mean())
        rng2 = np.random.default_rng(7000 + seed)
        for c in deps:
            D = d[d.cell == c]; Xd, yd = D[feat].values, D[u86.TARGET].values
            jdx = rng.permutation(len(yd))
            truth, pool = jdx[:NU], jdx[NU:NU + NP]
            if len(pool) < 1000:
                half = len(yd) // 2; truth, pool = jdx[:half], jdx[half:]
            dep = np.array([(m.predict(Xd[truth]) - yd[truth]) ** 2 for m in models]).mean(1)
            rr = lambda g: float((dep[g] - dep.min()) / risk)
            cf = [ci[k] for k in u86.CLF_FEAT]; rf = [ci[k] for k in u86.RAKE_FEAT]
            weights = {'classifier': u86.classifier_weight(Xb[pb][:, cf], Xd[pool][:, cf], Xb[te][:, cf], seed),
                       'classifier_all': u86.classifier_weight(Xb[pb], Xd[pool], Xb[te], seed),
                       'marginals': u86.marginal_weight(Xb[te][:, rf], Xd[pool][:, rf])}
            rw, exceed = {}, 0
            for var, r in weights.items():
                rw[var] = int(np.argmin((Lb * r).mean(1)))
                o = u77.regret_test_joint(Lb, r, rng=np.random.default_rng(1000 + seed))
                exceed = max(exceed, int(o.get('exceed_j_0.05', 0)))
            Lp = np.array([(m.predict(Xd[pool]) - yd[pool]) ** 2 for m in models])
            for n in SIZES:
                if n > Lp.shape[1]: continue
                for b in range(NREP):
                    s = rng2.choice(Lp.shape[1], n, replace=False)
                    g_lab = int(np.argmin(Lp[:, s].mean(1)))
                    flag = u86.spot_test(Lp[:, s], f, risk, rng2)['reject']
                    g_tree = g_lab if (flag or exceed) else f
                    rows.append(dict(cell=c, seed=seed, n=n, rep=b, pool=Lp.shape[1], f=f, best=int(np.argmin(dep)),
                                     rr_keep=rr(f), rr_labels=rr(g_lab), rr_tree=rr(g_tree), flag=int(flag), exceed=exceed,
                                     g_labels=g_lab, g_tree=g_tree,
                                     **{f'rr_rw_{v}': rr(g) for v, g in rw.items()}, **{f'g_rw_{v}': g for v, g in rw.items()}))
            print(f'  seed {seed} {c} done {time.time() - t0:.0f}s', flush=True)
    return pd.DataFrame(rows)

if __name__ == '__main__':
    d, feat = u86.load(); n = d.cell.value_counts()
    deps = sorted(c for c in n.index if c not in u86.BENCH and n[c] >= u86.MIN_ROWS)
    print(len(feat), 'features;', len(deps), 'deployments', flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == 'pilot':
        t = run([0], deps[:2], d, feat); print(t.groupby('n')[['rr_keep', 'rr_labels', 'rr_tree', 'flag']].mean().round(4)); print('PILOT_OK', len(t))
    elif len(sys.argv) > 1 and sys.argv[1].startswith('seed='):     # one seed per process
        k = int(sys.argv[1][5:]); t = run([k], deps, d, feat); t.to_csv(R / f'e2e_weather_more_seed{k}.csv', index=False); print('E2E_SEED_DONE', k, len(t), flush=True)
    else:
        t = run([0, 1, 2], deps, d, feat); t.to_csv(R / 'e2e_weather_more.csv', index=False); print('E2E_WEATHER_DONE', len(t))
