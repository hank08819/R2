"""u108_e2e_income.py -- post-review end-to-end comparison of four selection rules, census income.

Protocol, written 2026-12-29 before the run (post-review, not pre-registered).  Same question,
rules, label sizes, draws and flag action as u106_e2e_commute.py; case, data, seeds, sizes,
thirteen learners and the three weights are exactly those of u78.  The n labeled records are
drawn from the deployment pool; realized regret is scored on the disjoint truth sample.
Reported whatever the outcome.  Writes results/universal/e2e_income_more.csv.

    python u108_e2e_income.py [pilot]
"""
import sys, time, importlib.util, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
def mod(name, fn):
    s = importlib.util.spec_from_file_location(name, HERE / fn); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
u78 = mod('u78', 'u78_acs_regret_joint.py'); u77 = u78.u77
from folktables.load_acs import state_list
R = u78.R; SIZES, NREP, NBOOT, ALPHA = [2000, 5000], 20, 1000, 0.05

def spot_test(L, f, rng):
    """The spot-check of u60/u80: choice f fixed, equal weights on labeled deployment losses."""
    D = L[f] - np.delete(L, f, axis=0)
    theta = D.mean(1); psi = D - theta[:, None]; n = L.shape[1]
    se = psi.std(1, ddof=1) / np.sqrt(n); ok = se > 0
    z = theta[ok] / se[ok]
    zmax = ((rng.standard_normal((NBOOT, n)) @ psi[ok].T) / n / se[ok]).max(1)
    return int(z.max() > float(np.quantile(zmax, 1 - ALPHA)))

def run(seeds, deps):
    rows = []; t0 = time.time()
    NT, NE, NP, NU = u78.N_TRAIN, u78.N_TEST, u78.N_POOL, u78.N_TRUTH
    for seed in seeds:
        rng = np.random.default_rng(seed)                      # same stream as u78
        Xca, yca = u78.load('CA', '2018'); Fca = u78.full(Xca, 'CA', '2018')
        idx = rng.permutation(len(yca))
        tr, te, pb = idx[:NT], idx[NT:NT + NE], idx[NT + NE:NT + NE + NP]
        models = u78.learners(seed)
        for m in models: m.fit(Fca[tr], yca[tr])
        Lb = np.array([(m.predict(Fca[te]) - yca[te]) ** 2 for m in models])
        f = int(np.argmin(Lb.mean(1))); risk = float(Lb[f].mean())
        rng2 = np.random.default_rng(7000 + seed)
        for st, yr in deps:
            Xd, yd = u78.load(st, yr); Fd = u78.full(Xd, st, yr)
            jdx = rng.permutation(len(yd))
            truth, pool = jdx[:NU], jdx[NU:NU + NP]
            if len(pool) < 1000:
                half = len(yd) // 2; truth, pool = jdx[:half], jdx[half:]
            dep = np.array([(m.predict(Fd[truth]) - yd[truth]) ** 2 for m in models]).mean(1)
            rr = lambda g: float((dep[g] - dep.min()) / risk)
            weights = {'classifier': u78.classifier_weight(Xca[pb], Xd[pool], Xca[te], seed)[0],
                       'marginals': u78.marginal_weight(Xca[te], Xd[pool]),
                       'birthplace': u78.classifier_weight(Xca[pb], Xd[pool], Xca[te], seed, birth_state=True)[0]}
            rw, exceed = {}, 0
            for var, r in weights.items():
                rw[var] = int(np.argmin((Lb * r).mean(1)))
                o = u77.regret_test_joint(Lb, r, rng=np.random.default_rng(1000 + seed))
                exceed = max(exceed, int(o.get('exceed_j_0.05', 0)))
            Lp = np.array([(m.predict(Fd[pool]) - yd[pool]) ** 2 for m in models])
            for n in SIZES:
                if n > Lp.shape[1]: continue
                for b in range(NREP):
                    s = rng2.choice(Lp.shape[1], n, replace=False)
                    g_lab = int(np.argmin(Lp[:, s].mean(1)))
                    flag = spot_test(Lp[:, s], f, rng2)
                    g_tree = g_lab if (flag or exceed) else f
                    rows.append(dict(state=st, year=yr, seed=seed, n=n, rep=b, pool=Lp.shape[1], f=f, best=int(np.argmin(dep)),
                                     rr_keep=rr(f), rr_labels=rr(g_lab), rr_tree=rr(g_tree), flag=int(flag), exceed=exceed,
                                     g_labels=g_lab, g_tree=g_tree,
                                     **{f'rr_rw_{v}': rr(g) for v, g in rw.items()}, **{f'g_rw_{v}': g for v, g in rw.items()}))
            print(f'  seed {seed} {st} {yr} done {time.time() - t0:.0f}s', flush=True)
    return pd.DataFrame(rows)

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'pilot':
        t = run([0], [('TX', '2018'), ('AL', '2018')])
        print(t.groupby('n')[['rr_keep', 'rr_labels', 'rr_tree', 'rr_rw_marginals', 'flag']].mean().round(4)); print('PILOT_OK', len(t))
    else:
        deps = [(s, '2018') for s in state_list if s not in ('CA', 'PR')] + [('CA', y) for y in ('2019', '2021', '2022')]
        t = run([0, 1, 2], deps); t.to_csv(R / 'e2e_income_more.csv', index=False); print('E2E_INCOME_DONE', len(t))
