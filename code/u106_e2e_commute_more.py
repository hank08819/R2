"""u106_e2e_commute.py -- post-review end-to-end comparison of four selection rules (FAccT 2027 revision).

Protocol, written 2026-12-29 before the run (post-review, not pre-registered).
Reviewers asked what the decision tree gains over always keeping the benchmark winner.
Case, data, seeds, sizes, learners and weights: exactly those of u80 (census commute time).
Rules compared, each scored by its realized regret ratio on the deployment's truth sample
(disjoint from the labeled pool), relative to the benchmark winner's benchmark risk:
  keep      the benchmark winner f
  reweight  argmin of the reweighted benchmark risk, per weight (no labels)
  labels    argmin of the mean loss on n labeled deployment records (n labels)
  tree      f unless the step-4 spot-check on the same n records flags it (or step 2 returns
            'exceeds' at 5 percent); if flagged, the best model on those n records (n labels)
n in {100, 500, 1000}; 20 draws per n from the labeled pool; alpha 0.05; 1,000 multiplier draws.
The action after a flag (switch to the best model on the labeled sample) was fixed by the
author on 2026-12-29, before this run.  Reported whatever the outcome: mean and median regret
ratio of each rule by n, share of draws in which each rule differs from keep, paired differences.
Writes results/universal/e2e_commute_more.csv (one row per seed, deployment, n, draw).

    python u106_e2e_commute.py          full run
    python u106_e2e_commute.py pilot    one seed, two deployments
"""
import sys, json, time, importlib.util, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
def mod(name, fn):
    s = importlib.util.spec_from_file_location(name, HERE / fn); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
u80 = mod('u80', 'u80_commute_prereg.py'); u59, u77 = u80.u59, u80.u77
from folktables.load_acs import state_list
R = u80.R; SIZES, NREP = [2000, 5000], 20

def run(seeds, deps):
    rows = []; t0 = time.time()
    for seed in seeds:
        rng = np.random.default_rng(seed)                      # same stream as u80 up to the pool draw
        Xca, yca = u80.load('CA', '2018')
        idx = rng.permutation(len(yca))
        tr, te, pb = idx[:u80.N_TRAIN], idx[u80.N_TRAIN:u80.N_TRAIN + u80.N_TEST], idx[u80.N_TRAIN + u80.N_TEST:u80.N_TRAIN + u80.N_TEST + u80.N_POOL]
        models = u80.learners(seed)
        for m in models: m.fit(Xca[tr], yca[tr])
        Lb = np.array([(m.predict(Xca[te]) - yca[te]) ** 2 for m in models])
        f = int(np.argmin(Lb.mean(1))); risk = float(Lb[f].mean())
        rng2 = np.random.default_rng(7000 + seed)              # separate stream for the new label draws
        for st, yr in deps:
            Xd, yd = u80.load(st, yr)
            jdx = rng.permutation(len(yd))
            truth, pool = jdx[:u80.N_TRUTH], jdx[u80.N_TRUTH:u80.N_TRUTH + u80.N_POOL]
            if len(pool) < 1000:
                half = len(yd) // 2; truth, pool = jdx[:half], jdx[half:]
            dep = np.array([(m.predict(Xd[truth]) - yd[truth]) ** 2 for m in models]).mean(1)
            rr = lambda g: float((dep[g] - dep.min()) / risk)
            weights = {'classifier': u59.classifier_weight(Xca[pb], Xd[pool], Xca[te], seed)[0],
                       'marginals': u59.marginal_weight(Xca[te], Xd[pool]),
                       'birthplace': u59.classifier_weight(Xca[pb], Xd[pool], Xca[te], seed, birth_state=True)[0]}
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
                    flag = u80.spot_test(Lp[:, s], f, risk, rng2)['reject']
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
        t = run([0, 1, 2], deps); t.to_csv(R / 'e2e_commute_more.csv', index=False); print('E2E_COMMUTE_DONE', len(t))
