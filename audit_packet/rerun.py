"""rerun.py -- rerun one audit record on the public ProPublica COMPAS records.

    python rerun.py                      # the record as issued: seed 0, tolerance 5 percent, cutoff 5
    python rerun.py --tolerance 0.02     # contest the tolerance
    python rerun.py --cutoff 7           # contest the cutoff at which COMPAS calls a defendant high risk
    python rerun.py --seed 3             # another random split
    python rerun.py --weight "age < 25"  # contest the weight: state your own population (a pandas query on the data columns)

Prints, for each of four stated weights: the benchmark winner, the verdict of the deployment regret
test (certified / exceeds / undetermined), its upper bound, and the regret realized on held-out
records.  Writes my_record.csv.  Needs numpy, pandas, scikit-learn.  Runs in under a minute.
"""
import argparse, importlib.util, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
HERE = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location('drt', HERE / 'drt.py'); drt = importlib.util.module_from_spec(s); s.loader.exec_module(drt)
ap = argparse.ArgumentParser(); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--tolerance', type=float, default=0.05); ap.add_argument('--cutoff', type=int, default=5); ap.add_argument('--weight', type=str, default=None); ap.add_argument('--out', type=str, default='my_record.csv')
a = ap.parse_args(); seed, eps = a.seed, a.tolerance

d = pd.read_csv(HERE / 'data' / 'compas-scores-two-years.csv')
d = d[(d.days_b_screening_arrest.abs() <= 30) & (d.is_recid != -1) & (d.c_charge_degree != 'O') & (d.score_text != 'N/A')].reset_index(drop=True)
y = d.two_year_recid.values.astype(int); race = d.race.values
X7 = np.c_[d.age, (d.sex == 'Male'), d.priors_count, d.juv_fel_count, d.juv_misd_count, d.juv_other_count, (d.c_charge_degree == 'F')].astype(float)
compas = (d['decile_score'].iloc[:, 0] if isinstance(d['decile_score'], pd.DataFrame) else d['decile_score']).values >= a.cutoff
NAMES = ['COMPAS', 'logit 2', 'logit 7', 'forest', 'boosting', 'tree 3']
W = {'W1 Black defendants': race == 'African-American', 'W2 Black, did not reoffend': (race == 'African-American') & (y == 0),
     'W3 white, reoffended': (race == 'Caucasian') & (y == 1), 'W4 did not reoffend': y == 0}
if a.weight:
    m = np.zeros(len(d), bool); m[d.query(a.weight).index] = True; W['contested: ' + a.weight] = m
idx = np.random.default_rng(seed).permutation(len(y)); tr = idx[:2000]; rest = idx[2000:]; h = len(rest) // 2; bn, tu = rest[:h], rest[h:]
fit = [make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X7[tr][:, [0, 2]], y[tr]),
       make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X7[tr], y[tr]),
       RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=seed).fit(X7[tr], y[tr]),
       HistGradientBoostingClassifier(random_state=seed).fit(X7[tr], y[tr]),
       DecisionTreeClassifier(max_depth=3, random_state=seed).fit(X7[tr], y[tr])]
pred = lambda I: np.array([compas[I], fit[0].predict(X7[I][:, [0, 2]]) == 1] + [m.predict(X7[I]) == 1 for m in fit[1:]])
Lb, Lt = (pred(bn) != (y[bn] == 1)).astype(float), (pred(tu) != (y[tu] == 1)).astype(float)
f = int(np.argmin(Lb.mean(1))); risk = float(Lb[f].mean()); rows = []
print(f'defendants {len(d)}; benchmark {len(bn)}; held out {len(tu)}; seed {seed}; tolerance {100 * eps:g} percent; COMPAS cutoff {a.cutoff}')
print(f'benchmark winner: {NAMES[f]} (benchmark error {100 * risk:.1f} percent)\n')
for wn, mask in W.items():
    w = mask[bn].astype(float); w = w / w.mean(); wt = mask[tu].astype(float)
    dep = (Lt * wt).sum(1) / wt.sum(); rr = float((dep[f] - dep.min()) / risk)
    out = drt.regret_test_joint(Lb, w, rng=np.random.default_rng(seed), eps=(eps,))
    verdict = 'certified' if out[f'cert_j_{eps}'] else 'exceeds' if out[f'exceed_j_{eps}'] else 'undetermined'
    agrees = '' if verdict == 'undetermined' else ('yes' if (verdict == 'certified') == (rr <= eps) else 'NO')
    rows.append(dict(weight=wn, winner=NAMES[f], tolerance=eps, verdict=verdict, upper_bound_pct=round(100 * out['rr_ucb_j'], 1),
                     held_out_regret_pct=round(100 * rr, 1), held_out_best=NAMES[int(np.argmin(dep))], verdict_agrees_with_held_out=agrees))
r = pd.DataFrame(rows); print(r.to_string(index=False)); r.to_csv(HERE / a.out, index=False); print('\nwrote', a.out)
