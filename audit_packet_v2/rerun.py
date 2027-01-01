"""rerun.py -- rerun one audit record from the fields the record itself states.

    python rerun.py --case compas --weight "age < 25" --tolerance 0.05 --seed 0 --cutoff 5 --out my.json
    python rerun.py --case agents --weight "repo == 'sympy'" --tolerance 0.10 --seed 2 --out my.json

--case compas : the public ProPublica COMPAS records (data/compas-scores-two-years.csv); six candidate
                models compared by misclassification error; --cutoff is the decile at which COMPAS
                calls a person high risk.
--case agents : 24 coding agents on the 2,294 tasks of the public SWE-bench test split
                (data/agents_losses.csv; 1 = task not resolved); columns instance_id, repo.
--weight      : the deployment, as a pandas query on the columns of the data file.  The deployment
                counts the cases the query selects and no others.
The script splits the data with --seed into a benchmark and a held-out part, runs the deployment
regret test on the benchmark, and measures the regret on the held-out part.  It writes one record
(JSON) with every field needed to rerun it.  Needs numpy, pandas, scikit-learn.
"""
import argparse, importlib.util, warnings, hashlib, json, sys, platform; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, sklearn
from pathlib import Path
HERE = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location('drt', HERE / 'drt.py'); drt = importlib.util.module_from_spec(s); s.loader.exec_module(drt)
ap = argparse.ArgumentParser(); ap.add_argument('--case', required=True, choices=['compas', 'agents']); ap.add_argument('--weight', required=True)
ap.add_argument('--seed', type=int, default=0); ap.add_argument('--tolerance', type=float, default=0.05); ap.add_argument('--cutoff', type=int, default=5)
ap.add_argument('--label', type=str, default=''); ap.add_argument('--out', type=str, default='my_record.json')
a = ap.parse_args(); seed, eps = a.seed, a.tolerance
FILE = {'compas': 'compas-scores-two-years.csv', 'agents': 'agents_losses.csv'}[a.case]; sha = hashlib.sha256((HERE / 'data' / FILE).read_bytes()).hexdigest()
if a.case == 'compas':
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
    from sklearn.tree import DecisionTreeClassifier
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    d = pd.read_csv(HERE / 'data' / FILE); d = d.loc[:, ~d.columns.duplicated()]
    d = d[(d.days_b_screening_arrest.abs() <= 30) & (d.is_recid != -1) & (d.c_charge_degree != 'O') & (d.score_text != 'N/A')].reset_index(drop=True)
    y = d.two_year_recid.values.astype(int)
    X7 = np.c_[d.age, (d.sex == 'Male'), d.priors_count, d.juv_fel_count, d.juv_misd_count, d.juv_other_count, (d.c_charge_degree == 'F')].astype(float)
    compas = d['decile_score'].values >= a.cutoff; NAMES = ['COMPAS', 'logit 2', 'logit 7', 'forest', 'boosting', 'tree 3']
    idx = np.random.default_rng(seed).permutation(len(y)); tr = idx[:2000]; rest = idx[2000:]; h = len(rest) // 2; bn, tu = rest[:h], rest[h:]
    fit = [make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X7[tr][:, [0, 2]], y[tr]),
           make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X7[tr], y[tr]),
           RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=seed).fit(X7[tr], y[tr]),
           HistGradientBoostingClassifier(random_state=seed).fit(X7[tr], y[tr]),
           DecisionTreeClassifier(max_depth=3, random_state=seed).fit(X7[tr], y[tr])]
    pred = lambda I: np.array([compas[I], fit[0].predict(X7[I][:, [0, 2]]) == 1] + [m.predict(X7[I]) == 1 for m in fit[1:]])
    Lb, Lt = (pred(bn) != (y[bn] == 1)).astype(float), (pred(tu) != (y[tu] == 1)).astype(float)
else:
    d = pd.read_csv(HERE / 'data' / FILE); NAMES = [c for c in d.columns if c.startswith('agent_')]; g = np.random.default_rng(seed); bn, tu = [], []
    for r in sorted(d.repo.unique()):
        j = g.permutation(np.where(d.repo.values == r)[0]); h = len(j) // 2; bn += list(j[:h]); tu += list(j[h:])
    bn, tu = np.array(bn), np.array(tu); Lall = d[NAMES].values.T.astype(float); Lb, Lt = Lall[:, bn], Lall[:, tu]
mask = np.zeros(len(d), bool); mask[d.query(a.weight).index] = True
f = int(np.argmin(Lb.mean(1))); risk = float(Lb[f].mean()); w = mask[bn].astype(float); wt = mask[tu].astype(float)
if w.sum() == 0 or wt.sum() == 0: sys.exit('the weight selects no case in the benchmark or in the held-out part')
dep = (Lt * wt).sum(1) / wt.sum(); rr = float((dep[f] - dep.min()) / risk)
out = drt.regret_test_joint(Lb, w / w.mean(), rng=np.random.default_rng(seed), eps=(eps,))
verdict = 'certified' if out[f'cert_j_{eps}'] else 'exceeds' if out[f'exceed_j_{eps}'] else 'undetermined'
rec = dict(case=a.case, deployment_label=a.label or a.weight, weight_query=a.weight, tolerance=eps, seed=seed)
if a.case == 'compas': rec['cutoff'] = a.cutoff
rec.update(data_file=FILE, data_sha256=sha, versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scikit_learn=sklearn.__version__),
           benchmark_cases=int(len(bn)), cases_counted_by_weight=int(w.sum()), winner=NAMES[f], verdict=verdict, upper_bound_pct=round(100 * out['rr_ucb_j'], 1),
           held_out_regret_pct=round(100 * rr, 1), held_out_best=NAMES[int(np.argmin(dep))],
           verdict_agrees_with_held_out='' if verdict == 'undetermined' else ('yes' if (verdict == 'certified') == (rr <= eps) else 'NO'))
Path(a.out).write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))
