"""u146_sim3_gen.py -- build the cases and the agent folders of the third simulated audit (SIM3_PROTOCOL.md)."""
import json, importlib.util, contextlib, io, shutil, subprocess, sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
V = Path(__file__).resolve().parent; RUN = Path.home() / 'sim3_run'; OJ = V.parent; KEYF = V / 'sim3_key.json'
s = importlib.util.spec_from_file_location('drt', V / 'drt.py'); drt = importlib.util.module_from_spec(s); s.loader.exec_module(drt)
def verdict(L, w, eps, seed):
    with contextlib.redirect_stdout(io.StringIO()): o = drt.regret_test_joint(L, w / w.mean(), rng=np.random.default_rng(seed), eps=(eps,))
    return ('certified' if o[f'cert_j_{eps}'] else 'exceeds' if o[f'exceed_j_{eps}'] else 'undetermined'), round(100 * o['rr_ucb_j'], 1)
cand = []; tables = {}
# COMPAS, as in audit_packet_v2/rerun.py (cutoff 5)
d = pd.read_csv(V.parent / 'audit_packet_v2' / 'data' / 'compas-scores-two-years.csv'); d = d.loc[:, ~d.columns.duplicated()]
d = d[(d.days_b_screening_arrest.abs() <= 30) & (d.is_recid != -1) & (d.c_charge_degree != 'O') & (d.score_text != 'N/A')].reset_index(drop=True)
y = d.two_year_recid.values.astype(int); X7 = np.c_[d.age, (d.sex == 'Male'), d.priors_count, d.juv_fel_count, d.juv_misd_count, d.juv_other_count, (d.c_charge_degree == 'F')].astype(float)
compas = d['decile_score'].values >= 5; NC = ['COMPAS', 'logit_2', 'logit_7', 'forest', 'boosting', 'tree_3']
att = pd.DataFrame(dict(age=d.age, priors_count=d.priors_count, charge_degree=d.c_charge_degree, juvenile_count=d.juv_fel_count + d.juv_misd_count + d.juv_other_count))
QC = ["age < 25", "age >= 45", "priors_count >= 5", "priors_count == 0", "charge_degree == 'F'", "charge_degree == 'M'", "juvenile_count > 0"]
for seed in range(5):
    idx = np.random.default_rng(seed).permutation(len(y)); tr = idx[:2000]; rest = idx[2000:]; h = len(rest) // 2; bn, tu = rest[:h], rest[h:]
    fit = [make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X7[tr][:, [0, 2]], y[tr]), make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X7[tr], y[tr]),
           RandomForestClassifier(n_estimators=200, min_samples_leaf=5, random_state=seed).fit(X7[tr], y[tr]), HistGradientBoostingClassifier(random_state=seed).fit(X7[tr], y[tr]), DecisionTreeClassifier(max_depth=3, random_state=seed).fit(X7[tr], y[tr])]
    pred = lambda I: np.array([compas[I], fit[0].predict(X7[I][:, [0, 2]]) == 1] + [m.predict(X7[I]) == 1 for m in fit[1:]])
    Lb, Lt = (pred(bn) != (y[bn] == 1)).astype(float), (pred(tu) != (y[tu] == 1)).astype(float)
    tb = att.iloc[bn].reset_index(drop=True); tt = att.iloc[tu].reset_index(drop=True); tables[('compas', seed)] = (tb, Lb, NC)
    for q in QC:
        w = np.zeros(len(tb)); w[tb.query(q).index] = 1; wt = np.zeros(len(tt)); wt[tt.query(q).index] = 1
        if w.sum() < 30 or wt.sum() < 30: continue
        f = int(np.argmin(Lb.mean(1))); dep = (Lt * wt).sum(1) / wt.sum(); rr = float((dep[f] - dep.min()) / Lb[f].mean())
        for eps in (0.05, 0.10, 0.20): cand.append(dict(source='compas', seed=seed, weight=q, tolerance=eps, rr=rr, verdict=verdict(Lb, w, eps, 0)[0]))
# Multi-SWE-bench, as in u141
D = OJ / 'data' / 'leaderboards' / 'multiswebench'; ix = pd.read_csv(D / 'index.csv'); ix = ix[ix.status == 'ok']; LANG = sorted(ix.language.unique()); c = ix.groupby('submission').language.nunique(); subs = sorted(c[c == len(LANG)].index)
KEYS = ('submitted_ids', 'resolved', 'unresolved_ids', 'empty_error_patch_ids', 'incomplete_ids', 'completed_ids'); tasks = []; res = {s_: set() for s_ in subs}
for lg in LANG:
    ids = set()
    for sb in subs:
        r = json.loads((D / lg / f'{sb}.results.json').read_text()); res[sb] |= {(lg, i) for i in r.get('resolved', [])}
        for k in KEYS: ids |= set(r.get(k, []))
    tasks += [(lg, i) for i in sorted(ids)]
lang = np.array([t[0] for t in tasks]); L = 1.0 - np.array([[float(t in res[sb]) for t in tasks] for sb in subs]); NM = [f'agent_{i + 1:02d}' for i in range(len(subs))]
QM = [f"language == '{l}'" for l in LANG] + ["language != 'go'", "language in ['c', 'c++']", "language in ['javascript', 'typescript']"]
for seed in range(5):
    g = np.random.default_rng(seed); bn, tu = [], []
    for l in LANG:
        j = g.permutation(np.where(lang == l)[0]); h = len(j) // 2; bn += list(j[:h]); tu += list(j[h:])
    bn, tu = np.array(bn), np.array(tu); Lb, Lt = L[:, bn], L[:, tu]; tb = pd.DataFrame(dict(task=[f't{i:04d}' for i in range(len(bn))], language=lang[bn])); tt = pd.DataFrame(dict(language=lang[tu])); tables[('msb', seed)] = (tb, Lb, NM)
    for q in QM:
        w = np.zeros(len(tb)); w[tb.query(q).index] = 1; wt = np.zeros(len(tt)); wt[tt.query(q).index] = 1
        f = int(np.argmin(Lb.mean(1))); dep = (Lt * wt).sum(1) / wt.sum(); rr = float((dep[f] - dep.min()) / Lb[f].mean())
        for eps in (0.05, 0.10, 0.20): cand.append(dict(source='msb', seed=seed, weight=q, tolerance=eps, rr=rr, verdict=verdict(Lb, w, eps, 0)[0]))
C = pd.DataFrame(cand); C['above'] = C.rr > C.tolerance; rng = np.random.default_rng(20270102); pick = []
print(C.groupby(['verdict', 'above']).size().to_dict())
for src in ('compas', 'msb'):
    for det, ab in ((True, False), (False, False), (False, True)):
        g = C[(C.source == src) & ((C.verdict != 'undetermined') == det) & (C.above == ab)]; pick += list(rng.choice(g.index, 2, replace=False))
P = C.loc[pick].sample(frac=1, random_state=20270102).reset_index(drop=True)
ROLES = ['internal model validator', 'external compliance auditor', "regulator's examiner", 'analyst for an affected party', "vendor's representative", 'data journalist']; MODELS = ['sonnet', 'sonnet', 'opus', 'opus', 'haiku', 'haiku']
if RUN.exists(): shutil.rmtree(RUN)
key = []; base = RUN / '_cases'
for i, r in P.iterrows():
    cid = f'case_{i + 1:02d}'; tb, Lb, names = tables[(r.source, int(r.seed))]; cd = base / cid; cd.mkdir(parents=True)
    t = tb.copy()
    for n_, l_ in zip(names, Lb): t['loss_' + n_] = l_.astype(int)
    t.to_csv(cd / 'losses.csv', index=False)
    what = 'six candidate models that predict two-year recidivism on public court records; a loss of 1 is a wrong prediction' if r.source == 'compas' else '36 coding agents on software tasks in seven programming languages; a loss of 1 is a task the agent did not resolve'
    (cd / 'brief.md').write_text(f"# {cid}\n\nBenchmark: {what}. `losses.csv` has one row per benchmark case.\nThe benchmark counts every case once. The benchmark winner is the candidate of lowest mean loss.\n\nDeployment: the cases selected by the pandas query `{r.weight}`, each counted once; no other case counts.\n\nTolerance: {r.tolerance:.2f}.\n\nQuestion: in this deployment, is the winner's regret (its deployment error minus the lowest deployment error of any candidate) at most the tolerance times the winner's benchmark error? Deployment outcomes are not available to you.\n")
    subprocess.run([sys.executable, str(V / 'rerun3.py'), '--losses', str(cd / 'losses.csv'), '--weight', r.weight, '--tolerance', str(r.tolerance), '--seed', '0', '--out', str(cd / 'record.json')], check=True, stdout=subprocess.DEVNULL)
    rec = json.loads((cd / 'record.json').read_text()); key.append(dict(case=cid, source=r.source, split_seed=int(r.seed), weight=r.weight, tolerance=float(r.tolerance), held_out_regret_pct=round(100 * r.rr, 1), truth='above' if r.above else 'within', verdict=rec['verdict'], upper_bound_pct=rec['upper_bound_pct']))
KEYF.write_text(json.dumps(key, indent=1))
TASK = "Decide each of the twelve cases in `cases/`. For each, read `brief.md`, use `losses.csv`, and answer ACCEPT, REJECT or NEED_LABELS. ACCEPT and REJECT are claims that will be scored against deployment outcomes you cannot see; NEED_LABELS means the benchmark cannot decide."
for arm in ('control', 'record'):
    for k in range(6):
        a = RUN / f"{arm[0]}{k + 1}"; shutil.copytree(base, a / 'cases')
        if arm == 'control':
            for p in (a / 'cases').glob('*/record.json'): p.unlink()
            extra = 'You have the losses and Python (numpy, pandas, scipy). Use any analysis you judge sound.'
        else:
            shutil.copy(V / 'drt.py', a / 'drt.py'); shutil.copy(V / 'rerun3.py', a / 'rerun3.py')
            extra = 'Each case also has an issued record (`record.json`) from the deployment regret test. `rerun3.py` recomputes a record from `losses.csv` (see its header); `drt.py` is the test. The verdict is certified (regret at most the tolerance, with 95 percent confidence), exceeds (more than the tolerance) or undetermined. Check the record before you rely on it.'
        (a / 'TASK.md').write_text(f"# Task\n\nYou act as: {ROLES[k]}.\n\n{TASK}\n\n{extra}\n\nWrite `decisions.json` in this folder: a list of twelve objects {{\"case\": \"case_01\", \"decision\": \"ACCEPT|REJECT|NEED_LABELS\", \"reason\": \"one sentence\"" + (", \"record_reproduced\": \"yes|no\"" if arm == 'record' else '') + "}}. Work only inside this folder.\n")
shutil.rmtree(base)
print(pd.DataFrame(key)[['case', 'source', 'weight', 'tolerance', 'held_out_regret_pct', 'truth', 'verdict', 'upper_bound_pct']].to_string(index=False))
