"""rerun3.py -- recompute an audit record from the benchmark losses of one case.

    python rerun3.py --losses cases/case_01/losses.csv --weight "language == 'java'" --tolerance 0.05 --seed 0 --out my.json

losses.csv has one row per benchmark case: attribute columns and one column loss_<candidate> per
candidate (0 = right, 1 = wrong).  --weight is a pandas query on the attribute columns; the
deployment counts the cases it selects and no others.  The script runs the deployment regret test
and writes the record.  It uses benchmark cases only; deployment outcomes are not in the file.
"""
import argparse, importlib.util, hashlib, json, platform, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location('drt', HERE / 'drt.py'); drt = importlib.util.module_from_spec(s); s.loader.exec_module(drt)
ap = argparse.ArgumentParser(); ap.add_argument('--losses', required=True); ap.add_argument('--weight', required=True)
ap.add_argument('--tolerance', type=float, default=0.05); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--out', default='my_record.json')
a = ap.parse_args(); eps = a.tolerance
d = pd.read_csv(a.losses); C = [c for c in d.columns if c.startswith('loss_')]; L = d[C].values.T.astype(float)
w = np.zeros(len(d)); w[d.query(a.weight).index] = 1.0
if w.sum() == 0: raise SystemExit('the weight selects no benchmark case')
f = int(np.argmin(L.mean(1))); out = drt.regret_test_joint(L, w / w.mean(), rng=np.random.default_rng(a.seed), eps=(eps,))
verdict = 'certified' if out[f'cert_j_{eps}'] else 'exceeds' if out[f'exceed_j_{eps}'] else 'undetermined'
rec = dict(weight_query=a.weight, tolerance=eps, seed=a.seed, data_sha256=hashlib.sha256(Path(a.losses).read_bytes()).hexdigest(),
           versions=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__),
           benchmark_cases=int(len(d)), cases_counted_by_weight=int(w.sum()), candidates=len(C), winner=C[f][5:], winner_benchmark_error=round(float(L[f].mean()), 4),
           verdict=verdict, upper_bound_pct=round(100 * out['rr_ucb_j'], 1))
Path(a.out).write_text(json.dumps(rec, indent=1)); print(json.dumps(rec, indent=1))
