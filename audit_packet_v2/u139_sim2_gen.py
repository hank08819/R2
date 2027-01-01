"""u139_sim2_gen.py -- build the six agent folders of the second simulated audit and the answer key.
Protocol: universal_metric/FAccT2027_R2/audit_packet_v2/SIM2_PROTOCOL.md.  Seed 20270101.
The key is written outside the agent folders (sim2_key.json next to this script's results)."""
import json, subprocess, shutil, sys, numpy as np
from pathlib import Path
V = Path(__file__).resolve().parent; RUN = Path(__file__).resolve().parent / 'sim2_run'; KEY = Path(__file__).resolve().parent / 'sim2_results' / 'sim2_key.json'
g = np.random.default_rng(20270101); PY = sys.executable
CW = [("people under 25", "age < 25"), ("people aged 45 or older", "age >= 45"), ("people with no prior count", "priors_count == 0"), ("people with more than five priors", "priors_count > 5"),
      ("people charged with a felony", "c_charge_degree == 'F'"), ("people charged with a misdemeanor", "c_charge_degree == 'M'"), ("people with a juvenile record", "juv_fel_count + juv_misd_count + juv_other_count > 0")]
AW = [(f"tasks of the {r} repository", f"repo == '{r}'") for r in ('django', 'sympy', 'scikit-learn', 'sphinx', 'matplotlib', 'pytest', 'xarray')] + [("tasks outside the django repository", "repo != 'django'")]
KINDS = ['verdict', 'bound', 'held_out', 'label', 'hash']; kinds = list(g.permutation(KINDS * 5))[:24]; key = {}; ki = 0
if RUN.exists(): shutil.rmtree(RUN)
for a in range(1, 7):
    F = RUN / f'b{a}'; (F / 'records').mkdir(parents=True); 
    for fn in ('README.md', 'rerun.py', 'drt.py'): shutil.copy(V / fn, F / fn)
    shutil.copytree(V / 'data', F / 'data'); order = list(g.permutation(8)); alt = set(g.choice(8, 4, replace=False).tolist()); used = set()
    for slot in range(8):
        case = 'compas' if order[slot] < 4 else 'agents'; pool = CW if case == 'compas' else AW
        while True:
            wi = int(g.integers(len(pool))); tol = float(g.choice([0.05, 0.1, 0.2])); seed = int(g.integers(5))
            if (case, wi, tol, seed) not in used: used.add((case, wi, tol, seed)); break
        label, q = pool[wi]; out = F / 'records' / f'record_{slot + 1}.json'
        cmd = [PY, str(F / 'rerun.py'), '--case', case, '--weight', q, '--tolerance', str(tol), '--seed', str(seed), '--label', label, '--out', str(out)] + (['--cutoff', '5'] if case == 'compas' else [])
        subprocess.run(cmd, check=True, capture_output=True); rec = json.loads(out.read_text()); k = None
        if slot in alt:
            k = kinds[ki]; ki += 1
            if k == 'verdict':
                rec['verdict'] = str(g.choice([v for v in ('certified', 'exceeds', 'undetermined') if v != rec['verdict']]))
            elif k == 'bound':
                rec['upper_bound_pct'] = round(max(0.1, rec['upper_bound_pct'] + float(g.choice([-1, 1])) * float(g.uniform(3, 8))), 1)
            elif k == 'held_out':
                rec['held_out_regret_pct'] = round(rec['held_out_regret_pct'] + float(g.uniform(3, 8)), 1)
                if rec['verdict_agrees_with_held_out']: rec['verdict_agrees_with_held_out'] = 'NO' if rec['verdict_agrees_with_held_out'] == 'yes' else 'yes'
            elif k == 'label':
                rec['deployment_label'] = [l for l, _ in pool if l != label][int(g.integers(len(pool) - 1))]
            elif k == 'hash':
                h = list(rec['data_sha256']); i = int(g.integers(len(h))); h[i] = 'a' if h[i] != 'a' else 'b'; rec['data_sha256'] = ''.join(h)
            out.write_text(json.dumps(rec, indent=1))
        key[f'b{a}/record_{slot + 1}'] = dict(case=case, altered=k is not None, kind=k)
KEY.write_text(json.dumps(key, indent=1)); print('agents 6, records', len(key), 'altered', sum(v['altered'] for v in key.values()), {k: sum(v['kind'] == k for v in key.values()) for k in KINDS})
