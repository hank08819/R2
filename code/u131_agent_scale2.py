"""u131_agent_scale2.py -- two follow-ups to u129 on coding agents.

Protocol, written 2026-12-31 before the script was run (post-review).  The u129 outcome had been
seen (determinate share 4/18/49 percent at 5 percent tolerance for 250/500/about 1,144 tasks).
(a) Whole split as the benchmark.  The same 24 agents and the same nine deployments with all 2,294
    tasks as the benchmark.  No task is held out, so a verdict is checked against the regret
    computed from the full table under the same weight, as on the leaderboards.  One run, seed 0.
(b) Number of candidates.  On the 500 Verified tasks, the same nine deployments, once with all 173
    agents of the Verified board and once with the 24 agents of u129.  This asks whether the number
    of candidates, rather than the number of tasks, drives the verdict rate.  Seed 0.
Tolerances 5, 10 and 20 percent.  Read-out: determinate verdicts out of nine per row and
tolerance; for (a) also how many agree with the full-table regret.  Reported whatever the outcome.
Writes results/universal/agent_scale2.csv.
"""
import json, glob, importlib.util, contextlib, io, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; R = HERE.parent / 'results' / 'universal'; D = HERE.parent / 'data' / 'leaderboards' / 'swebench'
s = importlib.util.spec_from_file_location('u77', HERE / 'u77_joint_cluster.py'); u77 = importlib.util.module_from_spec(s); s.loader.exec_module(u77)
MAP = {'20241103_OpenHands-CodeAct-2.1-sonnet-20241022': '20241029_OpenHands-CodeAct-2.1-sonnet-20241022',
       '20241121_autocoderover-v2.0-claude-3-5-sonnet-20241022': '20241108_autocoderover-v2.0-claude-3-5-sonnet-20241022',
       '20250131_amazon-q-developer-agent-20241202-dev': '20241202_amazon-q-developer-agent-20241202-dev',
       '20250227_sweagent-claude-3-7-20250219': '20250225_sweagent_claude-3-7-sonnet',
       '20250522_amazon-q-developer-agent-20250405-dev': '20250405_amazon-q-developer-agent-20250405-dev',
       '20250605_atlassian-rovo-dev': '20250902_atlassian-rovo-dev',
       '20251027_salesforce_SAGE': '20251021_SalesforceAIResearch_SAGE_bash_only',
       '20251219_sonar-foundation-agent_claude-opus-4-5': '20251205_sonar-foundation-agent_claude-opus-4-5'}
meta = pd.read_csv(D / 'task_repo.csv').to_dict('records')  # instance_id, repo of the 2,294 tasks of the SWE-bench test split
repo_of = {r['instance_id']: r['repo'].split('/')[1] for r in meta}; ids = sorted(repo_of)
ver = pd.read_csv(D / 'raw.csv'); ver['folder'] = ver.model.str.extract(r'\[(.+)\]$')[0]; ver_ids = set(ver.task.unique())
subs = [s for s in open(D / 'full' / 'subs.txt').read().split() if MAP.get(s, s) in set(ver.folder)]
L = 1.0 - np.array([[float(i in res) for i in ids] for res in (set(json.load(open(D / 'full' / f'{s}.results.json')).get('resolved', [])) for s in sorted(subs, key=lambda s: MAP.get(s, s)))])
repo = np.array([repo_of[i] for i in ids]); isver = np.array([i in ver_ids for i in ids]); K, N = L.shape
cnt = pd.Series(repo).value_counts(); big = sorted(cnt[cnt >= 100].index); print('agents', K, 'tasks', N, 'verified', int(isver.sum()), 'repos >=100:', {r: int(cnt[r]) for r in big})
def weights(rp):
    W = {f'{r} alone': (rp == r).astype(float) for r in big}
    eq = np.zeros(len(rp)); present = [r for r in cnt.index if (rp == r).any()]
    for r in present: eq[rp == r] = 1.0 / (rp == r).sum()
    W['repositories equally'] = eq; W['all but django'] = (rp != 'django').astype(float); return W
EPS = (0.05, 0.1, 0.2); rows = []
def run(Lm, rp, label):
    f = int(np.argmin(Lm.mean(1))); risk = float(Lm[f].mean())
    cnt_l = pd.Series(rp).value_counts(); W = {f'{r} alone': (rp == r).astype(float) for r in big}
    eq = np.zeros(len(rp))
    for r in cnt_l.index: eq[rp == r] = 1.0 / (rp == r).sum()
    W['repositories equally'] = eq; W['all but django'] = (rp != 'django').astype(float)
    for name, w0 in W.items():
        w = w0 / w0.mean(); dep = (Lm * w0).sum(1) / w0.sum(); rr = float((dep[f] - dep.min()) / risk)
        with contextlib.redirect_stdout(io.StringIO()): out = u77.regret_test_joint(Lm, w, rng=np.random.default_rng(0), eps=EPS)
        rows.append(dict(row=label, K=Lm.shape[0], n_bench=Lm.shape[1], deployment=name, rr_table=rr, rr_ucb=out['rr_ucb_j'],
                         **{f'c{int(100*e):02d}': out[f'cert_j_{e}'] for e in EPS}, **{f'x{int(100*e):02d}': out[f'exceed_j_{e}'] for e in EPS}))
run(L, repo, 'a: 24 agents, 2,294 tasks')
run(L[:, isver], repo[isver], 'b: 24 agents, Verified 500')
S = ver.pivot_table(index='model', columns='task', values='score', aggfunc='first').dropna(axis=0); vt = list(S.columns)
run(1.0 - S.values, np.array([repo_of[t] for t in vt]), 'b: 173 agents, Verified 500')
d = pd.DataFrame(rows); d.to_csv(R / 'agent_scale2.csv', index=False)
for lab, g in d.groupby('row', sort=False):
    line = f"{lab:30s} K {int(g.K.iloc[0]):3d} n {int(g.n_bench.iloc[0]):4d} |"
    for e, k in zip(EPS, ('05', '10', '20')):
        c = g['c' + k] == 1; x = g['x' + k] == 1; ok = int((c & (g.rr_table <= e)).sum() + (x & (g.rr_table > e)).sum())
        line += f" eps {k}: det {int((c | x).sum())}/9 cert {int(c.sum())} exc {int(x.sum())} agree {ok} |"
    print(line)
