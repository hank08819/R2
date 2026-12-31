"""u129_agent_scale.py -- does step 2 answer for coding agents once the benchmark is larger?

Protocol, written 2026-12-31 before the script was run (post-review, not pre-registered; no pilot).
Purpose: reviewer comment PVp6-W2a: step 2 returns no verdict in all 16 SWE-bench scenarios.  On
Verified the benchmark has 500 tasks.  This script asks what step 2 returns for the same kind of
deployment when the benchmark is the size of the full SWE-bench test split.
Data: the 24 agents of u100 that have per-task results on the full split (2,294 tasks; 500 of them
are Verified).  Loss: 1 - resolved.  Nothing from u100's verdicts is reused.
Split per seed (0..4): the 2,294 tasks are split at random within repository into a benchmark pool
and a truth half.  Benchmarks of 250, 500 and all pool tasks (about 1,147) are nested random subsets
of the pool, drawn within repository.
Deployments, fixed by rule: each repository with at least 100 tasks in the full split, alone; the
repositories weighted equally; all repositories but django.  Tolerances 5, 10 and 20 percent.
Test: u77.regret_test_joint on the benchmark with the stated weight, as everywhere else.
Truth: the winner's regret under the same weight on the truth half.
Reference row: the Verified benchmark (500 tasks) with truth on the 1,794 other tasks, same 24 agents,
same deployments, so that benchmark size is not confounded with the number of candidates.
Read-out, fixed here: by benchmark size and tolerance, the share of deployments with a determinate
verdict, the counts certified and exceeds, and how many determinate verdicts agree with the truth
half (certified and regret <= tolerance, or exceeds and regret > tolerance).  One run.
Reported whatever the outcome.  Writes results/universal/agent_scale.csv.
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
def run(bn, tu, seed, label):
    Lb, Lt = L[:, bn], L[:, tu]; f = int(np.argmin(Lb.mean(1))); risk = float(Lb[f].mean()); Wb, Wt = weights(repo[bn]), weights(repo[tu])
    for name in Wb:
        w = Wb[name]; wt = Wt[name]
        if w.sum() == 0 or wt.sum() == 0: continue
        w = w / w.mean(); dep = (Lt * wt).sum(1) / wt.sum(); rr = float((dep[f] - dep.min()) / risk)
        with contextlib.redirect_stdout(io.StringIO()): out = u77.regret_test_joint(Lb, w, rng=np.random.default_rng(seed), eps=EPS)
        rows.append(dict(seed=seed, benchmark=label, n_bench=len(bn), deployment=name, n_weighted=int((Wb[name] > 0).sum()), winner=f, risk=risk, rr=rr, rr_ucb=out['rr_ucb_j'],
                         **{f'c{int(100*e):02d}': out[f'cert_j_{e}'] for e in EPS}, **{f'x{int(100*e):02d}': out[f'exceed_j_{e}'] for e in EPS}))
for seed in range(5):
    g = np.random.default_rng(seed); pool, truth = [], []
    for r in cnt.index:
        j = g.permutation(np.where(repo == r)[0]); h = len(j) // 2; pool += list(j[:h]); truth += list(j[h:])
    pool = np.array(pool); truth = np.array(truth); order = np.concatenate([g.permutation(pool[repo[pool] == r]) for r in cnt.index])
    for n in (250, 500, len(pool)):
        keep = np.concatenate([order[repo[order] == r][: max(1, int(round(n * (repo[pool] == r).sum() / len(pool))))] for r in cnt.index]) if n < len(pool) else pool
        run(keep, truth, seed, {250: '250', 500: '500'}.get(n, 'all pool'))
run(np.where(isver)[0], np.where(~isver)[0], 0, 'Verified (reference)')
pd.DataFrame(rows).to_csv(R / 'agent_scale.csv', index=False); print('AGENT_SCALE_DONE', len(rows))
