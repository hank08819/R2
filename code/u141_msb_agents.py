"""u141_msb_agents.py -- the coding-agent study repeated on a second benchmark (Multi-SWE-bench).

Protocol, written 2027-01-01 before the run.  Data: the published per-task results fetched by u138
(github.com/multi-swe-bench/experiments).  Candidates: every submission with results in all seven
languages (c, c++, go, java, javascript, rust, typescript).  A task is an error when the submission
did not resolve it.  Deployments, nine as on SWE-bench: each language alone, the languages weighted
equally, and all languages but the largest.  Shortlists: the 3, 6 and 12 candidates of lowest
benchmark risk, and all.  Two designs: (a) five random splits, within language, into a benchmark
half and a held-out half (seeds 0-4), verdict checked on the held-out half; (b) all tasks as the
benchmark, verdict checked against the full-table regret.  Tolerances 5, 10, 20 percent; DRT as in
u129.  Read-out: determinate verdicts and how many agree, per design, shortlist and tolerance.
Reported whatever the outcome.  Writes msb_agents.csv.
"""
import json, importlib.util, contextlib, io, numpy as np, pandas as pd
from pathlib import Path
HERE = Path(__file__).resolve().parent; R = HERE.parent / 'results' / 'universal'; D = HERE.parent / 'data' / 'leaderboards' / 'multiswebench'
s = importlib.util.spec_from_file_location('u77', HERE / 'u77_joint_cluster.py'); u77 = importlib.util.module_from_spec(s); s.loader.exec_module(u77)
ix = pd.read_csv(D / 'index.csv'); ix = ix[ix.status == 'ok']; LANG = sorted(ix.language.unique()); c = ix.groupby('submission').language.nunique(); subs = sorted(c[c == len(LANG)].index)
KEYS = ('submitted_ids', 'resolved', 'unresolved_ids', 'empty_error_patch_ids', 'incomplete_ids', 'completed_ids'); tasks = []; res = {s: set() for s in subs}
for lang in LANG:
    ids = set()
    for sb in subs:
        r = json.loads((D / lang / f'{sb}.results.json').read_text()); res[sb] |= {(lang, i) for i in r.get('resolved', [])}
        for k in KEYS: ids |= set(r.get(k, []))
    tasks += [(lang, i) for i in sorted(ids)]
lang = np.array([t[0] for t in tasks]); L = 1.0 - np.array([[float(t in res[sb]) for t in tasks] for sb in subs]); K, N = L.shape
cnt = pd.Series(lang).value_counts(); print('candidates', K, 'tasks', N, dict(cnt), 'best risk %.3f' % L.mean(1).min())
def weights(lg):
    W = {f'{l} alone': (lg == l).astype(float) for l in LANG}; eq = np.zeros(len(lg))
    for l in LANG: eq[lg == l] = 1.0 / max(1, (lg == l).sum())
    W['languages equally'] = eq; W[f'all but {cnt.index[0]}'] = (lg != cnt.index[0]).astype(float); return W
EPS = (0.05, 0.1, 0.2); rows = []
def run(bn, tu, seed, design, k):
    top = np.argsort(L[:, bn].mean(1), kind='stable')[:k]; Lb = L[np.ix_(top, bn)]; Lt = L[np.ix_(top, tu)]; f = int(np.argmin(Lb.mean(1))); risk = float(Lb[f].mean()); Wb, Wt = weights(lang[bn]), weights(lang[tu])
    for name in Wb:
        w, wt = Wb[name], Wt[name]; dep = (Lt * wt).sum(1) / wt.sum(); rr = float((dep[f] - dep.min()) / risk)
        with contextlib.redirect_stdout(io.StringIO()): out = u77.regret_test_joint(Lb, w / w.mean(), rng=np.random.default_rng(seed), eps=EPS)
        rows.append(dict(design=design, seed=seed, k=k, n_bench=len(bn), deployment=name, rr=rr, rr_ucb=out['rr_ucb_j'], **{f'c{int(100*e):02d}': out[f'cert_j_{e}'] for e in EPS}, **{f'x{int(100*e):02d}': out[f'exceed_j_{e}'] for e in EPS}))
for seed in range(5):
    g = np.random.default_rng(seed); pool, truth = [], []
    for l in LANG:
        j = g.permutation(np.where(lang == l)[0]); h = len(j) // 2; pool += list(j[:h]); truth += list(j[h:])
    for k in (3, 6, 12, K): run(np.array(pool), np.array(truth), seed, 'held-out', k)
allt = np.arange(N)
for k in (3, 6, 12, K): run(allt, allt, 0, 'whole', k)
d = pd.DataFrame(rows); d.to_csv(R / 'msb_agents.csv', index=False); json.dump(dict(K=K, N=N, per_language={k: int(v) for k, v in cnt.items()}), open(R / 'msb_agents_meta.json', 'w'))
for (des, k), g in d.groupby(['design', 'k'], sort=False):
    line = f"{des:9s} k {k:2d} cells {len(g):2d} |"
    for e, kk in zip(EPS, ('05', '10', '20')):
        c_ = g['c' + kk] == 1; x = g['x' + kk] == 1; ok = int((c_ & (g.rr <= e)).sum() + (x & (g.rr > e)).sum())
        line += f" {kk}: det {int((c_ | x).sum())} ({100 * (c_ | x).mean():.0f}%) cert {int(c_.sum())} exc {int(x.sum())} agree {ok} |"
    print(line)
