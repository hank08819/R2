"""u144_msb_external_weight.py -- a deployment weight set by a third party (Area Chair, R4).

Protocol, written 2027-01-01 before the run.  Benchmark and candidates: those of u141 (Multi-SWE-bench,
every submission with results in all seven languages).  The benchmark counts every task once, so a
language counts by its number of tasks.  Deployment weight: the share of developers who report using
each language in the Stack Overflow Developer Survey 2024 (survey.stackoverflow.co/2024/technology,
section "Programming, scripting, and markup languages"), a source outside this paper and outside the
benchmark.  The survey prints three respondent groups; all three are run and all three are reported:
  all respondents (60,171 responses), professional developers (45,566), learning to code (6,651).
A task's weight is its language's share divided by the number of benchmark tasks in that language.
Designs, shortlists (3, 6, 12, all), tolerances (5, 10, 20 percent) and the test are those of u141:
five splits with a held-out half, and all tasks with no split.  Read-out per group: the reweighted
winner's rank change is not read; only determinate verdicts and how many agree with the held-out
half or the full table.  Writes msb_external_weight.csv.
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
SHARE = {'all respondents': dict(javascript=62.3, typescript=38.5, java=30.3, **{'c++': 23.0}, c=20.3, go=13.5, rust=12.6),
         'professional developers': dict(javascript=64.6, typescript=43.4, java=30.0, **{'c++': 20.3}, c=16.9, go=14.4, rust=11.7),
         'learning to code': dict(javascript=60.4, typescript=26.1, java=39.5, **{'c++': 39.3}, c=38.0, go=9.8, rust=18.5)}
assert all(set(v) == set(LANG) for v in SHARE.values()), LANG
def weights(lg):
    W = {}
    for name, sh in SHARE.items():
        w = np.zeros(len(lg))
        for l in LANG: w[lg == l] = sh[l] / max(1, (lg == l).sum())
        W[name] = w
    return W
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
d = pd.DataFrame(rows); d.to_csv(R / 'msb_external_weight.csv', index=False)
for (des, k), g in d.groupby(['design', 'k'], sort=False):
    line = f"{des:9s} k {k:2d} cells {len(g):2d} |"
    for e, kk in zip(EPS, ('05', '10', '20')):
        c_ = g['c' + kk] == 1; x = g['x' + kk] == 1; ok = int((c_ & (g.rr <= e)).sum() + (x & (g.rr > e)).sum())
        line += f" {kk}: det {int((c_ | x).sum())} ({100 * (c_ | x).mean():.0f}%) cert {int(c_.sum())} exc {int(x.sum())} agree {ok} |"
    print(line)

ok_all = 0; det_all = 0
for e, kk in zip(EPS, ('05', '10', '20')):
    c_ = d['c' + kk] == 1; x = d['x' + kk] == 1; det_all += int((c_ | x).sum()); ok_all += int((c_ & (d.rr <= e)).sum() + (x & (d.rr > e)).sum())
print('all cells', len(d) * 3, 'determinate', det_all, 'agree', ok_all)
h = d[d.design == 'held-out']
for k in (3, K): print('held-out k', k, [round(100 * float(((h[h.k == k]['c' + kk] + h[h.k == k]['x' + kk]) > 0).mean())) for kk in ('05', '10', '20')])
w_ = d[d.design == 'whole']; print(w_[['k', 'deployment', 'rr', 'rr_ucb', 'c05', 'c10', 'c20', 'x05', 'x10', 'x20']].round(3).to_string(index=False))
