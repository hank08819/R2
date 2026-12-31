"""u135_agent_spectrum.py -- rank, stable rank and data entropy of the coding-agent loss matrices.
D: losses centered across cases and across candidates, columns scaled by 1/sqrt(n) (the paper's Definition of data entropy).
Writes results/universal/agent_spectrum.csv."""
import numpy as np, pandas as pd, io, contextlib
from pathlib import Path
src = open('u131_agent_scale2.py').read(); body = src[src.index('"""', 10) + 3:]; ns = {'__file__': str(Path('u131_agent_scale2.py').resolve())}
with contextlib.redirect_stdout(io.StringIO()): exec(body[:body.index("EPS = (0.05, 0.1, 0.2); rows = []")], ns)
R = Path(ns['__file__']).parent.parent / 'results' / 'universal'; rows = []
def spec(Lm, name):
    D = Lm - Lm.mean(1, keepdims=True); D = D - D.mean(0, keepdims=True); D = D / np.sqrt(Lm.shape[1])
    s = np.linalg.svd(D, compute_uv=False); s = s[s > 1e-10 * s[0]]; p = s / s.sum(); h = float(-(p * np.log2(p)).sum()); sr = float((s ** 2).sum() / s[0] ** 2)
    rows.append(dict(matrix=name, K=Lm.shape[0], n=Lm.shape[1], q=len(s), stable_rank=sr, inv_p1=float(1 / p[0]), eff=2 ** h, rms_ratio=float(np.sqrt(sr / len(s)))))
L = ns['L']; spec(L, 'full24'); spec(L[:, ns['isver']], 'ver24')
S = ns['ver'].pivot_table(index='model', columns='task', values='score', aggfunc='first').dropna(axis=0); spec(1.0 - S.values, 'ver173')
d = pd.DataFrame(rows); d.to_csv(R / 'agent_spectrum.csv', index=False); print(d.round(3).to_string(index=False))
