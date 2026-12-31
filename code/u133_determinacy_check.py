"""u133_determinacy_check.py -- numerical attack on the draft determinacy proposition (not in the paper).

Written 2026-12-31 before any output was seen.  Three parts.
A. Sufficiency.  Random problems (K candidates, 0/1 losses, a finite population of 200,000 cases as the
   truth, n cases drawn from it).  On every draw where the joint band holds and
   2*lam*(max_g se_fg + eps*se_m) < |eps*m_f - max(0, max_g theta_fg)|, the verdict must be the correct
   determinate one.  Also the bounds se_fg <= 2*sqrt(1+kappa_hat^2)/sqrt(n-1), se_m <= 1/sqrt(n-1).
   Read-out: number of draws where the condition holds, number of violations (expected 0).
B. Necessity.  The two-point problem of the proof (weight 1+kappa^2 on a share 1/(1+kappa^2) of cases).
   Read-out: the DRT's determinate rate under P0 against the bound 2*gamma + 2*delta*sqrt(n/(eps*(1+kappa^2))).
C. Spectrum.  For the coding-agent loss matrices: rank q, stable rank, sum(sigma)/sigma_1, 2^h(D).
Reported whatever the outcome.
"""
import numpy as np, sys, io, contextlib
ALPHA, NBOOT = 0.05, 400
def parts(L, w, rng):
    K, n = L.shape; r = w / w.mean(); m_hat = L.mean(1); f = int(np.argmin(m_hat))
    I, J = np.where(~np.eye(K, dtype=bool)); D = L[I] - L[J]; theta = (D * r).mean(1)
    Psi = np.vstack([r * (D - theta[:, None]), -(L - m_hat[:, None])])
    se = np.sqrt((Psi ** 2).sum(1) * n / (n - 1)) / n; flat = se <= 1e-12; se = np.where(flat, 0.0, se)
    Zb = (rng.standard_normal((NBOOT, n)) @ Psi.T) / n / np.where(flat, 1.0, se); Zb[:, flat] = 0.0
    c = float(np.quantile(np.abs(Zb).max(1), 1 - ALPHA)); P = len(I)
    return dict(f=f, I=I, J=J, theta=theta, se_t=se[:P], m=m_hat, se_m=se[P:], c=c, kap2=float((r ** 2).mean() - 1))
def verdict(p, eps):
    row = p['I'] == p['f']; f = p['f']; up = p['theta'][row] + p['c'] * p['se_t'][row]; lo = p['theta'][row] - p['c'] * p['se_t'][row]
    den = p['m'][f] - p['c'] * p['se_m'][f]
    if den > 0 and max(0.0, up.max()) / den <= eps: return 'cert'
    if lo.max() > eps * (p['m'][f] + p['c'] * p['se_m'][f]): return 'exc'
    return 'und'
rng = np.random.default_rng(0)
# ---- A
tot = cond = viol = bandok = sebad = 0
for prob in range(40):
    K = int(rng.choice([2, 4, 8])); N = 200_000; n = int(rng.choice([300, 1000, 3000, 10000]))
    z = rng.standard_normal(N); base = rng.uniform(0.1, 0.4, K); slope = rng.normal(0, 0.6, K)
    pr = np.clip(base[:, None] * np.exp(slope[:, None] * z[None, :] * 0.5), 0.01, 0.95); Lp = (rng.random((K, N)) < pr).astype(float)
    kind = prob % 2
    wp = (z > rng.normal(0.5, 0.7)).astype(float) + 1e-9 if kind == 0 else np.exp(rng.uniform(0.2, 1.0) * z)
    rp = wp / wp.mean(); mp = Lp.mean(1)
    for rep in range(25):
        idx = rng.integers(0, N, n); L = Lp[:, idx]; w = wp[idx]
        if w.sum() < 1e-6: continue
        p = parts(L, w, rng); f = p['f']; row = p['I'] == f; tot += 1
        th_true = ((Lp[p['I']] - Lp[p['J']]) * rp).mean(1)
        band = bool(np.all(np.abs(p['theta'] - th_true) <= p['c'] * p['se_t'] + 1e-12) and np.all(np.abs(p['m'] - mp) <= p['c'] * p['se_m'] + 1e-12)); bandok += band
        if np.any(p['se_t'] > 2 * np.sqrt(1 + p['kap2']) / np.sqrt(n - 1) + 1e-12) or np.any(p['se_m'] > 1 / np.sqrt(n - 1) + 1e-12): sebad += 1
        for eps in (0.05, 0.1, 0.2, 0.5):
            Delta = eps * mp[f] - max(0.0, th_true[row].max())
            if band and 2 * p['c'] * (p['se_t'][row].max() + eps * p['se_m'][f]) < abs(Delta):
                cond += 1; v = verdict(p, eps)
                if v != ('cert' if Delta > 0 else 'exc'): viol += 1
print(f"A: draws {tot}, band held {bandok}, condition held {cond}, violations {viol}, se-bound violations {sebad}")
# ---- B
eps, gam = 0.10, ALPHA
print("B: kappa2  n    delta  DRT determinate rate under P0   bound 2g+2d*sqrt(n/(eps(1+k2)))   wrong(exc) rate")
for kap2 in (1.0, 4.0):
    pi = 1 / (1 + kap2)
    for n in (500, 2000, 8000, 32000):
        for delta in (0.02, 0.05):
            p0 = eps - delta; det = wrong = 0; R = 300
            for rep in range(R):
                A = rng.random(n) < pi; B = rng.random(n) < p0
                L = np.vstack([np.full(n, 0.5), np.where(A, (1 - B) / 2, 1.0)]); w = A.astype(float)
                if w.sum() == 0: continue
                v = verdict(parts(L, w, rng), eps); det += v != 'und'; wrong += v == 'exc'
            b = 2 * gam + 2 * delta * np.sqrt(n / (eps * (1 + kap2)))
            print(f"   {kap2:4.1f} {n:6d} {delta:5.2f}   {det / R:5.3f}   {min(b, 1):5.3f}   {wrong / R:5.3f}   {'OK' if det / R <= b + 0.03 else 'ABOVE BOUND'}")
# ---- C
src = open('u131_agent_scale2.py').read(); body = src[src.index('"""', 10) + 3:]; ns = {'__file__': 'u131_agent_scale2.py'}
with contextlib.redirect_stdout(io.StringIO()): exec(body[:body.index("EPS = (0.05, 0.1, 0.2); rows = []")], ns)
def spec(Lm, name):
    D = Lm - Lm.mean(1, keepdims=True); D = D - D.mean(0, keepdims=True); D = D / np.sqrt(Lm.shape[1])
    s = np.linalg.svd(D, compute_uv=False); s = s[s > 1e-10 * s[0]]; p = s / s.sum(); h = float(-(p * np.log2(p)).sum())
    print(f"C: {name:28s} K {Lm.shape[0]:3d} n {Lm.shape[1]:4d} | rank q {len(s):3d} | stable rank {float((s**2).sum()/s[0]**2):5.2f} | sum/s1 {float(s.sum()/s[0]):6.2f} | 2^h {2**h:6.2f} | sqrt(sr/q) {np.sqrt((s**2).sum()/s[0]**2/len(s)):.3f} | sqrt(2^h/q) {np.sqrt(2**h/len(s)):.3f}")
L = ns['L']; spec(L, '24 agents, 2,294 tasks'); spec(L[:, ns['isver']], '24 agents, Verified 500')
S = ns['ver'].pivot_table(index='model', columns='task', values='score', aggfunc='first').dropna(axis=0); spec(1.0 - S.values, '173 agents, Verified 500')
