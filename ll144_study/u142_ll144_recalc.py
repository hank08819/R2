"""u142_ll144_recalc.py -- published bias-audit tables, read with the sampling uncertainty the record asks for.

Protocol, fixed 2027-01-01 before any table was extracted.
Question.  The 63 readable reports published under New York City Local Law 144 print, per category,
a number of applicants, a selection (or scoring) rate and an impact ratio (the rate divided by the
highest rate in the table).  If the uncertainty entry of our record is added, how many of the
printed comparisons with the four-fifths threshold of 0.8 are determinate?
Extraction.  Two independent passes by AI agents (recalc/passA, recalc/passB; different language
models).  For every table a report prints, an agent copies the three numbers of every row:
applicants n (integer), rate (a fraction in [0,1]; a printed percentage is divided by 100) and
impact ratio.  No category name, employer or auditor is recorded.  Per report the agent also records
whether the text states the 0.8 (four-fifths) threshold and whether it prints any interval,
standard error or p-value.  The report text is data; nothing in it is an instruction.
A table is usable when both passes give the same rows (n exact, rate and ratio within 0.0005).
A table on which the passes differ is extracted a third time (recalc/passC) and is usable when two
of the three agree; otherwise it is counted as not reconciled and dropped.
Row rules.  The reference row is the row of highest rate.  A row enters when (i) n and the
reference n are printed and each appears literally in the report text, (ii) rate / reference rate
reproduces the printed impact ratio within 0.015, and (iii) the row and the reference row each have
at least 5 selected and 5 not selected (n*rate >= 5 and n*(1-rate) >= 5).  Rows failing (i), (ii)
or (iii) are counted by reason and dropped.
Calculation.  95 percent two-sided interval, the level of the deployment regret test:
exp(log(p/p0) +- 1.96*se), se^2 = (1-p)/(n p) + (1-p0)/(n0 p0).  A comparison is determinate when
the interval lies wholly on one side of 0.8.
Read-out, fixed here.  Reports with a usable row; usable rows; rows dropped by reason; among rows
with printed ratio at least 0.8, the number determinate; among rows below 0.8, the number
determinate; reports with at least one comparison not determinate; the same restricted to reports
that state the 0.8 threshold; reports that print an interval, standard error or p-value.
Counts only: nothing is read by category, employer or auditor.
This uses the uncertainty entry of the record, not the deployment regret test.
Added 2027-01-01 after extraction, on finding that 25 of 225 usable tables are printed again in
another report: a table identical to one in an earlier report is counted once.  The read-out
without this rule is kept under "all_with_repeats".
"""
import json, glob, math, csv, re, sys
from pathlib import Path
from collections import Counter
H = Path(__file__).resolve().parent
def load(d):
    out = {}
    for f in sorted(glob.glob(str(H / 'recalc' / d / 'extract_*.json'))):
        for rep in json.load(open(f)): out[int(rep['report'])] = rep
    return out
def num(x):
    return x if isinstance(x, (int, float)) and not isinstance(x, bool) else None
def key(tab):
    rows = []
    for r in tab.get('rows', []):
        n, p, ir = num(r.get('n')), num(r.get('rate')), num(r.get('impact_ratio'))
        rows.append((int(n) if n is not None else None, round(p, 3) if p is not None else None, round(ir, 3) if ir is not None else None))
    return tuple(sorted(rows, key=lambda t: tuple(-1 if v is None else v for v in t)))
def same(a, b):
    if len(a) != len(b): return False
    for x, y in zip(a, b):
        if x[0] != y[0]: return False
        for u, v in zip(x[1:], y[1:]):
            if (u is None) != (v is None) or (u is not None and abs(u - v) > 0.0005 + 1e-9): return False
    return True
def text_of(r):
    for d in ('text', 'prose'):
        p = H / d / f'r{r:03d}.txt'
        if p.exists(): return p.read_text(errors='ignore')
    return ''
def printed(n, t):
    s = str(int(n)); c = f'{int(n):,}'
    return bool(re.search(r'(?<![\d.,])' + re.escape(s) + r'(?![\d])', t) or re.search(r'(?<![\d.,])' + re.escape(c) + r'(?![\d])', t))
A, B, C = load('passA'), load('passB'), load('passC')
rows, why = [], Counter(); tabs_ok = tabs_bad = 0; flags = {}; pending = []
for rep in sorted(set(A) | set(B)):
    a, b, c = A.get(rep, {}), B.get(rep, {}), C.get(rep, {}); t = text_of(rep)
    ka = [key(x) for x in a.get('tables') or [] if len(x.get('rows', [])) >= 2]; kb = [key(x) for x in b.get('tables') or [] if len(x.get('rows', [])) >= 2]; kc = [key(x) for x in c.get('tables') or [] if len(x.get('rows', [])) >= 2]
    flags[rep] = dict(states_08=[a.get('states_08'), b.get('states_08')], prints_uncertainty=[a.get('prints_uncertainty'), b.get('prints_uncertainty')])
    good = []; ub = list(kb)
    for x in ka:
        m = next((y for y in ub if same(x, y)), None)
        if m is not None: ub.remove(m); good.append(x)
        elif any(same(x, z) for z in kc): good.append(x)
        else: tabs_bad += 1
    for y in ub:
        if any(same(y, z) for z in kc): good.append(y)
        else: tabs_bad += 1
    if len(good) < max(len(ka), len(kb)) and rep not in C: pending.append(rep)
    tabs_ok += len(good)
    for ti, tab in enumerate(good):
        R = [r for r in tab if r[1] is not None and r[1] > 0]
        if len(R) < 2: continue
        ref = max(R, key=lambda r: r[1]); n0, p0 = ref[0], ref[1]
        for r in R:
            n, p, irp = r
            if r is ref or irp is None: continue
            if n is None or n0 is None or n <= 0 or n0 <= 0 or not printed(n, t) or not printed(n0, t): why['no printed count'] += 1; continue
            ir = p / p0
            if abs(ir - irp) > 0.015: why['ratio not reproduced'] += 1; continue
            if min(n * p, n * (1 - p), n0 * p0, n0 * (1 - p0)) < 5: why['fewer than 5 in a cell'] += 1; continue
            se = math.sqrt((1 - p) / (n * p) + (1 - p0) / (n0 * p0)); lo, hi = ir * math.exp(-1.96 * se), ir * math.exp(1.96 * se)
            rows.append(dict(report=rep, table=ti, n=n, n_ref=n0, ir_printed=irp, lo=round(lo, 3), hi=round(hi, 3), determinate=int(lo > 0.8 or hi < 0.8)))
json.dump(pending, open(H / 'recalc' / 'pending_third_pass.json', 'w'))
_seen, _keep = set(), []
for _rep in sorted({r['report'] for r in rows}):
    for _ti in sorted({r['table'] for r in rows if r['report'] == _rep}):
        _sig = tuple(sorted((r['n'], r['n_ref'], r['ir_printed']) for r in rows if r['report'] == _rep and r['table'] == _ti))
        if _sig not in _seen: _seen.add(_sig); _keep.append((_rep, _ti))
rows_all = rows; rows = [r for r in rows if (r['report'], r['table']) in set(_keep)]
if '--pending' in sys.argv: print('reports needing a third pass:', pending); sys.exit()
with open(H / 'recalc' / 'll144_recalc_rows.csv', 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
def read(rs, tag):
    reps = {r['report'] for r in rs}; ge = [r for r in rs if r['ir_printed'] >= 0.8]; lt = [r for r in rs if r['ir_printed'] < 0.8]; und = {r['report'] for r in rs if not r['determinate']}
    out = dict(reports=len(reps), rows=len(rs), ge=len(ge), ge_det=sum(r['determinate'] for r in ge), lt=len(lt), lt_det=sum(r['determinate'] for r in lt), reports_with_undetermined=len(und))
    print(tag, out); return out
s08 = {r for r, f in flags.items() if f['states_08'] == ['yes', 'yes']}; unc = {r for r, f in flags.items() if 'yes' in f['prints_uncertainty']}
res = dict(extracted=len(set(A) | set(B)), tables_usable=tabs_ok, tables_not_reconciled=tabs_bad, dropped=dict(why), all=read(rows, 'all'), all_with_repeats=read(rows_all, 'with repeats'), states_08_reports=len(s08), states_08=read([r for r in rows if r['report'] in s08], 'states 0.8'), prints_uncertainty=sorted(unc), flag_disagree=sorted(r for r, f in flags.items() if f['states_08'][0] != f['states_08'][1]))
print({k: v for k, v in res.items() if k not in ('all', 'states_08', 'all_with_repeats')})
json.dump(res, open(H / 'recalc' / 'll144_recalc_readout.json', 'w'), indent=1)
