"""make_record.py -- the AIG-DT record for one published audit report.
usage: python3 -I make_record.py r003      (reads r003_entries.json, r003_tables.json, reports/r003.txt; writes record_r003.json)
r003_tables.json: [{"rows": [{"n": 2793, "rate": 0.87, "impact_ratio": 1.0}, ...]}, ...]  rate is a fraction in [0,1]; null where not printed.
Row rules: the reference row is the row of highest rate.  A row enters when n and the reference n appear in the report text,
rate / reference rate reproduces the printed impact ratio within 0.015, and each of the two rows has at least 5 selected and 5 not selected.
Uncertainty entry: exp(log(p/p0) +- 1.96 se), se^2 = (1-p)/(n p) + (1-p0)/(n0 p0); determinate when the interval is on one side of 0.8."""
import json, math, re, sys, hashlib
from pathlib import Path
H = Path(__file__).resolve().parent; r = sys.argv[1]; t = (H / 'reports' / f'{r}.txt').read_text(errors='ignore')
def printed(n):
    return any(re.search(r'(?<![\d.,])' + re.escape(s) + r'(?![\d])', t) for s in (str(int(n)), f'{int(n):,}'))
num = lambda x: x if isinstance(x, (int, float)) and not isinstance(x, bool) else None
comp, dropped = [], {}
for ti, tab in enumerate(json.loads((H / f'{r}_tables.json').read_text())):
    R = [(num(x.get('n')), num(x.get('rate')), num(x.get('impact_ratio'))) for x in tab.get('rows', [])]; R = [x for x in R if x[1] is not None and x[1] > 0]
    if len(R) < 2: continue
    ref = max(R, key=lambda x: x[1]); n0, p0 = ref[0], ref[1]
    for x in R:
        n, p, irp = x
        if x is ref or irp is None: continue
        why = None
        if n is None or n0 is None or n <= 0 or n0 <= 0 or not printed(n) or not printed(n0): why = 'no printed count'
        elif abs(p / p0 - irp) > 0.015: why = 'ratio not reproduced'
        elif min(n * p, n * (1 - p), n0 * p0, n0 * (1 - p0)) < 5: why = 'fewer than 5 in a cell'
        if why: dropped[why] = dropped.get(why, 0) + 1; continue
        se = math.sqrt((1 - p) / (n * p) + (1 - p0) / (n0 * p0)); lo, hi = p / p0 * math.exp(-1.96 * se), p / p0 * math.exp(1.96 * se)
        comp.append(dict(table=ti, n=int(n), n_ref=int(n0), ratio_printed=irp, interval=[round(lo, 3), round(hi, 3)], determinate=bool(lo > 0.8 or hi < 0.8)))
rec = dict(report=r, text_sha256=hashlib.sha256(t.encode()).hexdigest()[:16], entries=json.loads((H / f'{r}_entries.json').read_text()), threshold=0.8, level=0.95,
           usable_comparisons=len(comp), not_determinate=sum(not c['determinate'] for c in comp), dropped=dropped, comparisons=comp)
(H / f'record_{r}.json').write_text(json.dumps(rec, indent=1)); print(r, 'usable', len(comp), 'not determinate', rec['not_determinate'], 'dropped', dropped)
