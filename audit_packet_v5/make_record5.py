"""make_record5.py -- the AIG-DT record for one premarket summary.
usage: python3 -I make_record5.py s001   (reads s001_entries.json, s001_endpoints.json, summaries/s001.txt; writes record_s001.json)
s001_entries.json: {"P1": "yes|no", "A1": "yes|no", "D1": "yes|no", "U1": "yes|no", "C1": "yes|no"}
s001_endpoints.json: [{"n": 412, "proportion": 0.913, "criterion": 0.80, "interval_printed": [0.88, 0.94]}, ...]
  proportion and criterion are fractions in [0,1] (a printed percentage is divided by 100); criterion and interval_printed are null where not printed.
n is the denominator of that proportion; use null where the summary prints a proportion without its denominator (the endpoint is then counted as reported without a count).
Uncertainty entry: 95 percent Wilson interval from n and the proportion.  Usable: n >= 10, n appears in the text, proportion in [0,1].
With a criterion, an endpoint is determinate when the interval lies on one side of it."""
import json, math, re, sys, hashlib
from pathlib import Path
H = Path(__file__).resolve().parent; r = sys.argv[1]; t = (H / 'summaries' / f'{r}.txt').read_text(errors='ignore')
printed = lambda n: any(re.search(r'(?<![\d.,])' + re.escape(s) + r'(?![\d])', t) for s in (str(int(n)), f'{int(n):,}'))
num = lambda x: x if isinstance(x, (int, float)) and not isinstance(x, bool) else None
ends, dropped, nocount, nocount_ci = [], {}, 0, 0
for e in json.loads((H / f'{r}_endpoints.json').read_text()):
    n, p, c = num(e.get('n')), num(e.get('proportion')), num(e.get('criterion'))
    why = None
    if n is None and p is not None: nocount += 1; nocount_ci += bool(e.get('interval_printed')); continue
    if n is None or p is None or n < 10 or not 0 <= p <= 1: why = 'no count or proportion'
    elif not printed(n): why = 'count not in text'
    if why: dropped[why] = dropped.get(why, 0) + 1; continue
    z = 1.96; d = 1 + z * z / n; m = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d; lo, hi = m - h, m + h
    x = dict(n=int(n), proportion=round(p, 3), criterion=c, interval=[round(lo, 3), round(hi, 3)], interval_printed=e.get('interval_printed'))
    if c is not None: x['determinate'] = bool(lo > c or hi < c)
    ends.append(x)
wc = [x for x in ends if x['criterion'] is not None]
rec = dict(summary=r, text_sha256=hashlib.sha256(t.encode()).hexdigest()[:16], entries=json.loads((H / f'{r}_entries.json').read_text()), level=0.95, usable_endpoints=len(ends),
           with_criterion=len(wc), not_determinate=sum(not x['determinate'] for x in wc), reported_without_count=nocount, of_which_interval_printed=nocount_ci, dropped=dropped, endpoints=ends)
(H / f'record_{r}.json').write_text(json.dumps(rec, indent=1)); print(r, 'usable', len(ends), 'with criterion', len(wc), 'not determinate', rec['not_determinate'], 'dropped', dropped)
