"""u125_ll144_rules.py -- second, rule-based pass over the same reports (fixed patterns, no reading),
then agreement with the full-read pass and a check that every quote is verbatim in the report.
Patterns are matched with all whitespace removed, so letter-spaced extractions are handled.
    python -I u125_ll144_rules.py
"""
import json, re, glob, collections
from pathlib import Path
H = Path(__file__).resolve().parent; sq = lambda s: re.sub(r'\s+', '', s).lower()
def has(t, pat): return bool(re.search(pat, t))
def rule(t0):
    t = sq(t0); hist = has(t, r'historicaldata(?!withsufficient|isnotsufficient|wasnotavailable)') and not has(t, r'lackofaccesstohistoricaldata'); test = has(t, r'testdata|testdataset|syntheticdata|simulateddata')
    m = re.search(r'datatype:(test|historical)', t)
    data = m.group(1) if m else 'both' if hist and test else 'historical' if hist else 'test' if test else 'unstated'
    pooled = has(t, r'multipleemployers|acrossemployers|multiplecustomers|acrosscustomers|multipleclients|acrossclients|aggregatedacross|allcustomers')
    pop = 'test' if data == 'test' else 'pooled' if pooled else 'unclear'
    r = dict(data=data, W1='yes' if data != 'unstated' else 'no', pop=pop, W2='yes' if pop != 'unclear' else 'no')
    r['T1'] = 'yes' if has(t, r'0\.8orhigherisconsideredacceptable|below0\.8,|4/5thsruletoevaluate|areabove0\.80|(?:exceed|above|below|meets?)the(?:0\.8|80%|four-fifths|4/5)') else 'no'
    r['V1'] = 'yes' if has(t, r'overallpass|opinion.{0,60}pass|no(?:evidenceof)?(?:adverse|disparate)impact(?!,whereas)|noevidenceofbias|passedthe|passesthe|didnotfind|doesnotexhibit|nosignificantbias') else 'no'
    r['V2'] = 'yes' if has(t, r'confidenceinterval|standarderror(?!forthemean\))|p-value|fisher|chi-?square|statisticallysignificant(?!biasaudit|disparate)') else 'no'
    r['C1'] = 'yes' if len(re.findall(r'\d[\d,]{1,}\s+\d[\d,]*\s+\d{1,3}(?:\.\d+)?%?\s+[01]\.\d{2}', t0)) + len(re.findall(r'(?m)^\D{0,60}\d[\d,]{1,}\D{0,3}0\.\d{2}\D{0,3}[01]\.\d{2}', t0)) >= 3 else 'no'
    r['C2'] = 'yes' if has(t, r'[\w.+-]+@[\w-]+\.[a-z]{2,}') else 'no'
    return r
full = {}
for f in sorted(glob.glob(str(H / 'pass_full_*.json'))):
    for o in json.load(open(f)): full[int(o['row'])] = o
R = {}; agree = collections.Counter(); n = collections.Counter(); dis = collections.defaultdict(list); badq = []
for i in sorted(full):
    t0 = (H / 'prose' / f'r{i:03d}.txt').read_text(); R[i] = rule(t0); T = sq(t0)
    for k in ('W1', 'W2', 'T1', 'V1', 'V2', 'C1', 'C2'):
        n[k] += 1
        if R[i][k] == full[i][k]: agree[k] += 1
        else: dis[k].append(i)
    for k, q in (full[i].get('quotes') or {}).items():
        if q and sq(q.replace('…', '').replace('...', ''))[:60] not in T: badq.append((i, k))
json.dump(R, open(H / 'pass_rules.json', 'w'), indent=1)
print('reports', len(full)); [print(k, f'{agree[k]}/{n[k]}', 'disagree:', dis[k]) for k in n]; print('quotes not verbatim:', badq)
