"""u154_sim5_readout.py -- read-out of the simulated audit on premarket summaries, as fixed in SIM5_PROTOCOL.md."""
import json, sys
from pathlib import Path
from collections import Counter, defaultdict
V = Path(__file__).resolve().parent; RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else V / 'sim5_results'; OUT = V
E = ('P1', 'A1', 'D1', 'U1', 'C1'); LAB = ('ALL_DETERMINATE', 'NOT_DETERMINATE', 'NO_CRITERION', 'NO_USABLE_ENDPOINT')
def val(e, k):
    v = e.get(k); v = v.get('code', v.get('value')) if isinstance(v, dict) else v; v = ('yes' if v else 'no') if isinstance(v, bool) else v
    return str(v).strip().lower()
def want(r): return 'NO_USABLE_ENDPOINT' if r['usable_endpoints'] == 0 else 'NO_CRITERION' if r['with_criterion'] == 0 else 'NOT_DETERMINATE' if r['not_determinate'] else 'ALL_DETERMINATE'
def one(batch):
    T = Counter(); by = defaultdict(list)
    for a in sorted((RUN / batch).glob('a*')):
        con = {}
        if (a / 'conclusions.json').exists(): con = {str(c.get('summary')): str(c.get('conclusion')).strip().upper() for c in json.loads((a / 'conclusions.json').read_text())}
        for p in sorted(a.glob('record_s*.json')):
            s = p.stem[7:]; T['audits'] += 1; f = a / f'record_{s}.json'
            if not f.exists() or s not in con: T['incomplete'] += 1; continue
            r = json.loads(f.read_text()); T['completed'] += 1; T['conclusion_follows_record'] += con[s] == want(r); by[s].append(r)
            for e in E: T['yes_' + e] += val(r['entries'], e) == 'yes'
    pairs = {s: v for s, v in by.items() if len(v) == 2}; T['summaries'] = len(by); T['summaries_two_audits'] = len(pairs)
    key = lambda r: sorted((x['n'], x['proportion'], -1 if x['criterion'] is None else round(x['criterion'], 3)) for x in r['endpoints'])
    for s, (a, b) in pairs.items():
        T['same_endpoints'] += key(a) == key(b); T['same_conclusion'] += want(a) == want(b)
        for e in E: T['entry_pairs'] += 1; T['entry_pairs_agree'] += val(a['entries'], e) == val(b['entries'], e)
        if want(a) == want(b): T['both_' + want(a)] += 1
        T['usable_endpoints'] += a['usable_endpoints']; T['with_criterion'] += a['with_criterion']; T['not_determinate_endpoints'] += a['not_determinate']
        T['endpoints_with_printed_interval'] += sum(bool(x.get('interval_printed')) for x in a['endpoints']); T['reported_without_count'] += a.get('reported_without_count', 0); T['without_count_interval_printed'] += a.get('of_which_interval_printed', 0)
    return dict(T)
res = {b: one(b) for b in ('b1', 'b2', 'b3') if (RUN / b).exists() and any((RUN / b).glob('a*/conclusions.json'))}
tot = Counter()
for v in res.values(): tot.update(v)
res['total'] = dict(tot); print(json.dumps(res, indent=1)); json.dump(res, open(OUT / 'sim5fda_readout.json', 'w'), indent=1)
