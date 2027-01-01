"""u149_sim4_readout.py -- read-out of the fourth simulated audit, as fixed in SIM4_PROTOCOL.md."""
import json, sys
from pathlib import Path
from collections import Counter, defaultdict
V = Path(__file__).resolve().parent; RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else V / 'sim4_results' / 'draw1'
T = Counter(); by = defaultdict(list); ent = Counter()
for a in sorted(RUN.glob('a*'), key=lambda p: int(p.name[1:])):
    con = {}
    if (a / 'conclusions.json').exists(): con = {str(c['report']): str(c['conclusion']).strip().upper() for c in json.loads((a / 'conclusions.json').read_text())}
    for p in sorted(a.glob('record_r*.json')):
        r = p.stem[7:]; T['audits'] += 1; f = a / f'record_{r}.json'
        if not f.exists() or r not in con: T['incomplete'] += 1; continue
        rec = json.loads(f.read_text()); T['completed'] += 1; by[r].append((rec['usable_comparisons'], rec['not_determinate'], con[r]))
        want = 'NO_USABLE_COMPARISON' if rec['usable_comparisons'] == 0 else 'NOT_DETERMINATE' if rec['not_determinate'] else 'HOLDS'; T['conclusion_follows_record'] += con[r] == want
        for e in ('W1', 'W2', 'T1', 'V1', 'V2', 'C1', 'C2'): ent[e] += str(rec['entries'].get(e, '')).lower() == 'yes'
pairs = {r: v for r, v in by.items() if len(v) == 2}
T['reports_two_audits'] = len(pairs); T['same_usable'] = sum(v[0][0] == v[1][0] for v in pairs.values()); T['same_not_determinate'] = sum(v[0][1] == v[1][1] for v in pairs.values()); T['same_conclusion'] = sum(v[0][2] == v[1][2] for v in pairs.values())
for c in ('HOLDS', 'NOT_DETERMINATE', 'NO_USABLE_COMPARISON'): T['reports_both_' + c] = sum(v[0][2] == v[1][2] == c for v in pairs.values())
out = dict(total=dict(T), entries_stated_of_audits=dict(ent), by_report={r: v for r, v in sorted(by.items())})
print(json.dumps(out, indent=1)); json.dump(out, open(V / 'sim4_readout.json', 'w'), indent=1)
