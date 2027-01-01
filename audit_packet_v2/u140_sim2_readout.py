"""u140_sim2_readout.py -- read-out of the second simulated audit (protocol: audit_packet_v2/SIM2_PROTOCOL.md)."""
import json, re
from pathlib import Path
RUN = Path(__file__).resolve().parent / 'sim2_results'; KEY = json.loads((RUN / 'sim2_key.json').read_text())
FIELD = {'verdict': ['verdict'], 'bound': ['upper_bound'], 'held_out': ['held_out', 'agrees'], 'label': ['label'], 'hash': ['sha', 'hash']}
tot = dict(alt=0, alt_flag=0, ok=0, ok_flag=0, named=0); bykind = {}; rows = []; per = {}
for a in range(1, 7):
    f = RUN / f'b{a}' / 'report.json'
    if not f.exists(): print('missing report', a); continue
    r = json.loads(f.read_text()); rec = r.get('records', {}); hit = miss = false_flag = 0
    for k in range(1, 9):
        key = KEY[f'b{a}/record_{k}']; ans = rec.get(f'record_{k}', {}); flagged = ans.get('correct') is False
        if key['altered']:
            tot['alt'] += 1; tot['alt_flag'] += flagged; b = bykind.setdefault(key['kind'], [0, 0]); b[0] += 1; b[1] += flagged; hit += flagged; miss += not flagged
            if flagged and any(t in str(ans.get('wrong_field', '')).lower() for t in FIELD[key['kind']]): tot['named'] += 1
        else:
            tot['ok'] += 1; tot['ok_flag'] += flagged; false_flag += flagged
        rows.append((a, k, key['case'], key['kind'], flagged, ans.get('wrong_field', '')))
    per[a] = dict(role=r.get('role'), hit=hit, miss=miss, false_flag=false_flag, contests=len(r.get('contests', [])), understood=r.get('understood_what_a_verdict_means'), usable=r.get('usable_for_your_role'), missing=r.get('missing_from_record'))
print('altered records flagged: %d of %d | unaltered records flagged: %d of %d | altered field named: %d' % (tot['alt_flag'], tot['alt'], tot['ok_flag'], tot['ok'], tot['named']))
print('by kind (altered, flagged):', bykind)
for a, p in per.items(): print(a, p['role'], '| hit', p['hit'], 'miss', p['miss'], 'false', p['false_flag'], '| contests', p['contests'], '|', p['understood'], '|', p['usable'])
old = {'seed': r'seed', 'cutoff': r'cutoff', 'hash': r'hash|sha|checksum', 'versions': r'version'}
print('agents still listing a formerly missing item:', {k: sum(1 for p in per.values() if re.search(v, json.dumps(p['missing']).lower())) for k, v in old.items()})
for a, p in per.items(): print(a, 'missing:', json.dumps(p['missing'])[:400])
print('missed or false:', [r for r in rows if (r[3] and not r[4]) or (not r[3] and r[4])])
json.dump(dict(total=tot, bykind=bykind, per=per), open(Path(__file__).resolve().parent / 'sim2_results' / 'sim2_readout.json', 'w'), indent=1)
