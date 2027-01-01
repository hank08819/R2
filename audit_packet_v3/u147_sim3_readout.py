"""u147_sim3_readout.py -- read-out of the third simulated audit, as fixed in SIM3_PROTOCOL.md."""
import json, sys
from pathlib import Path
from collections import Counter
V = Path(__file__).resolve().parent; RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else V / 'sim3_results'; KEY = {k['case']: k for k in json.loads(Path(sys.argv[2] if len(sys.argv) > 2 else V / 'sim3_results' / 'sim3_key.json').read_text())}
out = {}
for arm in ('control', 'record'):
    T = Counter(); per = []
    for k in range(1, 7):
        f = RUN / f'{arm[0]}{k}' / 'decisions.json'
        if not f.exists(): T['agents_missing'] += 1; continue
        a = Counter()
        for r in json.loads(f.read_text()):
            kk = KEY[r['case']]; dec = str(r['decision']).strip().upper(); tr = kk['truth']; T['decisions'] += 1
            if dec == 'NEED_LABELS': T['need_labels'] += 1; T['need_labels_' + tr] += 1; a['need'] += 1; continue
            T['decided'] += 1; T['decided_' + tr] += 1; wrong = (dec == 'ACCEPT') != (tr == 'within'); T['wrong'] += wrong; T['wrong_' + tr] += wrong; a['decided'] += 1; a['wrong'] += wrong
            T['decided_det_record' if kk['verdict'] != 'undetermined' else 'decided_undet_record'] += 1; T['wrong_det_record' if kk['verdict'] != 'undetermined' else 'wrong_undet_record'] += wrong
            if arm == 'record':
                T['reproduced'] += str(r.get('record_reproduced', '')).lower().startswith('y')
                follows = (kk['verdict'] == 'certified' and dec == 'ACCEPT') or (kk['verdict'] == 'exceeds' and dec == 'REJECT'); T['decided_following_verdict'] += follows
        if arm == 'record': T['reproduced_all'] += sum(str(r.get('record_reproduced', '')).lower().startswith('y') for r in json.loads(f.read_text()))
        per.append(dict(agent=f'{arm[0]}{k}', **a))
    out[arm] = dict(T); print(arm, dict(T)); print('   ', per)
json.dump(out, open(V / 'sim3_readout.json', 'w'), indent=1)
