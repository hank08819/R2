"""u127_ll144_final.py -- final codes and the read-out fixed in u123.
Disagreements between the two full reads were resolved by rereading, each in the report's favour
(the item is coded yes) where the text supports it; the resolutions are listed in RES below.
    python -I u127_ll144_final.py
"""
import json, glob, csv, collections, re
from pathlib import Path
H = Path(__file__).resolve().parent; K = ['data', 'pop', 'W1', 'W2', 'W3', 'T1', 'V1', 'V2', 'S1', 'C1', 'C2']
F = {}
for f in sorted(glob.glob(str(H / 'pass_full_*.json'))):
    for o in json.load(open(f)): F[int(o['row'])] = o
F.pop(41)                                                   # an archive wrapper page, no report text: unreachable
RES = {5: dict(W2='yes', pop='own'), 9: dict(W2='yes', pop='test', S1='no', C2='yes'), 11: dict(C2='yes'), 36: dict(W2='yes', pop='test', S1='no'),
       40: dict(W1='yes', data='historical', W2='yes', pop='own', S1='na'), 52: dict(W1='no', data='unstated'), 54: dict(V1='yes', C2='yes'), 55: dict(C2='yes'), 56: dict(C2='yes')}
for i, d in RES.items(): F[i].update(d)
DUP = {75: 50, 52: 51}; U = [i for i in sorted(F) if i not in DUP]
tr = list(csv.DictReader(open(H / 'tracker_5fca36b.csv', encoding='utf-8-sig'))); kk = list(tr[0].keys()); firm = {i: re.sub(r'\W', '', tr[i - 1][kk[2]]).lower() for i in F}
dash = {int(Path(f).name[1:4]) for f in glob.glob(str(H / 'reports' / 'r*_nyc.html'))}   # every one of these dashboards prints "n x Clear, 0 x Consider, 0 x Concern"
w = csv.writer(open(H / 'll144_codes.csv', 'w')); w.writerow(['row', 'duplicate_of', 'firm_id'] + K + ['dashboard_states_clear'])
fid = {f: n + 1 for n, f in enumerate(sorted(set(firm.values())))}
for i in sorted(F): w.writerow([i, DUP.get(i, ''), fid[firm[i]]] + [F[i][k] for k in K] + [int(i in dash)])
def tab(S, lab):
    y = lambda k: sum(F[i][k] == 'yes' for i in S); ap = lambda k: sum(F[i][k] != 'na' for i in S)
    v1d = sum(F[i]['V1'] == 'yes' or i in dash for i in S)
    four = sum(all(F[i][k] == 'yes' for k in ('W2', 'T1', 'V1', 'C1')) for i in S); fourd = sum(all(F[i][k] == 'yes' for k in ('W2', 'T1', 'C1')) and (F[i]['V1'] == 'yes' or i in dash) for i in S)
    print(f"{lab}: n {len(S)} | W1 {y('W1')} | W2 {y('W2')} | W3 {y('W3')}/{ap('W3')} | T1 {y('T1')} | V1 {y('V1')} (with dashboard {v1d}) | V2 {y('V2')} | S1 {y('S1')}/{ap('S1')} | C1 {y('C1')} | C2 {y('C2')} | all four {four} (with dashboard {fourd})")
print('readable', len(F), 'unique', len(U), 'unreachable', 98 - len(F), '| pop', dict(collections.Counter(F[i]['pop'] for i in U)), '| data', dict(collections.Counter(F[i]['data'] for i in U)))
tab(U, 'all'); tab([i for i in U if F[i]['pop'] != 'test'], 'not test data'); tab([i for i in U if F[i]['pop'] == 'test'], 'test data')
c = collections.Counter(firm[i] for i in U); print('firms', len(c), 'largest', c.most_common(1)[0][1], '| firms with any V2 yes:', len({firm[i] for i in U if F[i]['V2'] == 'yes'}),
      '| firms with any S1 yes:', len({firm[i] for i in U if F[i]['S1'] == 'yes'}), 'of firms with S1 applicable', len({firm[i] for i in U if F[i]['S1'] != 'na'}),
      '| firms with any W3 yes:', len({firm[i] for i in U if F[i]['W3'] == 'yes'}), 'of', len({firm[i] for i in U if F[i]['W3'] != 'na'}))
