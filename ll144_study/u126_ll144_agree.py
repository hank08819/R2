"""u126_ll144_agree.py -- agreement between the two full reads, and the list of disagreements.
    python -I u126_ll144_agree.py
"""
import json, glob, collections
from pathlib import Path
H = Path(__file__).resolve().parent; K = ['W1', 'W2', 'W3', 'T1', 'V1', 'V2', 'S1', 'C1', 'C2']
def load(pat):
    d = {}
    for f in sorted(glob.glob(str(H / pat))):
        for o in json.load(open(f)): d[int(o['row'])] = o
    return d
A, B = load('pass_full_*.json'), load('second_*.json'); rows = sorted(set(A) & set(B) - {41})
print('reports read twice', len(rows), '| only first:', sorted(set(A) - set(B)), '| only second:', sorted(set(B) - set(A)))
for k in K:
    ag = sum(A[i][k] == B[i][k] for i in rows); d = [i for i in rows if A[i][k] != B[i][k]]
    print(f'{k}: agree {ag}/{len(rows)} ({100 * ag / len(rows):.0f}%)  disagree {d}')
for i in rows:
    d = [k for k in K + ['pop', 'data'] if A[i][k] != B[i][k]]
    if d: print(f'r{i:03d}', ' ; '.join(f"{k}: 1st={A[i][k]} 2nd={B[i][k]} q1='{(A[i].get('quotes') or {}).get(k, '')[:70]}' q2='{(B[i].get('quotes') or {}).get(k, '')[:70]}'" for k in d))
