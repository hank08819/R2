"""u128_sim_readout.py -- read-out of the simulated audit, computed from the agents' own csv files.
    python -I u128_sim_readout.py
"""
import csv, json, glob, collections
from pathlib import Path
H = Path(__file__).resolve().parent / 'sim_results'; ISS = list(csv.DictReader(open(H.parent / 'record_as_issued.csv')))
key = lambda r: (r['weight'], r['tolerance'], r['verdict'], r['upper_bound_pct'], r['held_out_regret_pct'], r['winner'])
iss = {key(r) for r in ISS}; allrows = {}; tot = collections.Counter(); per = []
for a in sorted(H.glob('a*')):
    rep = json.load(open(a / 'report.json')); files = [f for f in sorted(a.glob('*.csv')) if f.name != 'record_as_issued.csv']
    same = (a / 'my_record.csv').exists() and (a / 'my_record.csv').read_text() == (H.parent / 'record_as_issued.csv').read_text()
    rows = {}; own = {}
    for f in files:
        for r in csv.DictReader(open(f)):
            if key(r) in iss: continue                      # a row identical to the issued record is not a contest
            rows[key(r)] = r
            if r['weight'].startswith('contested'): own[key(r)] = r
    det = [r for r in rows.values() if r['verdict'] != 'undetermined']; ag = [r for r in det if r['verdict_agrees_with_held_out'] == 'yes']
    per.append((a.name, rep['role'][:34], same, len(rep['contests']), len(rows), len(own), len(det), len(ag), rep['understood_what_record_claims'], rep['usable_in_my_work'], rep['needed_help_beyond_readme']))
    allrows.update({(k): r for k, r in rows.items()})
for p in per: print(p)
det = [r for r in allrows.values() if r['verdict'] != 'undetermined']; own = [r for r in allrows.values() if r['weight'].startswith('contested')]
print('agents', len(per), '| reproduced', sum(p[2] for p in per), '| contests (agents\' count)', sum(p[3] for p in per))
print('distinct contested rows over all agents', len(allrows), '| determinate', len(det), '| agree with held-out', sum(r['verdict_agrees_with_held_out'] == 'yes' for r in det), '| disagree', sum(r['verdict_agrees_with_held_out'] == 'NO' for r in det))
print('distinct own-population rows', len(own), '| distinct populations', len({r['weight'] for r in own}), '| determinate', sum(r['verdict'] != 'undetermined' for r in own), dict(collections.Counter(r['verdict'] for r in own)))
miss = collections.Counter()
for a in sorted(H.glob('a*')):
    for m in json.load(open(a / 'report.json'))['missing_before_sign_off']: miss[m[:90]] += 1
print('missing items listed', sum(miss.values()))
