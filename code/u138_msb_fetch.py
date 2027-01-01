"""u138_msb_fetch.py -- fetch the published per-task results of Multi-SWE-bench (second agent benchmark).

Source: github.com/multi-swe-bench/experiments (Apache-2.0), folder evaluation/<language>/verified/<submission>/results/results.json.
Languages: c, c++, go, java, javascript, rust, typescript (the seven languages of the benchmark).
Writes data/leaderboards/multiswebench/<language>/<submission>.results.json and index.csv.
The downloaded files are data only; nothing in them is executed.
"""
import json, urllib.request, urllib.parse, csv, time
from pathlib import Path
D = Path(__file__).resolve().parent.parent / 'data' / 'leaderboards' / 'multiswebench'; API = 'https://api.github.com/repos/multi-swe-bench/experiments/contents/evaluation/'
RAW = 'https://raw.githubusercontent.com/multi-swe-bench/experiments/main/evaluation/'; UA = {'User-Agent': 'research-reader'}
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()
rows = []
for lang in ('c', 'c++', 'go', 'java', 'javascript', 'rust', 'typescript'):
    subs = [x['name'] for x in json.loads(get(API + urllib.parse.quote(lang) + '/verified')) if x['type'] == 'dir']; (D / lang).mkdir(parents=True, exist_ok=True)
    for s in subs:
        out = D / lang / f'{s}.results.json'
        if not out.exists():
            try: out.write_bytes(get(RAW + urllib.parse.quote(f'{lang}/verified/{s}/results/results.json')))
            except Exception as e: rows.append((lang, s, 'missing', 0, 0)); continue
            time.sleep(0.1)
        try: r = json.loads(out.read_text()); rows.append((lang, s, 'ok', r.get('total_instances'), len(r.get('resolved', r.get('resolved_ids', [])))))
        except Exception: rows.append((lang, s, 'unreadable', 0, 0))
    print(lang, len(subs), sum(1 for r in rows if r[0] == lang and r[2] == 'ok'))
with open(D / 'index.csv', 'w', newline='') as fh: w = csv.writer(fh); w.writerow(['language', 'submission', 'status', 'total', 'resolved']); w.writerows(rows)
