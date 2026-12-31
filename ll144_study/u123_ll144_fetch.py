"""u123_ll144_fetch.py -- what published bias-audit reports record: fetch step.

Protocol, written 2026-12-31 before any audit report was opened (post-review, not pre-registered).
Purpose: reviewer comment uoJS-W4b asks for evidence from actual audits.  This study reads audit
reports that independent auditors published under New York City Local Law 144 and counts which
entries of the deployment record (Table "The AIG-DT as a workflow") they state.  It is a reading of
published reports.  It is not a use of the tree by any auditor.
Disclosure: Gerchick et al. (FAccT 2025, doi 10.1145/3715275.3732004) had been read first.  It
reports that 75 percent of 44 reports used historical data, 16 percent test data, 9 percent
unidentified, and that pooling across employers is often not transparent.  Their dataset codes data
type and dates; it does not code the items below.

Sample, fixed by rule: every row of all_bias_audits.csv in github.com/aclu-national/
tracking-ll144-bias-audits at commit 5fca36b (2026-09-23), 97 rows.  Unit: one row (one posted
report).  Each row is fetched from its original link, else from its perma.cc capture.  Rows that
cannot be fetched are counted as unreachable, not dropped.  Rows whose fetched text is identical to
an earlier row are counted once and listed.

Mapping.  A Local Law 144 audit compares selection or scoring rates across groups for one tool; the
record is for a choice among models.  Each record entry is coded through its analog in a bias audit:
  W  weight       -> the population the rates were computed on.
     W1 the report states the type of data (historical or test).
     W2 the report states whose applicants the data cover: the posting entity's own use, or several
        employers pooled.
     W3 (pooled reports only) the report states how much of the data comes from the posting entity.
  T  tolerance    -> T1 the report states a numerical threshold against which its impact ratios are judged.
  V  verdict      -> V1 the report states a determination for the tool (for example pass, no adverse impact, or flagged).
                     V2 the report gives any measure of sampling uncertainty (interval, standard error, or test).
  S  labeled spot-check -> S1 (pooled or test-data reports only) the report gives results on the
        posting entity's own applicants.  Not applicable to a report computed on the entity's own data.
  C  contest      -> C1 the report gives the counts per group from which its ratios can be recomputed.
                     C2 the report names a contact or a procedure for questions or challenges to the audit.
Each item is yes, no, or not applicable; every yes carries a verbatim quote and the page fetched.
Two independent passes; agreement is reported per item; disagreements are resolved by rereading.
Read-out, fixed here: per item, reports coded yes out of reports applicable; the number of reports
that state all of W2, T1, V1 and C1.  Counts only.  No impact ratio is read by group and no
employer, vendor or auditor is named in the write-up.  Reported whatever the outcome.

    python -I u123_ll144_fetch.py
"""
import csv, re, hashlib, subprocess, urllib.request, json, sys
from pathlib import Path
H = Path(__file__).resolve().parent; UA = {'User-Agent': 'Mozilla/5.0 (research reader)'}
def get(url):
    try:
        r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40); return r.read(), r.headers.get('Content-Type', ''), r.geturl()
    except Exception as e: return None, str(e)[:80], url
link = lambda s: (re.findall(r'\((https?://[^)\s]+)\)', s or '') or re.findall(r'https?://\S+', s or '') or [None])[0]
rows = list(csv.DictReader(open(H / 'tracker_5fca36b.csv', encoding='utf-8-sig'))); log = []
for i, r in enumerate(rows, 1):
    keys = list(r.keys()); srcs = [('original', link(r[keys[4]])), ('perma', link(r[keys[5]]))]; ok = None
    for kind, u in srcs:
        if not u: continue
        b, ct, final = get(u)
        if b is None or len(b) < 500: log.append(dict(row=i, kind=kind, url=u, status='fail', note=ct)); continue
        ext = 'pdf' if b[:4] == b'%PDF' else 'html'; p = H / 'reports' / f'r{i:03d}_{kind}.{ext}'; p.write_bytes(b)
        log.append(dict(row=i, kind=kind, url=u, final=final, status='ok', ext=ext, bytes=len(b), sha=hashlib.sha256(b).hexdigest()[:16])); ok = ok or kind
    print(i, r[keys[0]][:30], ok, flush=True)
json.dump(log, open(H / 'fetch_log.json', 'w'), indent=1); print('FETCH_DONE', len(rows))
