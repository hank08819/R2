"""u123b_ll144_text.py -- text step.  Amendment to the u123 protocol, written 2026-12-31 after the
fetch and before any report was read for coding: (a) the tracker has 98 rows, not 97; (b) for a row
that links to an auditor's dashboard, the report is the New York City page linked from that
dashboard, fetched the same way; (c) pages served compressed are decompressed, and letter-spaced or
scanned PDFs are re-extracted (pdftotext -raw, then OCR); (d) a capture or page that refuses the
plain fetch, or that needs a browser to render, is counted unreachable.  No access control is bypassed.
    python -I u123b_ll144_text.py
"""
import json, re, subprocess, html, gzip, zlib, urllib.request, hashlib, tempfile
from pathlib import Path
H = Path(__file__).resolve().parent; UA = {'User-Agent': 'Mozilla/5.0 (research reader)'}
log = json.load(open(H / 'fetch_log.json')); KW = r'(?i)impact\s*ratio|selection\s*rate|scoring\s*rate'
def unzip(b):
    if b[:2] == b'\x1f\x8b': return gzip.decompress(b)
    try:
        import brotli; return brotli.decompress(b)
    except Exception: pass
    try: return zlib.decompress(b)
    except Exception: return b
def htext(b):
    s = b.decode('utf-8', 'ignore'); s = re.sub(r'(?is)<(script|style|noscript)\b.*?</\1>', ' ', s); s = re.sub(r'(?s)<[^>]+>', ' ', s)
    return re.sub(r'[ \t\r]+', ' ', html.unescape(s))
def ptext(p):
    best = ''
    for flag in ('-layout', '-raw'):
        t = subprocess.run(['pdftotext', flag, str(p), '-'], capture_output=True, text=True).stdout
        if len(re.findall(r'(?m)^(?:\S ){8,}', t)) > 5: t = re.sub(r'(?<=\S) (?=\S)', '', t)        # letter-spaced: drop single spaces
        if len(re.findall(KW, t)) > len(re.findall(KW, best)): best = t
        elif not best: best = t
    if len(re.findall(KW, best)) < 3:                                                              # scanned: OCR up to 12 pages
        with tempfile.TemporaryDirectory() as d:
            subprocess.run(['pdftoppm', '-r', '200', '-l', '12', '-png', str(p), d + '/p'], capture_output=True)
            o = ''.join(subprocess.run(['tesseract', str(q), '-'], capture_output=True, text=True).stdout for q in sorted(Path(d).glob('*.png')))
        if len(re.findall(KW, o)) > len(re.findall(KW, best)): best = 'OCR\n' + o
    return best
res = {}
for l in [l for l in log if l['status'] == 'ok']:
    p = H / 'reports' / f"r{l['row']:03d}_{l['kind']}.{l['ext']}"; b = p.read_bytes(); src = l['url']
    if l['ext'] == 'pdf': t = ptext(p)
    else:
        raw = unzip(b); t = htext(raw)
        m = re.search(r'href="(/[^"]+/nyc)"', raw.decode('utf-8', 'ignore'))
        if m and 'warden' in l['url']:
            u = 'https://trust.warden-ai.com' + m.group(1)
            try:
                b2 = urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=40).read(); (H / 'reports' / f"r{l['row']:03d}_nyc.html").write_bytes(b2)
                t = htext(unzip(b2)); src = u
            except Exception as e: t = t + f'\n[NYC page fetch failed: {str(e)[:60]}]'
    k = len(re.findall(KW, t)); (H / 'text' / f"r{l['row']:03d}.txt").write_text(t)
    if l['row'] not in res or k > res[l['row']]['kw']: res[l['row']] = dict(row=l['row'], src=src, chars=len(t), kw=k, sha=hashlib.sha256(t.encode()).hexdigest()[:16])
json.dump(sorted(res.values(), key=lambda x: x['row']), open(H / 'text_log.json', 'w'), indent=1)
rd = [r for r in res.values() if r['kw'] >= 3]; print('TEXT_DONE readable', len(rd), 'fetched-not-readable', len(res) - len(rd), 'not fetched', 98 - len(res))
print('not readable rows:', sorted(r['row'] for r in res.values() if r['kw'] < 3))
import collections; c = collections.Counter(r['sha'] for r in rd); print('duplicate texts:', [(s, sorted(r['row'] for r in rd if r['sha'] == s)) for s, n in c.items() if n > 1])
