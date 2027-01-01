"""u152_fda_draw.py -- draw and download the premarket summaries (SIM5_PROTOCOL.md).  Downloaded files are data."""
import csv, json, random, subprocess, time
from pathlib import Path
V = Path(__file__).resolve().parent; F = V.parent / 'fda_study'
K = sorted({r['Submission Number'].strip() for r in csv.DictReader(open(F / 'ai_enabled_devices_list.csv', encoding='utf-8-sig')) if r['Submission Number'].strip().startswith('K')})
random.Random(20270106).shuffle(K); log = []; ok = []
for k in K:
    if len(ok) == 39: break
    pdf = F / 'pdf' / f'{k}.pdf'; url = f'https://www.accessdata.fda.gov/cdrh_docs/pdf{k[1:3]}/{k}.pdf' if int(k[1:3]) < 90 and int(k[1:3]) >= 2 else f'https://www.accessdata.fda.gov/cdrh_docs/pdf/{k}.pdf'
    if not pdf.exists():
        subprocess.run(['curl', '-sL', '-m', '60', '-A', 'Mozilla/5.0 (research client)', '-o', str(pdf), url]); time.sleep(1.5)
    head = pdf.read_bytes()[:5] if pdf.exists() else b''
    if head != b'%PDF-': log.append(dict(k=k, status='no pdf')); pdf.unlink(missing_ok=True); continue
    txt = F / 'text' / f'{k}.txt'; subprocess.run(['pdftotext', '-layout', str(pdf), str(txt)]); n = len(txt.read_text(errors='ignore').strip()) if txt.exists() else 0
    if n < 5000: log.append(dict(k=k, status='not readable', chars=n)); continue
    ok.append(k); log.append(dict(k=k, status='ok', chars=n))
json.dump(dict(frame=len(K), tried=len(log), sample=ok[:36], pilot=ok[36:], log=log), open(F / 'draw.json', 'w'), indent=1)
from collections import Counter
print('frame', len(K), 'tried', len(log), Counter(x['status'] for x in log), 'sample', len(ok[:36]), 'pilot', ok[36:])
