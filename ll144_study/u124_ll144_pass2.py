"""u124_ll144_pass2.py -- second pass: sentences that bear on each codebook item, per report."""
import json, re, sys, collections
from pathlib import Path
H = Path(__file__).resolve().parent
P = dict(
 data=r'historical data|test data|test dataset|synthetic|simulated',
 W2=r'multiple employers|several employers|across (?:all )?(?:customers|clients|employers)|pooled|aggregat|customers?\W|clients?\W|own (?:applicants|candidates|data)|applicants (?:to|at|for) |independent data ?set|purpose-built',
 W3=r'(?:share|proportion|percent|number) of (?:the )?(?:data|applicants|candidates) (?:from|contributed)|contributed by',
 T1=r'four[- ]fifths|4/5|80 ?%|0\.80?\b|threshold of|rule of thumb',
 V1=r'\bpass(?:ed|es)?\b|no (?:evidence of )?(?:adverse|disparate) impact|no evidence of bias|\bclear\b|\bconcern\b|\bconsider\b|does not (?:show|exhibit|indicate)|did not (?:find|identify)|determination|compliant|flagged|violat',
 V2=r'confidence interval|standard error|statistical(?:ly)? significan|p-?value|fisher|chi-?square|standard deviation|z-?test|margin of error',
 S1=r'does not predict outcomes for any specific employer|specific employer|your own data|employer-specific',
 C2=r'[\w.+-]+@[\w-]+\.[\w.]+|contact (?:us|the)|questions (?:about|regarding)|complaint|report a concern|inquir')
def sents(t): return [s.strip() for s in re.split(r'(?<=[.!?])\s+|\n', t) if len(s.strip()) > 20]
rows = [int(a) for a in sys.argv[1:]] or sorted(r['row'] for r in json.load(open(H / 'text_log.json')) if r['kw'] >= 3)
for i in rows:
    t = (H / 'prose' / f'r{i:03d}.txt').read_text(); S = sents(t); print(f'=== r{i:03d} ({len(t)} chars)')
    for k, pat in P.items():
        hit = [s for s in S if re.search(pat, s, re.I)]; seen = []; 
        for s in hit:
            m = re.search(pat, s, re.I); a = max(0, m.start() - 90); x = re.sub(r'\s+', ' ', s[a:m.end() + 110])
            if not any(x[:50] == y[:50] for y in seen): seen.append(x)
        print(f' {k} [{len(hit)}]: ' + ' || '.join(seen[:3]))
    tab = len(re.findall(r'(?m)^.*\d[\d,]{2,}.*\d\.\d{2,}', t)); print(f' C1 table-like rows: {tab}; omitted markers: {t.count("more table rows omitted")}')
