import json,sys,importlib.util
sys.path.insert(0,'.')
import numpy as np, evaluation.findver as F
from evaluation.metrics import paired_diff_ci
C='data/cache/findver/'
sp=importlib.util.spec_from_file_location('fz',C+'claude_cli/claim_check_frozen_for_test300.py');N=importlib.util.module_from_spec(sp);sys.modules['fz']=N;sp.loader.exec_module(N)
o=json.load(open(C+'claude_cli/verify_test_top10+judged_claude-opus-5-5_medium.json'))
E={e['example_id']:e for e in F.examples('test')}; g={i:'entailed' if E[i]['entailment_label'] else 'refuted' for i in o}
ch=json.load(open(C+'openrouter/checks_test_top10+judged.json')); b=json.load(open(C+'openrouter/verify_test_top10+judged.json')); ours={};T={}
for i in o:
    r=E[i]['report'];t=T.get(r) or T.setdefault(r,F.paragraphs(r));d=ch[i];c=N.Calculation(**d['calculation']) if d['calculation'] else None
    ours[i]=N.combine(b[i]['label'],N.run_checks(c,{j:t[j] for j in b[i]['context']},E[i]['statement']) if c else None,c.other_assertions if c else True,d['parts'])[0]
    assert o[i]['context']==b[i]['context']
S={'opus':{i:r['label'] for i,r in o.items()},'ours+checks':ours,'14B plain':{i:b[i]['label'] for i in o}}
R={n:{i:float(l[i]==g[i]) for i in o} for n,l in S.items()}
for n,v in R.items():
    print(f"{n:12s} n={len(o)} {100*np.mean(list(v.values())):.1f}",{s:f"{int(sum(v[i] for i in o if E[i]['subset']==s))}/{sum(E[i]['subset']==s for i in o)}" for s in('ie','knowledge','numeric')},{k:f"{int(sum(v[i] for i in o if g[i]==k))}/{sum(g[i]==k for i in o)}" for k in('entailed','refuted')})
for a in('opus','14B plain'): print('ours -',a,[round(100*x,1) for x in paired_diff_ci([R[a][i] for i in o],[R['ours+checks'][i] for i in o],5000)])
