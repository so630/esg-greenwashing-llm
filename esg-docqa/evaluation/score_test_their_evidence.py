import json,sys
sys.path.insert(0,'.')
import numpy as np, evaluation.findver as F
from evaluation.metrics import paired_diff_ci
E={e['example_id']:e for e in F.examples('test')}; g={i:'entailed' if e['entailment_label'] else 'refuted' for i,e in E.items()}
C='data/cache/findver/'; J=lambda p:{i:v['label'] for i,v in json.load(open(C+p)).items()}
T=F.their_verify('test'); r='verify_test_openai-3-large'
S={'14B+checks, their ev':J(r+'+checked.json'),'14B+calc only, their ev':J(r+'+calc.json'),'14B plain, their ev':J(r+'.json'),
   'GPT-4o, their ev':T['gpt-4o'],'Qwen-72B, their ev':T['Qwen2_5-72B-Instruct-AWQ'],
   '14B+checks, our ev (OpenRouter)':J('openrouter/verify_test_top10+judged+checked.json')}
I=list(E); print('claims',len(I),{n:sum(l.get(i) not in('entailed','refuted') for i in I) for n,l in S.items()},'= no label')
assert all(i in S['14B+checks, their ev'] for i in I),'INCOMPLETE'
R={n:np.array([float(l.get(i)==g[i]) for i in I]) for n,l in S.items()}; sub=np.array([E[i]['subset'] for i in I]); gt=np.array([g[i] for i in I])
rng=np.random.default_rng(0)
for n,v in R.items():
    b=[v[rng.integers(0,len(v),len(v))].mean() for _ in range(5000)]
    print(f"{n:32s}{100*v.mean():.1f} [{100*np.percentile(b,2.5):.1f}, {100*np.percentile(b,97.5):.1f}]",{s:round(100*v[sub==s].mean(),1) for s in('ie','knowledge','numeric')},{s:round(100*v[gt==s].mean(),1) for s in('entailed','refuted')})
A='14B+checks, their ev'
for a,b in((A,'GPT-4o, their ev'),(A,'14B plain, their ev'),(A,'Qwen-72B, their ev'),('14B plain, their ev','GPT-4o, their ev'),('14B+checks, our ev (OpenRouter)',A)):
    print(a,'-',b,[round(100*x,1) for x in paired_diff_ci(list(R[b]),list(R[a]),5000)],{s:round(100*(R[a]-R[b])[sub==s].mean(),1) for s in('ie','knowledge','numeric')})
