import re,json,numpy as np
from collections import Counter
from docqa.claim_check import *
from docqa.common import read_json
from evaluation import findver as F, findver_challenge as D
from evaluation.metrics import paired_diff_ci
r=read_json(F.CACHE/"challenge/repair_contested_qwen3_14b.json"); exs={e["example_id"]:e for e in F.examples("testmini")}
gold={i:"entailed" if e["entailment_label"] else "refuted" for i,e in exs.items()}
base={};by={};ck={}
for sp in D.SPLITS:
    ck|=read_json(F.CACHE/f"checks_{sp}_ours.json")
    for i,c in D.load(sp,"ours")[1].items(): base[i]=c["label"];by[i]=c["decided_by"]
def exprs(t):
    t=re.sub(r"(?<=\d),(?=\d{3})","",t.replace("$","").replace("×","*").replace("−","-")); out=[]
    for m in re.finditer(r"[\d(][\d\s().+\-*/%]*[\d)]",t):
        s=m.group(0)
        for a in range(4):
            for b in range(4):
                q=s[a:len(s)-b if b else None].strip()
                if re.search(r"\d\s*[-+/]\s*\(?\d",q) and len(re.findall(r"\d+(?:\.\d+)?",q))>=2:
                    try: out.append((q,evaluate(q,{}))); break
                    except Exception: pass
            else: continue
            break
    return out
res={}
for i,v in r.items():
    if v["label"]!="entailed" or by[i]!="calculation": continue
    ex=exprs(v["steps"][-1]["reasoning"]); bad=[c for c in ck[i]["results"] if c["holds"] is False]
    ok=all(any(equal_at_precision(y,c["claimed"]) for _,y in ex) for c in bad)
    res[i]=(ok,len(ex))
    print("TRUE " if v["gold"] else "FALSE",i,"written sum gives claimed figure:",ok,"| claimed",[c["claimed"] for c in bad],"first check",[c["computed"] for c in bad],"| agent sums",[round(y,3) for _,y in ex][:5])
print(Counter((r[i]["gold"],ok,n>0) for i,(ok,n) in res.items()))
A={i:(v["label"] or base[i]) for i,v in r.items()}
B={i:("refuted" if i in res and not res[i][0] else a) for i,a in A.items()}
C={i:(base[i] if r[i]["label"]=="refuted" else B[i]) for i in B}
ids=sorted(base); R=lambda s:[float((base|s)[i]==gold[i]) for i in ids]
b=R({}); u=R({i:"entailed" for i in r if by[i]=="cot"})
for n,s in (("agent",A),("agent+python redo",B)):
    x=R(s); print(n,"%.1f"%(100*np.mean(x)),"fixed",sum(p>q for p,q in zip(x,b)),"broken",sum(p<q for p,q in zip(x,b)),[round(100*float(z),1) for z in paired_diff_ci(b,x,5000)],"vs accept-undecided",[round(100*float(z),1) for z in paired_diff_ci(u,x,5000)])
