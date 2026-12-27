"""The unchanged pilot agent on every rejection where the signals disagree or the checks could not decide."""
import sys,random,time,json,pathlib
S="data/cache/findver/challenge/"; sys.path.insert(0,"evaluation/pilots")
from repair_agent import *
out_p=pathlib.Path("data/cache/findver/challenge/repair_contested_qwen3_14b.json")
exs={e["example_id"]:e for e in F.examples("testmini")}; info={}
for sp in D.SPLITS:
    pl,ck=D.load(sp,"ours")
    for i,c in ck.items():
        if c["label"]=="refuted" and (c["decided_by"]=="cot" or c["cot"]=="entailed"): info[i]={**c,"context":pl[i]["context"]}
out=read_json(out_p) if out_p.exists() else {}
pilot=read_json(pathlib.Path(S+"repair_pilot48.json"))
out|={i:r for i,r in pilot.items() if i in info and i not in out}
todo=sorted(set(info)-set(out)); random.Random(0).shuffle(todo)
print("claims",len(info),"true",sum(bool(exs[i]["entailment_label"]) for i in info),"reused",len(out),"to run",len(todo),flush=True); write_json(out_p,out)
t0=time.time()
for n,i in enumerate(todo,1):
    T=F.paragraphs(exs[i]["report"]); P={j:T[j] for j in info[i]["context"]}
    lab,how,st=audit("qwen3:14b",exs[i]["statement"],P,finder(T))
    out[i]=dict(gold=bool(exs[i]["entailment_label"]),label=lab,how=how,steps=st,by=info[i]["decided_by"],plain=info[i]["cot"],claim=exs[i]["statement"])
    write_json(out_p,out)
    print(n,i,"TRUE " if out[i]["gold"] else "FALSE",info[i]["decided_by"],"->",lab,[s.get("problem") or s["outcome"] for s in st],f"{(time.time()-t0)/n:.0f}s",flush=True)
print("ALLDONE")
