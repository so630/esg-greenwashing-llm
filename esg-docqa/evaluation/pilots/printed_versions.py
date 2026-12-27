"""Offline: does a failed sum hold with another printed version (coarser rounding) of the same operands?"""
import ast,re,json,itertools,collections,sys
sys.path.insert(0,'.')
from docqa.common import read_json
from docqa import claim_check as C
from evaluation import findver as F, findver_challenge as D
from evaluation.findver_repair import load
raw={e["example_id"]:e for e in json.load(open('data/external/findver/data/testmini.json'))}
ck={}
for s in D.SPLITS: ck.update(read_json(F.CACHE/f"checks_{s}_ours.json"))
base,ctx,_=load(); look=read_json(F.CACHE/"challenge/repair_v2_qwen3_14b.json")
BIG=re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(million|billion)",re.I)
def printed(texts):
    out=set()
    for t in texts:
        for f,_ in BIG.findall(t):
            f=f.replace(",","").rstrip(".")
            if len(f.replace(".","").lstrip("0"))>=2: out.add(f)
    return out
def alternates(v,figs):
    """printed figures that are v rounded, in v's units"""
    res=set()
    for f in figs:
        x=float(f); d=len(f.split(".")[1]) if "." in f else 0
        if not x: continue
        for k in (0,3,6,9,-3):
            s=abs(v)/10**k
            if abs(s-x)<=0.5*10**-d+1e-9 and abs(s-x)>1e-9: res.add((x*10**k)*(1 if v>0 else -1))
    return res
def test(i,figs,mode):
    calc=C.Calculation(**ck[i]["calculation"]); ops,checks=C.normalise(calc)
    vals={o.name:C.parse_number(o.value) for o in ops}
    vals={k:v for k,v in vals.items() if v is not None}
    hit=[];n=0
    for c,r in zip(checks,ck[i]["results"]):
        if r["holds"] is not False: continue
        if c.relation in("more_than","less_than"): return False,[],0
        used=sorted({x.id for x in ast.walk(ast.parse(c.formula,mode="eval")) if isinstance(x,ast.Name)}&set(vals))
        alts={u:alternates(vals[u],figs) for u in used}
        pools=[(list(alts[u]) if mode=="all" else [vals[u]]+list(alts[u])) for u in used]
        ok=None
        for combo in itertools.islice(itertools.product(*pools),5000):
            if list(combo)==[vals[u] for u in used]: continue
            n+=1
            try: y=C.evaluate(c.formula,{**vals,**dict(zip(used,combo))})
            except Exception: continue
            if C.equal_at_precision(y,c.claimed): ok=(c.claimed,r["computed"],round(y,3),dict(zip(used,combo)));break
        if not ok: return False,[],n
        hit.append(ok)
    return bool(hit),hit,n
if __name__=="__main__":
    fail=[i for i,b in base.items() if b["label"]=="refuted" and any(r["holds"] is False for r in ck[i]["results"] or [])]
    print("rejected with a failed sum:",len(fail),collections.Counter(raw[i]["entailment_label"] for i in fail))
    for scope in("retrieved","filing"):
        for mode in("all","any"):
            T=collections.Counter();show=[];tried=collections.Counter()
            for i in fail:
                t=F.paragraphs(F.examples and raw[i]["report"]); texts=[t[j] for j in ctx[i]] if scope=="retrieved" else list(t.values() if isinstance(t,dict) else t)
                ok,h,n=test(i,printed(texts),mode); g=str(raw[i]["entailment_label"]); tried[(g,n>0)]+=1
                if ok: T[g]+=1; show.append((i,g,"already fixed" if i in look and look[i]["second_look"]["outcome"]=="right" else "",h))
            print("\n",scope,mode,"rescued",dict(T),"had an alternative",dict(tried))
            for s in show: print("  ",str(s)[:330])
