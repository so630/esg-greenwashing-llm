"""Pilot: a rejection stands only with a corrected claim that code can verify. 24 + 24 of the 14B pipeline's rejections."""
import json,random,time,re,sys
from typing import Literal
from pydantic import BaseModel
from docqa.claim_check import *
from docqa.common import load_config,read_json,write_json
from docqa.reader import _json_call
from evaluation import findver as F, findver_challenge as D
from evaluation.findver_agent import finder,render
S="data/cache/findver/challenge/"
class Fix(BaseModel):
    original:str; quote:str; paragraph:int; formula:str; replacement:str
class Audit(BaseModel):
    reasoning:str
    outcome:Literal["claim_is_right","claim_needs_correction","evidence_missing"]
    fix:Fix|None
    missing:str
SYS="""You audit a claim about a financial report, using numbered paragraphs from it. Find the version of the claim that the report supports.

First, in "reasoning" (under 150 words), go through each detail of the claim: names, dates, amounts, directions, comparisons. For a calculated figure, find the inputs for the right item and period, and work it out.

Then choose one outcome:
- claim_is_right: every detail agrees with the report. Rounding differences, different wording, and reasonable interpretations are agreement.
- claim_needs_correction: one detail is wrong and you can prove what it should be. Fill in "fix": "original" is the wrong words copied exactly from the claim; "replacement" is what they should say; "quote" is copied exactly from one paragraph and shows the right value or an input to it; "paragraph" is its number; "formula" is plain arithmetic with the numbers as printed in the paragraphs, such as (520.1 - 480.3) / 480.3 * 100, if the replacement is a calculated figure, otherwise empty.
- evidence_missing: the paragraphs do not contain what is needed to confirm or correct a detail. Put a short search query for it in "missing".

Do not correct a claim just because a detail is not mentioned: that is evidence_missing. Leave "fix" null and "missing" empty when they do not apply."""
sq=lambda s:re.sub(r"[\s|\u200b$]+","",s).lower()
def proven(fix,claim,P):
    """'' if code can verify the correction, else what is wrong with it."""
    if sq(fix.original) not in sq(claim): return "original not in claim"
    if sq(fix.original)==sq(fix.replacement): return "no change"
    if len(sq(fix.quote))<6 or not any(sq(fix.quote) in sq(t) for t in P.values()): return "quote not in paragraphs"
    if fix.formula.strip():
        f=re.sub(r"(?<=\d),(?=\d{3})","",fix.formula).replace("$","").replace("%","")
        nums=[x for x in FIGURE_RE.findall(f) if float(x.replace(",","")) not in (0,1,2,3,4,100,1000,1e6)]
        if len(nums)<2 or not all(any(in_text(x,t) for t in P.values()) for x in nums): return "formula input not in paragraphs"
        try: y=evaluate(f,{})
        except Exception: return "formula does not run"
        if FIGURE_RE.search(fix.original) and equal_at_precision(y,fix.original) : return "formula gives the claimed figure"
        if FIGURE_RE.search(fix.replacement) and not equal_at_precision(y,fix.replacement): return "formula does not give the replacement"
    else:
        a=[x for x in FIGURE_RE.findall(fix.replacement) if x not in FIGURE_RE.findall(fix.original)]
        if a and not all(in_text(x,fix.quote) for x in a): return "new figure not in quote"
    return ""
def audit(model,claim,P,find):
    steps=[]; seen=set(P); note=""
    for turn in range(3):
        u=f"Paragraphs:\n{render(P)}\n\nClaim: {claim}{note}"
        a=_json_call(model,SYS,u,Audit,num_ctx=F.context_size(len(u)+len(SYS),900),think=False,max_tokens=900,retries=0)
        if a is None: steps.append({"outcome":"bad_json"}); break
        s=a.model_dump(); steps.append(s)
        if a.outcome=="claim_is_right": return "entailed","right",steps
        if a.outcome=="claim_needs_correction":
            why=proven(a.fix,claim,P) if a.fix else "no fix given"; s["problem"]=why
            if not why: return "refuted","proven",steps
            note=f"\n\nAn earlier correction was not accepted by the checking program ({why}): {json.dumps(a.fix.model_dump()) if a.fix else ''}. Audit the claim again."
        else:
            new=find(a.missing or claim,seen); seen|=set(new); P={**P,**new}; s["added"]=list(new); note=""
    return None,"unresolved",steps
if __name__=="__main__":
    cfg=load_config("conf/docqa.yaml"); exs={e["example_id"]:e for e in F.examples("testmini")}
    pool={True:[],False:[]}; info={}
    for sp in D.SPLITS:
        pl,ck=D.load(sp,"ours")
        for i,c in ck.items():
            if c["label"]=="refuted": pool[bool(exs[i]["entailment_label"])].append(i); info[i]={**c,"context":pl[i]["context"]}
    print("all rejections: true",len(pool[True]),"false",len(pool[False]),flush=True)
    rnd=random.Random(0); pick=[]
    for g in (True,False): pick+=rnd.sample(sorted(pool[g]),24)
    rnd.shuffle(pick); out={}; t0=time.time()
    for n,i in enumerate(pick,1):
        T=F.paragraphs(exs[i]["report"]); P={j:T[j] for j in info[i]["context"]}
        lab,how,st=audit("qwen3:14b",exs[i]["statement"],P,finder(T))
        out[i]=dict(gold=bool(exs[i]["entailment_label"]),label=lab,how=how,steps=st,by=info[i]["decided_by"],plain=info[i]["cot"],claim=exs[i]["statement"])
        write_json(__import__("pathlib").Path(S+"repair_pilot48.json"),out)
        print(n,i,"TRUE " if out[i]["gold"] else "FALSE",info[i]["decided_by"],"plain="+str(info[i]["cot"]),"->",lab,how,[s.get("problem") or s["outcome"] for s in st],f"{(time.time()-t0)/n:.0f}s",flush=True)
    print("DONE")
