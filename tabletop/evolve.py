"""Source-only learning and zero-update transfer to two held-out instruction domains."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean
import numpy as np

from .adapt import LABELS, PROMPT, corpus, extract, fit, hidden
from .skills import compile_routes, demonstrations, distill, execute, make_job, retrieve
from .race import table
from .__main__ import write_json, positive
from .llm import LocalModel

CACHE = Path("examples/transfer_features.npz")
NOTES = Path("examples/transfer_notes.json")
MODES = ("frozen","updated","reused","oracle-language")


def reflect(cards, model=None):
    """LLM summaries are for inspection only. Execution uses verified, controlled text."""
    saved = json.loads(NOTES.read_text(encoding="utf8")) if NOTES.exists() else {}
    output={}
    for c in cards:
        text=json.dumps({k:c[k] for k in ("sentence","candidate","approved","train_n","repeat_errors",
                        "validation_n","explanation")},ensure_ascii=False,sort_keys=True)
        key=hashlib.sha256(text.encode()).hexdigest()
        if model:
            schema=dict(type="object",properties={"reflection":{"type":"string"}},
                        required=["reflection"],additionalProperties=False)
            output[key]=json.loads(model.complete(
                "Write one short Chinese sentence for a warehouse operator explaining the observed "
                "lesson. Do not invent causes or numbers. If not approved, recommend keeping the "
                "original planner. Return JSON.",text,schema))["reflection"]
        elif key in saved:
            output[key]=saved[key]
        c["reflection"]=output.get(key,"")
    return output


def train(cache, path):
    records=list(corpus())
    with np.load(cache,allow_pickle=False) as f:
        if f["texts"].tolist()!=[t for _,t,_ in records] or f["prompt"].item()!=PROMPT:
            raise ValueError("Prompt or input mismatch. Re-extract features.")
        x,base=f["x"],f["base"]
    source=np.array([d=="returns" for d,_,_ in records])
    targets=[LABELS[y] for _,_,y in records]
    y=np.array([y for _,_,y in records])
    delta,loss=fit(x[source],y[source],base)
    # One full four-way sentence frame per new domain. Evaluate on the other frames.
    support=np.r_[48:52,64:68]
    test=np.r_[52:64,68:80]
    comparisons=[]
    for name,indices in (("source",np.arange(48)),("few-only",support),
                         ("source+few",np.r_[0:48,support])):
        change=delta if name=="source" else fit(x[indices],y[indices],base)[0]
        pred=(x@(base+change).T).argmax(1)
        if name=="source+few":
            np.savez_compressed(path/"few_head.npz",delta=change,base=base,token_ids=np.arange(32,36))
        comparisons.append(dict(mode=name,source_hits=int(sum(pred[:48]==y[:48])),
            maintenance_hits=int(sum(pred[test[:12]]==y[test[:12]])),
            library_hits=int(sum(pred[test[12:]]==y[test[12:]])),
            heldout_hits=int(sum(pred[test]==y[test]))))
    table(path/"few_shot.csv",comparisons)
    np.savez_compressed(path/"head.npz",delta=delta,base=base,token_ids=np.arange(32,36))
    frozen=(x@base.T).argmax(1)
    tuned=(x@(base+delta).T).argmax(1)
    write_json(path/"training.json",dict(loss=loss,delta_norm=float(np.linalg.norm(delta)),
               train_n=int(sum(source)),token_ids=list(range(32,36)),parameters=int(delta.size)))
    table(path/"predictions.csv",[dict(domain=d,text=t,gold=int(y[i]),frozen=int(frozen[i]),
          updated=int(tuned[i])) for i,(d,t,_) in enumerate(records)])
    return records,targets,[LABELS[k] for k in frozen],[LABELS[k] for k in tuned],loss,comparisons


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,default=Path("runs/evolve"))
    cli.add_argument("--copies",type=positive,default=20)
    cli.add_argument("--extract",type=Path,help="Pinned Q8_0 model file. Start embedding server first.")
    cli.add_argument("--endpoint",default="http://127.0.0.1:8080")
    cli.add_argument("--reflect",action="store_true",help="Use a chat server to regenerate operator notes")
    cli.add_argument("--predict",help="New instruction for the saved head and embedding server")
    cli.add_argument("--few",action="store_true",help="Use the eight-example transfer checkpoint for prediction")
    args=cli.parse_args()
    root=args.out
    root.mkdir(parents=True,exist_ok=True)
    if args.predict:
        x=hidden(args.endpoint,args.predict)
        with np.load(root/("few_head.npz" if args.few else "head.npz")) as f:
            for name,w in (("frozen",f["base"]),("updated",f["base"]+f["delta"])):
                print(name,LABELS[int((x@w.T).argmax())])
        return
    cache=CACHE
    if args.extract:
        cache=root/"features.npz"
        extract(cache,args.extract,args.endpoint)
    records,targets,frozen,tuned,curve,comparisons=train(cache,root)
    source=targets[:48]
    cards=distill(source)
    notes=reflect(cards,LocalModel(args.endpoint,"qwen3-1.7b",42,170,120) if args.reflect else None)
    write_json(root/"notes.json",notes)
    demos=demonstrations(source)
    library=compile_routes(demos)
    write_json(root/"memory.json",dict(cards=cards,demos=demos))
    rows=[]
    overview=[]
    examples=[]
    for domain in ("returns","maintenance","library"):
        indices=[i for i,r in enumerate(records) if r[0]==domain]
        for mode,parsed in zip(MODES,(frozen,tuned,tuned,targets)):
            group=[]
            for i in indices:
                for copy in range(args.copies):
                    seed=40000+i*args.copies+copy
                    job=make_job(seed,i)
                    use=mode=="reused"
                    action=retrieve(cards,job.ticket) if use else "standard"
                    result,events=execute(job,parsed,targets,action,True,library if use else None)
                    reused=any(e.get("reused",False) for e in events)
                    row=dict(domain=domain,mode=mode,seed=seed,instruction=i,
                             exact=int(parsed[i]==targets[i]),skill=action,reused=int(reused),**result[0])
                    group.append(row)
                    if use and copy==0:
                        examples.append(dict(domain=domain,text=records[i][1],gold=targets[i],
                            frozen=frozen[i],updated=tuned[i],layout=job.ticket.layout,
                            pick=events[-1]["pick"],success=row["success"],reused=reused))
            rows.extend(group)
            overview.append(dict(domain=domain,mode=mode,orders=len(group),texts=len(indices),
                exact=sum(parsed[i]==targets[i] for i in indices),
                **{k:round(fmean(x[k] for x in group),6) for k in ("success","loss","reused")}))
            print(overview[-1])
    table(root/"orders.csv",rows)
    table(root/"metrics.csv",overview)
    template=Path(__file__).with_name("evolve.html").read_text(encoding="utf8")
    data=dict(curve=curve,metrics=overview,cards=cards,demos=demos,examples=examples,few=comparisons)
    (root/"index.html").write_text(template.replace("__DATA__",json.dumps(data).replace("</","<\\/")),encoding="utf8")


if __name__=="__main__":
    main()

