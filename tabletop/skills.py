"""Distill verified return-handling lessons and execute them in shared action spaces."""
from dataclasses import replace
from statistics import fmean
import re

from .adapt import LABELS
from .dispatch import run, cell
from .sim import Goal, Move, apply_move
from .grounded import checks
from .warehouse import generate

# A macro specifies a first check and an optional fallback on disagreement.
MACROS = {"standard": (), "repeat": ("scan",), "weigh": ("weigh",),
          "consult": ("ask",), "cross-check": ("weigh","ask"), "release": ("commit",)}
PHRASES = {"standard":"follow the usual planner", "repeat":"scan again",
           "weigh":"weigh first", "consult":"ask the operator first",
           "cross-check":"weigh first and ask the operator if readings disagree",
           "release":"lock the item immediately"}


def context(ticket):
    return ("high" if ticket.value >= 100 else "low",
            "high" if ticket.sticky >= .5 else "low")


def lesson(key, action):
    return f"When error cost is {key[0]} and repeat dependence is {key[1]}, {PHRASES[action]}."


def compile_lesson(sentence):
    # Only approved actions can be run. Arbitrary text never becomes code.
    m = re.fullmatch(r"When error cost is (high|low) and repeat dependence is (high|low), (.+)\.", sentence)
    if not m or m[3] not in PHRASES.values():
        raise ValueError("Unrecognized lesson")
    return (m[1],m[2]), next(k for k,v in PHRASES.items() if v==m[3])


def make_job(seed, index):
    # Use a single released ticket for paired transfer, independent of language labels.
    job=generate(seed, 2+seed%4)[0]
    return replace(job,ticket=replace(job.ticket,text=index))


def execute(job, parsed, targets, action, trace=False, library=None):
    return run([job], "race", parsed, trace=trace, targets=targets,
               skill=MACROS[action],library=library)


def mine(begin, count, targets):
    groups={}
    for seed in range(begin,begin+count):
        job=make_job(seed, (seed//4)%48)
        stats=groups.setdefault(context(job.ticket),{k:[] for k in MACROS})
        for name in MACROS:
            result,_=execute(job,targets,targets,name)
            stats[name].append(result[0])
    return groups


def distill(targets):
    train=mine(10000,1600,targets)
    validation=mine(20000,800,targets)
    cards=[]
    for key,stats in sorted(train.items()):
        def avg(group,action):
            return fmean(x["loss"] for x in group[action])
        winner=min(stats,key=lambda a:avg(stats,a))
        val=validation[key]
        gain=avg(val,"standard")-avg(val,winner)
        approved=winner!="standard" and gain>0 and len(val[winner])>=30
        chosen=winner if approved else "standard"
        errors=sum(1-x["success"] for x in stats["repeat"])
        cards.append(dict(sentence=lesson(key,chosen), candidate=winner, approved=approved,
                          train_n=len(stats[winner]), validation_n=len(val[winner]),
                          repeat_errors=errors, gain=gain, train={a:avg(stats,a) for a in stats},
                          validation={a:avg(val,a) for a in val},
                          explanation=f"历史退货任务中，先复扫后继续规划出现 {errors}/{len(stats[winner])} 次错单。"
                          f"训练集最低损失方案为 {winner}，在独立验证集上相对原规划器每单节省 {gain:.2f}。"
                          + ("通过验证，允许迁移。" if approved else "未获得独立正收益，沿用原策略。")))
    return cards


def retrieve(cards,ticket):
    for card in cards:
        key,action=compile_lesson(card["sentence"])
        if key==context(ticket) and card["approved"] and action==card["candidate"]:
            return action
    return "standard"


ZONES={"source":"intake","buffer":"buffer","target":"handoff"}


def demonstrations(targets):
    """Distill only correct, uninterrupted source traces into executable instructions."""
    routes={}
    for seed in range(30000,30400):
        job=make_job(seed,seed%48)
        result,events=execute(job,targets,targets,"standard",True)
        if not result[0]["success"] or any(e["change"] for e in events):
            continue
        key=job.ticket.layout,events[-1]["pick"]
        steps=[f"Move {e['move']['item']} to {ZONES[e['move']['to']]}."
               for e in events if e["move"]]
        if key not in routes:
            routes[key]=dict(layout=key[0],pick=key[1],steps=steps,seed=seed,support=0)
        if steps==routes[key]["steps"]:
            routes[key]["support"]+=1
    return list(routes.values())


def compile_routes(demos):
    """Parse controlled language and replay every step against the receiving layout."""
    library={}
    for d in demos:
        layout,pick=d["layout"],d["pick"]
        if layout not in range(3) or pick not in ("A","B") or d["support"]<2:
            continue
        board,rules,_=cell(layout)
        path=[]
        for line in d["steps"]:
            match=re.fullmatch(r"Move ([ABYG]) to (intake|buffer|handoff)\.",line)
            if not match:
                break
            move=Move(match[1],next(k for k,v in ZONES.items() if v==match[2]))
            board,error=apply_move(board,move)
            if error:
                break
            path.append(move)
        else:
            goals=(Goal("top",pick,"target"),*rules)
            if all(c["passed"] for c in checks(board,goals,[m.item for m in path])):
                library[layout,pick]=tuple(path)
    return library

