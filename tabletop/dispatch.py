"""Online single-robot dispatch and local, commitment-preserving route repair."""
from dataclasses import dataclass, field
from functools import lru_cache

from .evidence import TOOLS, choose
from .grounded import checks, plan
from .sim import Goal, Move, apply_move, legal_moves
from .stability import edit_distance, stable_plan
from .warehouse import KEYS, start


def cell(layout):
    if isinstance(layout, tuple):
        board = {k:list(v) for k,v in zip(("source","buffer","target"),layout)}
        return board, (), Move("Y","target")
    return [
        (dict(source=["A", "B"], buffer=["Y"], target=["G"]),
         (Goal("before", "Y", "A"), Goal("top", "G", "source")), Move("Y", "target")),
        (dict(source=[], buffer=["A"], target=["B", "Y", "G"]),
         (Goal("top", "Y", "buffer"),), Move("Y", "source")),
        (dict(source=["A", "B"], buffer=[], target=["G", "Y"]),
         (Goal("before", "B", "A"),), Move("B", "target")),
    ][layout]


@lru_cache(512)
def route(layout, pick):
    board, rules, _ = cell(layout)
    return plan(board, (Goal("top", pick, "target"), *rules))


@lru_cache(512)
def repair(layout, pick, shortest):
    board, rules, incident = cell(layout)
    old = route(layout, pick)
    first = old[0]
    board, error = apply_move(board, first)
    assert not error
    candidates = [incident, *legal_moves(board)]
    goals = (Goal("top", pick, "target"), *rules)
    for move in candidates:
        changed, error = apply_move(board, move)
        if error:
            continue
        history = (first.item,)
        path = plan(changed, goals, history)
        if path is None:
            continue
        fallback = False
        if not shortest:
            stable, _ = stable_plan(changed, goals, old[1:], history)
            fallback = stable is None
            if not fallback:
                path = stable
        return move, path, edit_distance(old[1:], path), fallback
    raise RuntimeError("No reachable intervention")


@dataclass
class State:
    board: dict
    belief: object
    quality: str
    gate: str
    bits: list
    log: tuple = ()
    picked: str = ""
    pending: list = field(default_factory=list)
    history: list = field(default_factory=list)
    edits: int = 0
    fallback: bool = False
    cost: float = 0
    end: int = 0
    packed: bool = False


def score(tape, s, target=None):
    t = tape.ticket
    if target is None:
        target = KEYS[t.text]
    correct = s.picked == "AB"[tape.passed ^ int(target[0] == "fail")] and s.gate == target[1]
    late = max(0, s.end - t.due)
    return dict(success=int(correct), wrong_ship=int(not correct and s.gate == "ship"),
                late=int(late > 0), delay=late, verify=s.cost, ask=int("ask" in s.log),
                brier=(s.belief.p - int(tape.passed == 0)) ** 2,
                edits=s.edits, fallback=int(s.fallback), moves=len(s.history),
                loss=s.cost + .8 * late + t.value * (not correct) + .2 * len(s.history))


def run(jobs, policy, parsed, forced=None, trace=False, reliability=None, targets=None, skill=(),
        library=None):
    """Forced maps (ticket id, observation count) to an alternative first action."""
    now, states, events = 0, {}, []
    while any(i not in states or not states[i].end for i in range(len(jobs))):
        ready = []
        for tape in jobs:
            t = tape.ticket
            if t.release > now:
                continue
            if t.id not in states:
                q, gate = parsed[t.text]
                bit = tape.readings[0]
                states[t.id] = State(cell(t.layout)[0], start(t, bit, policy, None if reliability is None else reliability[t.id]), q, gate, [bit])
            if not states[t.id].end:
                ready.append(t)
        if not ready:
            now = min(j.ticket.release for j in jobs if j.ticket.release > now)
            continue
        # Reconsider the queue after every non-preemptible primitive.
        t = min(ready, key=lambda x: (x.release if policy in ("fifo", "single") else x.due, x.id))
        s, tape = states[t.id], jobs[t.id]
        before, old_p, scores = s.board, s.belief.p, {}
        duration, observation, moved, changed = 1, None, None, None
        reused = False
        if not s.picked:
            pick = int(s.belief.p < .5) ^ int(s.quality == "fail")
            def lookup(item):
                cached = (library or {}).get((t.layout, item))
                return cached if cached is not None else route(t.layout, item)
            slack = t.due - now - len(lookup("AB"[pick])) - 3
            action, bit, scores = choose(policy, s.belief, s.log, s.bits, t.value, slack)
            if skill and not s.log:
                action = skill[0]
            elif len(skill) == 2 and len(s.log) == 1 and s.bits[0] != s.bits[1]:
                action = skill[1]
            action = (forced or {}).get((t.id, len(s.log)), action)
            if action not in scores:
                raise ValueError("Unavailable branch")
            if action == "commit":
                s.picked = "AB"[bit ^ int(s.quality == "fail")]
                reused = (t.layout, s.picked) in (library or {})
                s.pending = list(lookup(s.picked))
            else:
                duration, price = TOOLS[action]
                idx = {"scan": 1 + s.log.count("scan"), "weigh": 3, "ask": 4}[action]
                observation = tape.readings[idx]
                s.belief = s.belief.observe(action, observation)
                s.bits.append(observation)
                s.log += (action,)
                s.cost += price
        elif s.pending:
            action = "move"
            moved = s.pending.pop(0)
            s.board, error = apply_move(s.board, moved)
            assert not error
            s.history.append(moved.item)
            if len(s.history) == 1 and tape.incident:
                change, path, s.edits, s.fallback = repair(t.layout, s.picked, policy == "shortest")
                s.board, error = apply_move(s.board, change)
                assert not error
                changed = dict(item=change.item, to=change.to, edits=s.edits,
                               old=[vars(m) for m in s.pending], new=[vars(m) for m in path])
                s.pending = list(path)
        elif not s.packed:
            action = "pack"
            goals = (Goal("top", s.picked, "target"), *cell(t.layout)[1])
            assert all(c["passed"] for c in checks(s.board, goals, s.history))
            s.packed = True
        else:
            action = s.gate
            s.end = now + duration
            s.board = {k: [x for x in v if x != s.picked] for k, v in s.board.items()}
        if trace:
            events.append(dict(i=t.id, at=now, end=now + duration, action=action, p=s.belief.p,
                               prior=old_p, scores=scores, obs=observation, first=s.bits[0],
                               before=before, board=s.board, move=vars(moved) if moved else None,
                               change=changed, pick=s.picked, quality=s.quality, cost=s.cost,
                               n=len(s.log) - int(action in TOOLS)))
        now += duration
        if trace and action == "commit" and library is not None:
            events[-1]["reused"] = reused
    return [score(tape, states[tape.ticket.id], None if targets is None else targets[tape.ticket.text])
            for tape in jobs], events
