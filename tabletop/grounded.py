"""Ground natural-language tasks and replan after an external move."""

from collections import deque
from dataclasses import asdict
import argparse
import csv
import json
from pathlib import Path
import re
import sys

from .__main__ import positive, write_json, write_replay
from .ground_cases import Intervention, gallery_cases, intervention_cases, placement_cases
from .llm import InferenceError, LocalModel
from .sim import CAPACITY, Case, Goal, Move, apply_move, goal_results, legal_moves, snapshot, validate_scene


STATE_BUDGET = 256
GOAL_SCHEMA = {
    "type": "object", "required": ["goals"], "additionalProperties": False,
    "properties": {"goals": {"type": "array", "minItems": 1, "maxItems": 5, "items": {
        "type": "object", "required": ["kind", "item", "value"], "additionalProperties": False,
        "properties": {"kind": {"enum": ["at", "on", "before"]},
                       "item": {"type": "string"}, "value": {"type": "string"}},
    }}},
}
GROUND_PROMPT = """Translate a tabletop instruction to goal predicates, not moves.
Stacks list objects bottom to top. Resolve references using the INITIAL stacks.
Use exact object names. intake = source; staging = buffer; shipping = target.
at(object, zone): the object must finish in that zone.
on(object, support): the object must finish directly on that support.
before(object, other): first robot move of object must precede first robot move of other.
Use before only for an explicit ordering instruction. Include all explicitly requested final conditions.
Output JSON only. Example: "Leave parcel on crate" -> {"goals":[{"kind":"on","item":"parcel","value":"crate"}]}."""


def decode_goals(data, state):
    items = {item for stack in state.values() for item in stack}
    if not isinstance(data, dict) or set(data) != {"goals"} or type(data["goals"]) is not list:
        raise ValueError("Expected a JSON object containing a goals list")
    if not 1 <= len(data["goals"]) <= 5:
        raise ValueError("Expected one to five goal predicates")
    goals = []
    for entry in data["goals"]:
        if not isinstance(entry, dict) or set(entry) != {"kind", "item", "value"}:
            raise ValueError("Each predicate needs kind, item and value")
        if not all(isinstance(value, str) for value in entry.values()):
            raise ValueError("Predicate fields must be strings")
        goal = Goal(**entry)
        if goal.item not in items or not (
            goal.kind == "at" and goal.value in CAPACITY
            or goal.kind in {"on", "before"} and goal.value in items and goal.item != goal.value
        ):
            raise ValueError(f"Unknown object, zone or relation in {goal}")
        if goal not in goals:
            goals.append(goal)
    return tuple(goals)


def scene_schema(state):
    items = [item for zone in CAPACITY for item in state[zone]]
    variants = []
    for kind in ("at", "on", "before"):
        variants.append({
            "type": "object", "required": ["kind", "item", "value"], "additionalProperties": False,
            "properties": {"kind": {"const": kind}, "item": {"enum": items},
                           "value": {"enum": list(CAPACITY) if kind == "at" else items}},
        })
    return {"type": "object", "required": ["goals"], "additionalProperties": False,
            "properties": {"goals": {"type": "array", "minItems": 1, "maxItems": 5, "items": {"oneOf": variants}}}}


def with_model(model, instruction, state, constrained=False):
    request = json.dumps({"instruction": instruction, "initial_stacks": state}, ensure_ascii=False)
    return model.complete(GROUND_PROMPT, request, scene_schema(state) if constrained else GOAL_SCHEMA)


def with_rules(instruction, state):
    items = {item for stack in state.values() for item in stack}
    aliases = {"target": "target", "shipping": "target", "source": "source", "intake": "source",
               "buffer": "buffer", "staging": "buffer"}

    def resolve(text):
        if text in items:
            return text
        pair = re.fullmatch(r"the (?:object|box) directly (above|beneath) (\w+)", text)
        if pair:
            side, anchor = pair.groups()
            for stack in state.values():
                if anchor in stack:
                    offset = stack.index(anchor) + (1 if side == "above" else -1)
                    return stack[offset] if 0 <= offset < len(stack) else None
        top = re.fullmatch(r"the topmost (?:object|parcel|box) in the (\w+) stack", text)
        if top and (zone := aliases.get(top[1])) and state[zone]:
            return state[zone][-1]
        return None

    goals = []
    supported = re.split(r"\s+(?:and|then)\s+|[.!?]\s*", instruction.lower().strip())
    for clause in filter(None, supported):
        clause = re.sub(r"^finish with ", "", clause)
        explicit_order = re.fullmatch(r"move (\w+) before (\w+)", clause)
        if explicit_order and all(item in items for item in explicit_order.groups()):
            goals.append(Goal("before", *explicit_order.groups()))
            continue
        match = re.fullmatch(r"(?:(?:move|put|place|send|transfer|keep|leave) )?(.+?) (to|in|on) (\w+)", clause)
        if match:
            subject, relation, value = match.groups()
            item = resolve(subject.removesuffix(" back"))
            if item and relation == "on" and value in items:
                goals.append(Goal("on", item, value))
            elif item and relation in {"to", "in"} and value in aliases:
                goals.append(Goal("at", item, aliases[value]))
    return json.dumps({"goals": [asdict(goal) for goal in goals]})


def checks(state, goals, history):
    result = goal_results(state, (goal for goal in goals if goal.kind not in ("before", "top")))
    for goal in goals:
        if goal.kind == "top":
            result.append({**asdict(goal), "passed": state[goal.value][-1:] == [goal.item]})
    for goal in goals:
        if goal.kind == "before":
            passed = goal.item in history and goal.value in history and history.index(goal.item) < history.index(goal.value)
            result.append({**asdict(goal), "passed": passed})
    return result


def plan(state, goals, history=(), closed=()):
    """BFS over scene and first-move history. External moves are not robot actions."""
    order = [goal for goal in goals if goal.kind == "before"]
    tracked = {item for goal in order for item in (goal.item, goal.value)}
    initial_order = tuple(dict.fromkeys(item for item in history if item in tracked))

    def key(board, moved):
        return tuple(tuple(board[zone]) for zone in CAPACITY), moved

    pending = deque([(state, initial_order, [])])
    seen = {key(state, initial_order)}
    remaining = STATE_BUDGET
    while pending and remaining:
        board, moved, route = pending.popleft()
        remaining -= 1
        if all(check["passed"] for check in checks(board, goals, moved)):
            return route
        for action in legal_moves(board):
            if action.to in closed:
                continue
            if any(action.item == goal.value and goal.item not in moved for goal in order):
                continue
            updated, _ = apply_move(board, action)
            progress = moved + (action.item,) if action.item in tracked and action.item not in moved else moved
            marker = key(updated, progress)
            if marker not in seen:
                seen.add(marker)
                pending.append((updated, progress, [*route, action]))
    return None


def rollout(case, goals, route, event=None, replan=False, prior_history=(), repairer=None):
    board = snapshot(case.initial)
    frames, history = [], list(prior_history)
    error = {"code": "no_route"} if route is None else None
    remaining = deque(route or [])
    original = [asdict(move) for move in remaining]
    closed = ()
    while remaining:
        action = remaining.popleft()
        if action.to in closed:
            updated, error = board, {"code": "zone_closed", "zone": action.to}
        else:
            updated, error = apply_move(board, action)
        if error is None:
            history.append(action.item)
        frames.append({"before": board, "after": updated, "action": asdict(action), "attempt": 0,
                       "history": history.copy(), "failure": error, "closed": list(closed)})
        board = updated
        if error:
            break
        if event and len(history) == event.after:
            changed = board
            if event.move:
                changed, event_error = apply_move(board, event.move)
                if event_error:
                    raise ValueError(f"{case.id}: invalid intervention at shared checkpoint: {event_error}")
            if event.close_zone:
                closed = (event.close_zone,)
            before_suffix = list(remaining)
            if repairer:
                revised = repairer(changed, goals, before_suffix, history, closed)
            else:
                revised = plan(changed, goals, history, closed) if replan else before_suffix.copy()
            frames.append({"before": board, "after": changed, "action": asdict(event.move) if event.move else None,
                           "attempt": 0, "history": history.copy(), "failure": None, "closed": list(closed), "event": {
                               "kind": "relocation" if event.move else "closure", "zone": event.close_zone,
                               "old": [asdict(move) for move in before_suffix],
                               "new": [asdict(move) for move in revised] if revised is not None else None,
                           }})
            board = changed
            if revised is None:
                error = {"code": "no_route"}
                break
            remaining = deque(revised)
    reference = checks(board, case.goals, history)
    if error is None and not all(check["passed"] for check in reference):
        error = {"code": "unsatisfied_goals"}
    return {"answer": json.dumps({"goals": [asdict(goal) for goal in goals], "moves": original}, ensure_ascii=False, indent=2),
            "frames": frames, "state": board, "history": history, "checks": reference,
            "failure": error, "success": error is None, "actions": len(history)}


def read_goals(answer, state):
    try:
        return decode_goals(json.loads(answer), state), None
    except ValueError as error:
        return (), str(error)


def grounded_attempt(case, answer):
    goals, issue = read_goals(answer, case.initial)
    attempt = rollout(case, goals, plan(case.initial, goals) if goals else None)
    gold, predicted = set(case.goals), set(goals)
    attempt["grounding"] = {"predicted": [asdict(goal) for goal in goals], "valid": issue is None,
                            "issue": issue, "raw": answer, "exact": gold == predicted,
                            "tp": len(gold & predicted), "fp": len(predicted - gold), "fn": len(gold - predicted),
                            "focus_correct": case.goals[0] in predicted}
    return attempt


def custom_task(path, model):
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    required = {"instruction", "initial"}
    if not isinstance(data, dict) or not required <= data.keys() <= required | {"intervention"}:
        raise ValueError("Task file requires instruction and initial, with an optional intervention.")
    instruction, initial = data["instruction"], data["initial"]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Task instruction must be non-empty text.")
    items = validate_scene(initial, path.stem)
    event = data.get("intervention")
    if "intervention" in data:
        if (not isinstance(event, dict) or set(event) != {"after", "item", "to"}
                or type(event["after"]) is not int or event["after"] < 1
                or event["item"] not in items or not isinstance(event["to"], str) or event["to"] not in CAPACITY):
            raise ValueError("Intervention requires a positive after count, a known item and a valid zone.")
    answer = with_model(model, instruction, initial, constrained=True)
    goals, issue = read_goals(answer, initial)
    case = Case(path.stem, "custom-grounded", instruction, initial, goals)
    spec = Intervention(case, Move(event["item"], event["to"]), event["after"]) if event else None
    attempt = rollout(case, goals, plan(initial, goals) if goals else None, event=spec, replan=True)
    if spec:
        attempt["intervention_applied"] = any("event" in frame for frame in attempt["frames"])
    attempt["grounding"] = {"predicted": [asdict(goal) for goal in goals], "issue": issue, "raw": answer}
    return {"case": asdict(case), "methods": {"llm-schema": [attempt]}}


def run_event(spec):
    case = spec.case
    route = plan(case.initial, case.goals)
    if route is None or len(route) <= spec.after:
        raise ValueError(f"{case.id}: no remaining route at the intervention checkpoint")
    return {"case": {**asdict(case), "id": "event-" + case.id, "family": "intervention",
                     "title": spec.title, "briefing": spec.briefing, "recoverable": spec.recoverable}, "methods": {
        "open-loop": [rollout(case, case.goals, route, spec)],
        "replan": [rollout(case, case.goals, route, spec, replan=True)],
    }}


def summarize(records):
    methods = dict.fromkeys(method for record in records for method in record["methods"])
    for method in methods:
        attempts = [record["methods"][method][0] for record in records if method in record["methods"]]
        grounding = [attempt["grounding"] for attempt in attempts if "exact" in attempt.get("grounding", {})]
        tp, fp, fn = (sum(row[key] for row in grounding) for key in ("tp", "fp", "fn"))
        successful = [row for row in attempts if row["success"]]
        extra_moves = [
            row["actions"] - len(frame["history"]) - len(frame["event"]["old"])
            for row in successful for frame in row["frames"] if "event" in frame
        ]
        yield {"method": method, "cases": len(attempts), "successes": len(successful),
               "exact_goals": sum(row["exact"] for row in grounding) if grounding else None,
               "focus_predicate_correct": sum(row["focus_correct"] for row in grounding) if grounding else None,
               "goal_micro_f1": 2 * tp / (2 * tp + fp + fn) if grounding and tp + fp + fn else None,
               "robot_moves": sum(row["actions"] for row in attempts),
               "mean_moves_on_success": sum(row["actions"] for row in successful) / len(successful) if successful else None,
               "mean_extra_moves_on_recovery": sum(extra_moves) / len(extra_moves) if extra_moves else None,
               "model_calls": len(attempts) if method in {"llm", "llm-schema"} else 0,
               "invalid_goals": sum(not row["valid"] for row in grounding) if grounding else None}


def export_results(out, data):
    rows = list(summarize(data["records"]))
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(out / "traces.json", data)
    write_replay(out / "replay.html", data)
    pairs = [record for record in data["records"] if "open-loop" in record["methods"]]
    if pairs:
        template = Path(__file__).with_name("workbench.html").read_text(encoding="utf-8")
        script = Path(__file__).with_name("workbench.js").read_text(encoding="utf-8")
        payload = json.dumps(pairs, ensure_ascii=False).replace("<", "\\u003c")
        content = template.replace("__WORKBENCH_SCRIPT__", script, 1).replace("__WORKBENCH_TRACE__", payload, 1)
        (out / "workbench.html").write_text(content, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("demo", "evaluate", "task", "gallery"))
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen3-1.7b")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=positive, default=256)
    parser.add_argument("--timeout", type=positive, default=120)
    parser.add_argument("--limit", type=positive, help="limit language cases for a smoke test")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--scenario", type=Path, help="instruction and initial scene JSON for task mode")
    args = parser.parse_args()
    if (args.mode == "task") != bool(args.scenario):
        parser.error("Provide --scenario in task mode only.")
    out = args.out or Path("runs") / f"grounded-{args.mode}"
    try:
        if any((out / filename).exists() for filename in ("traces.json", "summary.csv", "replay.html")):
            raise ValueError("Choose a fresh --out directory.")
        out.mkdir(parents=True, exist_ok=True)
        model = LocalModel(args.endpoint, args.model, args.seed, args.max_tokens, args.timeout)
        records = []
        if args.mode == "evaluate":
            for case in placement_cases()[:args.limit]:
                oracle = json.dumps({"goals": [asdict(goal) for goal in case.goals]})
                rule = with_rules(case.instruction, case.initial)
                response = with_model(model, case.instruction, case.initial)
                constrained = with_model(model, case.instruction, case.initial, constrained=True)
                records.append({"case": asdict(case), "methods": {
                    "rules": [grounded_attempt(case, rule)], "llm": [grounded_attempt(case, response)],
                    "llm-schema": [grounded_attempt(case, constrained)],
                    "oracle": [grounded_attempt(case, oracle)],
                }})
                status = " ".join(f"{name}={attempts[0]['success']}" for name, attempts in records[-1]["methods"].items())
                print(f"{case.id}: {status}", flush=True)
        if args.mode == "task":
            records.append(custom_task(args.scenario, model))
        elif args.mode == "gallery":
            records.extend(run_event(spec) for spec in gallery_cases())
        else:
            records.extend(run_event(spec) for spec in intervention_cases())
        mode = {"evaluate": "grounded-live", "demo": "grounded-demo", "task": "grounded-task", "gallery": "grounded-demo"}[args.mode]
        data = {"mode": mode, "inference": asdict(model) if args.mode in {"evaluate", "task"} else None,
                "search_state_budget": STATE_BUDGET, "records": records}
        export_results(out, data)
        page = "workbench.html" if args.mode == "gallery" else "replay.html"
        print(f"Replay: {(out / page).resolve()}")
        return 0
    except (InferenceError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

