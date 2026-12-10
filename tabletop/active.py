"""Active sensing followed by commitment-preserving tabletop plan repair."""

import argparse
import csv
from dataclasses import asdict
from functools import lru_cache
import json
from pathlib import Path
import sys

from .__main__ import positive, write_json
from .active_cases import Task, orders, worlds
from .ground_cases import Intervention
from .grounded import checks, export_results, plan, rollout
from .llm import InferenceError, LocalModel
from .sim import CAPACITY, Case, Goal, apply_move
from .stability import REPAIR_BUDGET, edit_distance, stable_plan


POLICIES = ("guess", "scan-first", "ask-first", "adaptive")
TASK_SCHEMA = {"type": "object", "required": ["selector", "destination"], "additionalProperties": False,
               "properties": {"selector": {"enum": ["recheck", "dispatch"]},
                              "destination": {"enum": list(CAPACITY)}}}


def ground(instruction, model=None):
    if model is not None:
        content = model.complete(
            "Translate a warehouse order to selector and destination JSON. Awaiting recheck means recheck; "
            "cleared for dispatch means dispatch. Intake means source, staging means buffer, shipping means target.",
            instruction, TASK_SCHEMA,
        )
        try:
            data = json.loads(content)
            task = Task(**data)
        except (ValueError, TypeError) as error:
            raise ValueError(f"Invalid language grounding: {content[:100]}") from error
    else:
        text = instruction.lower()
        selectors = [name for name, phrase in (("recheck", "awaiting recheck"), ("dispatch", "cleared for dispatch")) if phrase in text]
        destinations = [zone for zone, phrase in (("source", "intake"), ("buffer", "staging"), ("target", "shipping")) if phrase in text]
        if len(selectors) != 1 or len(destinations) != 1:
            raise ValueError(f"Cannot ground order: {instruction}")
        task = Task(selectors[0], destinations[0])
    if (not isinstance(task.selector, str) or not isinstance(task.destination, str)
            or task.selector not in {"recheck", "dispatch"} or task.destination not in CAPACITY):
        raise ValueError(f"Unknown selector or destination: {task}")
    return task


def goals_for(task, chosen, order):
    return (Goal("at", chosen, task.destination), *order.commitments)


def true_item(world):
    return next(item for item, label in world.labels.items() if label == world.task.selector)


def decide(order, candidates, observed, routes, policy, max_risk=1.0):
    """Return the next action using only public priors, scene and observations."""
    available = tuple(item for item in candidates if item in order.scans and item not in observed)
    possible = tuple(item for item in candidates if routes[item] is not None)
    if not possible:
        return "stop", None
    weights = dict(zip(order.candidates, order.priors))
    if len(candidates) == 1:
        return "commit", candidates[0]
    if policy == "guess":
        return "commit", max(possible, key=weights.__getitem__)
    if policy == "ask-first":
        return "ask", None
    if policy == "scan-first":
        return ("scan", available[0]) if available else ("ask", None)

    @lru_cache(maxsize=None)
    def optimal(belief, scans):
        total = sum(weights[item] for item in belief)
        probability = {item: weights[item] / total for item in belief}
        viable = [item for item in belief if routes[item] is not None]
        if not viable:
            return order.error_cost, "stop", None
        options = [(len(routes[item]) + order.error_cost * (1 - probability[item]), "commit", item)
                   for item in viable if 1 - probability[item] <= max_risk]
        if len(belief) > 1:
            fail_cost = order.error_cost
            ask = order.ask_cost + sum(probability[item] * (len(routes[item]) if routes[item] is not None else fail_cost)
                                       for item in belief)
            options.append((ask, "ask", None))
            for item in scans:
                if item not in belief:
                    continue
                yes = optimal((item,), ())[0]
                no_belief = tuple(other for other in belief if other != item)
                remaining = tuple(other for other in scans if other != item)
                no = optimal(no_belief, remaining)[0]
                options.append((order.scans[item] + probability[item] * yes + (1 - probability[item]) * no,
                                "scan", item))
        return min(options, key=lambda option: option[0])

    _, action, target = optimal(candidates, available)
    return action, target


def sense(world, task, policy, max_risk=1.0):
    order = world.order
    board, history, observations, frames = order.initial, [], [], []
    belief, observed = order.candidates, set()
    cost = 0.0
    while belief:
        routes = {item: plan(board, goals_for(task, item, order), history) for item in belief}
        prefix = [route[0] for route in routes.values() if route]
        # Advance without committing only if every live hypothesis shares the action
        # and this move exposes a previously unseen relevant label.
        if (policy == "adaptive" and len(belief) > 1 and len(prefix) == len(belief) and len(set(prefix)) == 1
                and (visible := order.reveal_after.get(prefix[0].item)) in belief and visible not in observed):
            move = prefix[0]
            updated, error = apply_move(board, move)
            if error:
                raise ValueError(f"Shared move failed: {error}")
            history.append(move.item)
            found = world.labels[visible] == task.selector
            next_belief = (visible,) if found else tuple(item for item in belief if item != visible)
            observation = {"type": "shared-move", "item": move.item, "reading": visible, "positive": found,
                           "before": list(belief), "after": list(next_belief), "cost": 0}
            frames.append({"before": board, "after": updated, "action": asdict(move), "history": history.copy(),
                           "failure": None, "closed": [], "evidence": observation})
            board, belief = updated, next_belief
            observed.add(visible)
            observations.append(observation)
            continue
        action, item = decide(order, belief, observed, routes, policy, max_risk)
        if action in {"commit", "stop"}:
            return board, history, frames, observations, cost, item, routes.get(item)
        if action == "ask":
            next_belief, price = (true_item(world),), order.ask_cost
            found = None
        else:
            found, price = world.labels[item] == task.selector, order.scans[item]
            next_belief = (item,) if found else tuple(other for other in belief if other != item)
            observed.add(item)
        observation = {"type": action, "item": item, "reading": item, "positive": found,
                       "before": list(belief), "after": list(next_belief), "cost": price}
        observations.append(observation)
        frames.append({"before": board, "after": board, "action": None, "history": history.copy(),
                       "failure": None, "closed": [], "evidence": observation})
        cost += price
        belief = next_belief
    return board, history, frames, observations, cost, None, None


def execute_world(world, task, sensed, method):
    order = world.order
    board, history, evidence_frames, observations, cost, chosen, route = sensed
    truth = true_item(world)
    actual_goals = goals_for(world.task, truth, order)
    planned_goals = goals_for(task, chosen, order) if chosen else ()
    case = Case(order.id, "active", order.instruction, board, actual_goals)
    event = None
    if order.disturbance and route and len(route) > order.after_commit:
        # The same external operation is injected after the same committed prefix
        # for both repair methods. Some candidate routes do not expose the event.
        checkpoint = board
        for action in route[:order.after_commit]:
            checkpoint, _ = apply_move(checkpoint, action)
        _, error = apply_move(checkpoint, order.disturbance)
        if not error:
            event = Intervention(case, order.disturbance, len(history) + order.after_commit)
    repair = {"edit_distance": None, "expanded": None, "budget_exhausted": False}

    def repairer(current, targets, old, executed, closed):
        if method == "stable":
            revised, expanded = stable_plan(current, targets, old, executed, closed)
            repair["expanded"] = expanded
            repair["budget_exhausted"] = expanded >= REPAIR_BUDGET and revised is None
            if repair["budget_exhausted"]:
                revised = plan(current, targets, executed, closed)
        else:
            revised = plan(current, targets, executed, closed)
        if revised is not None:
            repair["edit_distance"] = edit_distance(old, revised)
        return revised

    attempt = rollout(case, planned_goals, route, event, prior_history=history, repairer=repairer)
    attempt["frames"] = evidence_frames + attempt["frames"]
    attempt["evidence"] = observations
    attempt["selection"] = chosen
    attempt["correct_selection"] = chosen == truth
    attempt["evidence_cost"] = cost
    attempt["repair"] = repair
    attempt["contract_kept"] = all(check["passed"] for check in checks(attempt["state"], order.commitments, attempt["history"]))
    attempt["success"] = attempt["success"] and chosen == truth
    if not attempt["success"] and attempt["failure"] is None:
        attempt["failure"] = {"code": "wrong_binding"}
    return attempt


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def metrics(episodes):
    rows = []
    total = sum(row["weight"] for row in episodes)
    for policy in POLICIES:
        pairs = [(row, row["policies"][policy]) for row in episodes]
        weighted = lambda f: round(sum(row["weight"] * f(attempt) for row, attempt in pairs) / total, 4)
        rows.append({"policy": policy, "worlds": len(pairs),
                     "wrong_targets": sum(not attempt["correct_selection"] for _, attempt in pairs),
                     "weighted_success": weighted(lambda a: a["success"]),
                     "weighted_evidence_cost": weighted(lambda a: a["evidence_cost"]),
                     "weighted_asks": weighted(lambda a: sum(step["type"] == "ask" for step in a["evidence"])),
                     "weighted_scans": weighted(lambda a: sum(step["type"] == "scan" for step in a["evidence"])),
                     "weighted_robot_moves": weighted(lambda a: a["actions"]),
                     "weighted_total_cost": round(sum(row["weight"] * (a["actions"] + a["evidence_cost"]
                                                + row["error_cost"] * (not a["success"])) for row, a in pairs) / total, 4)})
    return rows


def evaluate(tasks, max_risk=1.0):
    episodes, pairs = [], []
    for world in worlds():
        order, truth = world.order, true_item(world)
        task = tasks[order.id]
        paths = {policy: sense(world, task, policy, max_risk) for policy in POLICIES}
        results = {policy: execute_world(world, task, path, "stable") for policy, path in paths.items()}
        longest = results["adaptive"]
        shortest = execute_world(world, task, paths["adaptive"], "shortest")
        case = Case(order.id + "-" + truth, "active", order.instruction, order.initial, goals_for(world.task, truth, order))
        episodes.append({"id": case.id, "truth": truth, "weight": world.weight, "error_cost": order.error_cost,
                         "task": asdict(task), "policies": results})
        case_number = order.candidates.index(truth) + 1
        pairs.append({"case": {**asdict(case), "title": f"{order.title} · 样本 {case_number}", "active": True,
                               "candidates": list(order.candidates), "commitments": [asdict(goal) for goal in order.commitments],
                               "briefing": order.instruction, "comparison": {"open-loop": "最短重规划", "replan": "承诺感知修复"}},
                      "methods": {"open-loop": [shortest], "replan": [longest]}})
    return episodes, pairs


def repair_metrics(pairs):
    rows = []
    for record in pairs:
        left, right = (record["methods"][method][0] for method in ("open-loop", "replan"))
        if not any("event" in frame for frame in right["frames"]):
            continue
        rows.append({"world": record["case"]["id"], "shortest_success": left["success"],
                     "stable_success": right["success"], "shortest_edits": left["repair"]["edit_distance"],
                     "stable_edits": right["repair"]["edit_distance"], "shortest_robot_moves": left["actions"],
                     "stable_robot_moves": right["actions"], "stable_contract_kept": right["contract_kept"],
                     "stable_expanded": right["repair"]["expanded"], "budget_exhausted": right["repair"]["budget_exhausted"]})
    return rows


def risk_bound(value):
    risk = float(value)
    if not 0 <= risk <= 1:
        raise argparse.ArgumentTypeError("risk must be between 0 and 1")
    return risk


def guard_grounding(instruction, proposed):
    """Check model output against explicit domain terms when they are unambiguous."""
    try:
        explicit = ground(instruction)
    except ValueError:
        return proposed, []
    changes = [field for field in ("selector", "destination") if getattr(proposed, field) != getattr(explicit, field)]
    return explicit, changes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/active"))
    parser.add_argument("--live", action="store_true", help="use the local LLM to ground public work orders")
    parser.add_argument("--grounding-guard", action="store_true", help="check live goals against explicit domain terms")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="qwen3-1.7b")
    parser.add_argument("--timeout", type=positive, default=120)
    parser.add_argument("--max-risk", type=risk_bound, default=1.0, help="posterior wrong-target cap for adaptive commitments")
    args = parser.parse_args()
    if args.grounding_guard and not args.live:
        parser.error("--grounding-guard requires --live")
    try:
        if (args.out / "episodes.json").exists():
            raise ValueError("Choose a fresh --out directory.")
        model = LocalModel(args.endpoint, args.model, 42, 96, args.timeout) if args.live else None
        work = orders()
        compiled = {instruction: ground(instruction, model) for instruction in dict.fromkeys(order.instruction for order in work)}
        verified = {instruction: guard_grounding(instruction, proposed) if args.grounding_guard else (proposed, [])
                    for instruction, proposed in compiled.items()}
        tasks = {order.id: verified[order.instruction][0] for order in work}
        episodes, pairs = evaluate(tasks, args.max_risk)
        args.out.mkdir(parents=True, exist_ok=True)
        write_json(args.out / "episodes.json", {"inference": asdict(model) if model else None,
                                                "grounding_guard": args.grounding_guard,
                                                "max_risk": args.max_risk, "episodes": episodes})
        write_csv(args.out / "policy_metrics.csv", metrics(episodes))
        reference = {world.order.id: world.task for world in worlds()}
        write_csv(args.out / "grounding_metrics.csv", [
            {"order": order.id, "raw_exact": compiled[order.instruction] == reference[order.id],
             "selector_correct": tasks[order.id].selector == reference[order.id].selector,
             "destination_correct": tasks[order.id].destination == reference[order.id].destination,
             "exact": tasks[order.id] == reference[order.id], "guard_changed": "+".join(verified[order.instruction][1])}
            for order in work
        ])
        repairs = repair_metrics(pairs)
        if repairs:
            write_csv(args.out / "repair_metrics.csv", repairs)
        export_results(args.out, {"mode": "active-live" if model else "active-offline", "records": pairs})
        print(f"Workbench: {(args.out / 'workbench.html').resolve()}")
        return 0
    except (InferenceError, OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
