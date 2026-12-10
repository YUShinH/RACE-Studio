"""Plan decoding, tool execution and paired evaluation policies."""

from dataclasses import asdict
import json

from .sim import CAPACITY, MAX_ACTIONS, Case, Goal, Move, apply_move, goal_results, legal_moves, search_plan, snapshot


SEARCH_STATES = 32


class InvalidPlan(ValueError):
    pass


def decode_plan(content):
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError) as error:
        raise InvalidPlan("Expected a JSON object with a moves array.") from error
    if type(data) is not dict or set(data) != {"moves"} or type(data["moves"]) is not list:
        raise InvalidPlan("Expected exactly one field named moves, containing an array.")
    if len(data["moves"]) > MAX_ACTIONS:
        raise InvalidPlan(f"Plan exceeds {MAX_ACTIONS} actions.")
    moves = []
    for action in data["moves"]:
        if (type(action) is not dict or set(action) != {"item", "to"}
                or any(type(value) is not str or not value.strip() for value in action.values())):
            raise InvalidPlan("Each move requires non-empty string fields item and to.")
        moves.append(Move(action["item"], action["to"]))
    return moves


def execute(case, state, answer, attempt):
    frames = []
    failure = None
    moves = []
    parsed = False
    try:
        moves = decode_plan(answer)
        parsed = True
    except InvalidPlan as error:
        failure = {"code": "invalid_plan", "detail": str(error)}
        frames.append({"before": snapshot(state), "after": snapshot(state), "attempt": attempt,
                       "action": None, "failure": failure})
    for index, move in enumerate(moves):
        updated, error = apply_move(state, move)
        failure = {**error, "move_index": index + 1} if error else None
        frames.append({"before": snapshot(state), "after": snapshot(updated), "attempt": attempt,
                       "action": asdict(move), "failure": failure})
        state = updated
        if failure:
            break
    checks = goal_results(state, case.goals)
    missing = [check for check in checks if not check["passed"]]
    if failure is None and missing:
        failure = {"code": "unsatisfied_goals", "goals": missing}
    return {"answer": answer, "parsed": parsed, "moves": [asdict(move) for move in moves], "frames": frames,
            "state": snapshot(state), "checks": checks, "failure": failure, "success": failure is None}


SYSTEM_PROMPT = f"""You plan a robot's tabletop moves. Each zone lists objects from bottom to top.
The robot may move only the top object of a zone to the top of a different zone.
Zone capacities: {json.dumps(CAPACITY)}. An empty list is an empty zone.
Object names are exact. Avoid redundant moves. Satisfy every part of the user's instruction.
Return only JSON: {{"moves":[{{"item":"object_name","to":"zone_name"}}]}}.
Return at most {MAX_ACTIONS} moves. Use no moves only if every goal already holds.
Example: source ["X","Y"], others empty. To move X to target and leave Y on X:
{{"moves":[{{"item":"Y","to":"buffer"}},{{"item":"X","to":"target"}},{{"item":"Y","to":"target"}}]}}"""


def model_prompt(case, method, previous=None, executed=None):
    if method == "self-review":
        return (f"Task: {case.instruction}\nInitial state: {json.dumps(case.initial, ensure_ascii=False)}\n"
                f"Previous answer: {previous}\nCheck all goals. Return a revised JSON plan from the initial state.")
    if method == "feedback":
        state = executed["state"]
        failure = executed["failure"]
        index = failure.get("move_index")
        request = {
            "task": case.instruction,
            "current_state": state,
            "failure": failure,
            "remaining_plan": executed["moves"][index - 1:] if index else [],
            "allowed_first_moves": [asdict(move) for move in legal_moves(state)],
        }
        return ("The task is incomplete. Start from current_state. Pick a legal first move, then complete the task. "
                "Earlier successful moves are already done. Return a non-empty JSON plan.\n"
                + json.dumps(request, ensure_ascii=False))
    return json.dumps({"task": case.instruction, "initial_state": case.initial}, ensure_ascii=False)


def run_repairs(case, initial, planner, method, max_repairs):
    attempts = [initial]
    for index in range(max_repairs):
        prior = attempts[-1]
        if prior["success"]:
            break
        answer = planner(SYSTEM_PROMPT, model_prompt(case, method, prior["answer"], prior))
        state = prior["state"] if method == "feedback" else case.initial
        attempts.append(execute(case, state, answer, index + 1))
    return attempts


def evaluate_case(case, planner, max_repairs):
    answer = planner(SYSTEM_PROMPT, model_prompt(case, "initial"))
    initial = execute(case, case.initial, answer, 0)
    record = {"case": asdict(case), "methods": {
        "initial": [initial],
        "self-review": run_repairs(case, initial, planner, "self-review", max_repairs),
        "feedback": run_repairs(case, initial, planner, "feedback", max_repairs),
    }}
    add_search_recovery(record)
    return record


def add_search_recovery(record):
    """Reuse the exact feedback attempts, adding only a deterministic fallback."""
    case_data = record["case"]
    case = Case(**{**case_data, "goals": tuple(Goal(**goal) for goal in case_data["goals"])})

    def search_attempt(state, index):
        path = search_plan(state, case.goals, max_states=SEARCH_STATES)
        if path is None or len(path) > MAX_ACTIONS:
            return None
        answer = json.dumps({"moves": [asdict(move) for move in path]}, ensure_ascii=False)
        attempt = execute(case, state, answer, index)
        attempt["source"] = "bounded-search"
        return attempt

    attempts = record["methods"]["feedback"].copy()
    latest = attempts[-1]
    if not latest["success"]:
        attempt = search_attempt(latest["state"], len(attempts))
        if attempt is not None:
            attempts.append(attempt)
    record["methods"]["feedback-search"] = attempts
    standalone = search_attempt(case.initial, 0)
    if standalone is None:
        standalone = execute(case, case.initial, '{"moves":[]}', 0)
        standalone["source"] = "bounded-search"
    record["methods"]["search-only"] = [standalone]
