"""Deterministic, discrete tabletop environment."""

from collections import deque
from dataclasses import dataclass


CAPACITY = {"source": 3, "buffer": 1, "target": 3}
MAX_ACTIONS = 12


@dataclass(frozen=True)
class Move:
    item: str
    to: str


@dataclass(frozen=True)
class Goal:
    kind: str
    item: str
    value: str


@dataclass(frozen=True)
class Case:
    id: str
    family: str
    instruction: str
    initial: dict[str, list[str]]
    goals: tuple[Goal, ...]


def snapshot(state):
    return {zone: items.copy() for zone, items in state.items()}


def validate_scene(initial, case_id):
    if not isinstance(initial, dict) or initial.keys() != CAPACITY.keys():
        raise ValueError(f"{case_id}: initial state must contain {list(CAPACITY)}")
    if any(type(items) is not list or len(items) > CAPACITY[zone]
           for zone, items in initial.items()):
        raise ValueError(f"{case_id}: invalid stack or exceeded capacity")
    all_items = [item for stack in initial.values() for item in stack]
    if len(all_items) != 3 or any(type(item) is not str or not item for item in all_items) or len(set(all_items)) != 3:
        raise ValueError(f"{case_id}: exactly three unique, named objects are required")
    return all_items


def validate_case(case):
    all_items = validate_scene(case.initial, case.id)
    if not case.goals:
        raise ValueError(f"{case.id}: at least one goal is required")
    for goal in case.goals:
        valid_value = (
            goal.kind == "at" and goal.value in CAPACITY
            or goal.kind == "on" and goal.value in all_items and goal.value != goal.item
        )
        if goal.item not in all_items or not valid_value:
            raise ValueError(f"{case.id}: invalid goal {goal}")


def apply_move(state, move):
    """Return (state, error). A rejected action leaves the input unchanged."""
    source = next((zone for zone, stack in state.items() if move.item in stack), None)
    if source is None:
        return state, {"code": "unknown_item", "item": move.item}
    if move.to not in CAPACITY:
        return state, {"code": "unknown_destination", "destination": move.to}
    if source == move.to:
        return state, {"code": "same_zone", "zone": source}
    stack = state[source]
    if stack[-1] != move.item:
        return state, {"code": "blocked_item", "item": move.item, "above": stack[stack.index(move.item) + 1:]}
    if len(state[move.to]) == CAPACITY[move.to]:
        return state, {"code": "destination_full", "destination": move.to, "occupants": state[move.to].copy()}
    updated = snapshot(state)
    updated[source].pop()
    updated[move.to].append(move.item)
    return updated, None


def goal_results(state, goals):
    checks = []
    for goal in goals:
        if goal.kind == "at":
            passed = goal.item in state[goal.value]
        else:
            passed = any((goal.value, goal.item) in zip(stack, stack[1:]) for stack in state.values())
        checks.append({"kind": goal.kind, "item": goal.item, "value": goal.value, "passed": passed})
    return checks


def legal_moves(state):
    return [Move(stack[-1], destination) for source, stack in state.items() if stack
            for destination in CAPACITY if source != destination and len(state[destination]) < CAPACITY[destination]]


def can_finish(state, goals):
    """Exhaustive benchmark validator, never called by an evaluated planner."""
    return search_plan(state, goals) is not None


def search_plan(state, goals, max_states=None):
    """Breadth-first search from an observed state using the declared goal conditions."""
    def key(current):
        return tuple(tuple(current[zone]) for zone in CAPACITY)

    pending = deque([(state, [])])
    seen = {key(state)}
    expanded = 0
    while pending and (max_states is None or expanded < max_states):
        current, path = pending.popleft()
        expanded += 1
        if all(check["passed"] for check in goal_results(current, goals)):
            return path
        for move in legal_moves(current):
            updated, _ = apply_move(current, move)
            state_id = key(updated)
            if state_id not in seen:
                seen.add(state_id)
                pending.append((updated, [*path, move]))
    return None
