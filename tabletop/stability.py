"""Repair an executable suffix while minimizing changes to its published actions."""

from heapq import heappop, heappush
from itertools import count

from .grounded import checks
from .sim import CAPACITY, apply_move, legal_moves


REPAIR_BUDGET = 12_000


def edit_distance(old, new):
    """Insertion/deletion distance. Replacing an action costs two edits."""
    row = list(range(len(new) + 1))
    for i, action in enumerate(old, 1):
        previous, row = row, [i]
        for j, candidate in enumerate(new, 1):
            row.append(previous[j - 1] if action == candidate else min(previous[j], row[-1]) + 1)
    return row[-1]


def stable_plan(state, goals, old, history=(), closed=(), budget=REPAIR_BUDGET):
    """Dijkstra over (scene, order history, original suffix offset).

    Goal predicates are hard. Minimize edits first, then executed moves.
    A bounded search can end without a result even when a solution exists.
    """
    constraints = [goal for goal in goals if goal.kind == "before"]
    tracked = {item for goal in constraints for item in (goal.item, goal.value)}
    first_moves = tuple(dict.fromkeys(item for item in history if item in tracked))
    counter = count()
    queue, best = [], {}

    def push(board, order, offset, edits, path):
        key = tuple(tuple(board[zone]) for zone in CAPACITY), order, offset
        score = edits, len(path)
        if key not in best or score < best[key]:
            best[key] = score
            heappush(queue, (score, next(counter), key, board, order, offset, path))

    push(state, first_moves, 0, 0, [])
    expanded = 0
    while queue and expanded < budget:
        score, _, key, board, order, offset, path = heappop(queue)
        if score != best[key]:
            continue
        expanded += 1
        if offset == len(old) and all(check["passed"] for check in checks(board, goals, order)):
            return path, expanded
        edits, _ = score
        if offset < len(old):
            push(board, order, offset + 1, edits + 1, path)
        for action in legal_moves(board):
            if action.to in closed or any(action.item == goal.value and goal.item not in order for goal in constraints):
                continue
            updated, _ = apply_move(board, action)
            new_order = order + (action.item,) if action.item in tracked and action.item not in order else order
            push(updated, new_order, offset, edits + 1, [*path, action])
            if offset < len(old) and action == old[offset]:
                push(updated, new_order, offset + 1, edits, [*path, action])
    return None, expanded
