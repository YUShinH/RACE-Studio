"""A fixed, generated benchmark with disjoint demo and evaluation fixtures."""

from itertools import permutations
import json

from .sim import Case, Goal, Move


def read_case(path):
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        case = Case(data["id"], "custom", data["instruction"], data["initial"],
                    tuple(Goal(**goal) for goal in data["goals"]))
        if not isinstance(case.id, str) or not case.id.strip() or not isinstance(case.instruction, str) or not case.instruction.strip():
            raise ValueError("id and instruction must be non-empty strings")
        if not isinstance(case.initial, dict):
            raise ValueError("initial must contain the three zones")
        return case
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid scenario file {path}: {error}") from error


def demo_case():
    return Case(
        "demo", "blocked", "Move red_box to target and leave blue_box directly on red_box.",
        {"source": ["red_box", "blue_box"], "buffer": [], "target": ["gray_box"]},
        (Goal("at", "red_box", "target"), Goal("on", "blue_box", "red_box")),
    )


def demo_plans():
    return (
        [Move("red_box", "target")],
        [Move("blue_box", "buffer"), Move("red_box", "target"), Move("blue_box", "target")],
    )


def benchmark():
    for index, (a, b, c) in enumerate(permutations(("box_A", "box_B", "box_C")), start=1):
        yield Case(
            f"blocked-{index}", "blocked", f"Move {a} to target and place {b} directly on {a}.",
            {"source": [a, b], "buffer": [], "target": [c]},
            (Goal("at", a, "target"), Goal("on", b, a)),
        )
        yield Case(
            f"occupied-{index}", "occupied", f"Move {a} to target, put {b} alone in buffer and keep {c} in target.",
            {"source": [a, b], "buffer": [c], "target": []},
            (Goal("at", a, "target"), Goal("at", b, "buffer"), Goal("at", c, "target")),
        )
        yield Case(
            f"completion-{index}", "completion", f"Keep {a} and {b} in source with {a} directly on {b}. Leave {c} in target.",
            {"source": [a, b], "buffer": [], "target": [c]},
            (Goal("at", a, "source"), Goal("at", b, "source"), Goal("on", a, b), Goal("at", c, "target")),
        )
        yield Case(
            f"simple-{index}", "simple", f"Move {b} to target on top of {c}. Leave {a} in source.",
            {"source": [a, b], "buffer": [], "target": [c]},
            (Goal("at", b, "target"), Goal("on", b, c), Goal("at", a, "source")),
        )
