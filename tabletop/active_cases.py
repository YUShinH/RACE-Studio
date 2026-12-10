"""Public scene specifications and fixed hidden worlds for active sensing."""

from dataclasses import dataclass, field

from .sim import Goal, Move


@dataclass(frozen=True)
class Task:
    selector: str
    destination: str


@dataclass(frozen=True)
class WorkOrder:
    id: str
    title: str
    instruction: str
    initial: dict[str, list[str]]
    candidates: tuple[str, ...]
    priors: tuple[float, ...]
    scans: dict[str, float]
    ask_cost: float
    error_cost: float
    commitments: tuple[Goal, ...] = ()
    reveal_after: dict[str, str] = field(default_factory=dict)
    disturbance: Move | None = None
    after_commit: int = 1


@dataclass(frozen=True)
class World:
    order: WorkOrder
    task: Task
    labels: dict[str, str]
    weight: float


def orders():
    r, b, g, y, n = "red_box", "blue_box", "gray_box", "yellow_box", "green_box"
    instruction = "Move the crate awaiting recheck to the shipping area."
    return [
        WorkOrder("cheap-scan", "标签可见，扫码比询问便宜", instruction,
                  {"source": [r, b], "buffer": [], "target": [g]}, (r,b), (.5,.5), {b:1}, 4, 18),
        WorkOrder("human-only", "标签遮挡，向值班员确认", "Send the crate awaiting recheck to shipping.",
                  {"source": [b, r], "buffer": [g], "target": []}, (b,r), (.5,.5), {}, 3, 18),
        WorkOrder("three-way", "三件候选，先排除一个高概率箱子", instruction,
                  {"source": [r, b], "buffer": [y], "target": [g]}, (r,b,y), (.55,.25,.2), {r:1,b:2,y:3}, 5, 20),
        WorkOrder("low-stakes", "低代价任务，允许按较强先验行动", instruction,
                  {"source": [r], "buffer": [], "target": [g,b]}, (r,b), (.9,.1), {r:4}, 6, 3),
        WorkOrder("shared-prefix", "先搬共同挡板，再读标签", instruction,
                  {"source": [r, b, n], "buffer": [], "target": [g]}, (r,b), (.5,.5), {r:3}, 5, 18,
                  commitments=(Goal("at", n, "source"),), reveal_after={n:r}),
        WorkOrder("handoff", "隐藏标签与交接顺序", instruction,
                  {"source": [r, b], "buffer": [], "target": [g, y]}, (r,b), (.65,.35), {b:1}, 5, 22,
                  commitments=(Goal("before", b, r),), disturbance=Move(b, "target")),
        WorkOrder("sequence-repair", "保住交接顺序，局部修复", "Deliver the crate awaiting recheck to the shipping area.",
                  {"source": [], "buffer": [r], "target": [b, y, g]}, (r,b), (.7,.3), {r:1}, 5, 22,
                  commitments=(Goal("before", b, r),), disturbance=Move(r, "source")),
        WorkOrder("reserved-slot", "暂存位交接承诺", instruction,
                  {"source": [], "buffer": [r], "target": [b, y, g]}, (r,b), (.65,.35), {r:1}, 5, 22,
                  commitments=(Goal("at", y, "buffer"),), disturbance=Move(y, "source")),
        WorkOrder("two-commitments", "两项交接承诺同时生效", instruction,
                  {"source": [r, b], "buffer": [y], "target": [g]}, (r,b), (.6,.4), {r:1}, 5, 22,
                  commitments=(Goal("before", y, r), Goal("at", g, "source")), disturbance=Move(y, "target")),
        WorkOrder("return-to-intake", "放回原位的指令", "Return the crate cleared for dispatch to the intake area.",
                  {"source": [g], "buffer": [r], "target": [b]}, (r,b), (.5,.5), {r:1}, 4, 18),
    ]


def worlds():
    for order in orders():
        task = Task("dispatch", "source") if order.id == "return-to-intake" else Task("recheck", "target")
        for candidate, probability in zip(order.candidates, order.priors):
            other_label = "dispatch" if task.selector == "recheck" else "recheck"
            labels = {item: task.selector if item == candidate else other_label for item in order.candidates}
            yield World(order, task, labels, probability / len(orders()))
