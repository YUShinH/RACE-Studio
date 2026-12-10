"""Fixed goals for scoring, and independently scripted scene perturbations."""

from dataclasses import dataclass

from .sim import Case, Goal, Move


def placement_cases():
    def case(id, family, instruction, source, buffer, target, *goals):
        return Case(id, family, instruction, {"source": source, "buffer": buffer, "target": target},
                    tuple(Goal(*g) for g in goals))

    r, b, g = "red_box", "blue_box", "gray_box"
    return [
        case("literal-1", "literal", "Move red_box to target.", [r], [b], [g], ("at", r, "target")),
        case("literal-2", "literal", "Move gray_box to buffer.", [b, g], [], [r], ("at", g, "buffer")),
        case("literal-3", "literal", "Put red_box on gray_box.", [r], [], [b, g], ("on", r, g)),
        case("relative-1", "relative", "Move the object directly above red_box to target.",
             [r, b], [], [g], ("at", b, "target")),
        case("relative-2", "relative", "Send the topmost parcel in the intake stack to shipping.",
             [g, r], [b], [], ("at", r, "target")),
        case("relative-3", "relative", "The box directly beneath blue_box should end up in shipping.",
             [g, r, b], [], [], ("at", r, "target")),
        case("preserve-1", "preserve", "Move red_box to target and put blue_box back on red_box.",
             [r, b], [], [g], ("at", r, "target"), ("on", b, r)),
        case("preserve-2", "preserve", "Transfer gray_box to shipping. When finished, the box originally on it must sit directly on it again.",
             [g, r], [], [b], ("at", g, "target"), ("on", r, g)),
        case("preserve-3", "preserve", "Put red_box in target and keep gray_box in buffer.",
             [r, b], [g], [], ("at", r, "target"), ("at", g, "buffer")),
        case("order-1", "order", "Move blue_box before red_box. Finish with red_box in target and blue_box on red_box.",
             [r, b], [], [g], ("at", r, "target"), ("on", b, r), ("before", b, r)),
        case("order-2", "order", "Start by moving gray_box, then move red_box. At the end both must be in target.",
             [r], [g], [b], ("at", g, "target"), ("at", r, "target"), ("before", g, r)),
        case("order-3", "order", "The first move of red_box must occur after the first move of blue_box. End with red_box in target.",
             [r], [b], [g], ("at", r, "target"), ("before", b, r)),
    ]


@dataclass(frozen=True)
class Intervention:
    case: Case
    move: Move | None
    after: int = 1
    close_zone: str | None = None
    title: str = ""
    briefing: str = ""
    recoverable: bool = True


def intervention_cases():
    cases = {case.id: case for case in placement_cases()}
    return [
        Intervention(cases["preserve-1"], Move("blue_box", "source")),
        Intervention(cases["order-1"], Move("blue_box", "source")),
        Intervention(cases["preserve-2"], Move("red_box", "source")),
    ]


def gallery_cases():
    red, blue, gray, yellow, green = "red_box", "blue_box", "gray_box", "yellow_box", "green_box"
    cases = {case.id: case for case in placement_cases()}
    return [
        Intervention(cases["preserve-1"], Move(blue, "source"), title="搬到一半，蓝盒被放回",
                     briefing="把红箱送到出货区，并让蓝盒最后仍叠在红箱上。"),
        Intervention(Case("mixed-shipment", "intervention", "Send the red and green crates to shipping.",
                          {"source": [blue, red], "buffer": [], "target": [gray, yellow, green]},
                          (Goal("at", red, "target"), Goal("at", green, "target"))),
                     Move(green, "buffer"), title="五箱混装，暂存位被占",
                     briefing="红箱和绿箱都要出货。人工把绿箱放进唯一的暂存位，下一步无法再放入黄箱。"),
        Intervention(Case("shipping-full", "intervention", "Send red to shipping, with blue on top of red.",
                          {"source": [red, blue], "buffer": [], "target": [gray, yellow]},
                          (Goal("at", red, "target"), Goal("on", blue, red))),
                     Move(blue, "target"), title="出货区已满，需要重新腾位",
                     briefing="人工把蓝盒放到已有灰盒和黄盒的出货区。要让红箱入位且蓝盒叠在红箱上，需要改写后续动作。"),
        Intervention(cases["order-3"], Move(red, "buffer"), title="箱子换位，原计划仍可用",
                     briefing="先由机器人移动蓝盒，再移动红箱到出货区。人工把红箱挪到暂存位，但原计划的下一步仍然可执行。"),
        Intervention(Case("dispatch-outage", "intervention", "Send red to shipping and put blue on red.",
                          {"source": [red, blue], "buffer": [], "target": [gray]},
                          (Goal("at", red, "target"), Goal("on", blue, red))),
                     None, close_zone="target", title="出货工位关闭，任务不可恢复",
                     briefing="第一步后出货区关闭。Agent 检查路径后停机，等待工位恢复。", recoverable=False),
    ]
