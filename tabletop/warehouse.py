"""Fixed exogenous observations. Only the environment and scorer see the tape."""
from dataclasses import dataclass
from random import Random

from .evidence import initial

TEXTS = (
    "Ship the returned parcel that passed inspection.",
    "Restock the returned parcel that passed inspection.",
    "Ship the parcel flagged for rework.",
    "Restock the parcel flagged for rework.",
    "The cleared unit belongs back in inventory. Leave the other one alone.",
    "Send the cleared unit to the customer, not the damaged one.",
    "The unit needing repair goes back into spare-parts inventory.",
    "Forward the faulty return to the vendor via outbound delivery.",
)
KEYS = (("pass", "ship"), ("pass", "restock"), ("fail", "ship"), ("fail", "restock"),
        ("pass", "restock"), ("pass", "ship"), ("fail", "restock"), ("fail", "ship"))


def parse(text, model=None):
    if model:
        import json
        fields = {"quality": {"enum": ["pass", "fail"]}, "gate": {"enum": ["ship", "restock"]}}
        schema = dict(type="object", properties=fields, required=list(fields), additionalProperties=False)
        result = json.loads(model.complete(
            "Identify the requested parcel quality and routing. Cleared means pass. Faulty or rework "
            "means fail. Inventory means restock. Customer or vendor delivery means ship.", text, schema))
        return result["quality"], result["gate"]
    return ("fail" if any(w in text for w in ("rework", "needing repair", "faulty")) else "pass",
            "restock" if "inventory" in text or "Restock" in text else "ship")


@dataclass(frozen=True)
class Ticket:
    id: int
    release: int
    due: int
    value: int
    text: int
    sticky: float
    audits: tuple
    layout: int


@dataclass(frozen=True)
class Tape:
    ticket: Ticket
    passed: int
    readings: tuple
    incident: bool
    stuck: bool

    def target(self):
        return self.passed ^ int(KEYS[self.ticket.text][0] == "fail")


def generate(seed, level):
    rng = Random(seed * 100 + level)
    jobs = []
    for i in range(level):
        accuracy = 1 if level == 1 else rng.choice((.68, .82, .96))
        audits = tuple(int(rng.random() < accuracy) for _ in range(32))
        sticky = (0, 0, .35, .75, .95)[level - 1]
        release = 0 if not i else rng.randint(1, 7 * i)
        ticket = Ticket(i, release, release + rng.randint(10, 28) + 3 * level,
                        rng.choice((12, 40, 125, 350)), rng.randrange(len(TEXTS)), sticky,
                        audits, rng.randrange(3))
        passed = rng.randrange(2)

        def read(p):
            return passed ^ int(rng.random() >= p)

        stuck = rng.random() < sticky
        first = read(accuracy)
        scans = [first] + [first if stuck else read(accuracy) for _ in range(2)]
        readings = (*scans, read(.88), read(.975))
        jobs.append(Tape(ticket, passed, readings, level >= 3 and rng.random() < .7, stuck))
    return jobs


def start(ticket, first, policy, reliability=None):
    # Beta(9,1) updated on independent, externally audited first scans.
    if reliability is None:
        reliability = (9 + sum(ticket.audits)) / (10 + len(ticket.audits))
    return initial(first, reliability, ticket.sticky, policy)


def guard(text, prediction):
    """Check explicit terms in the positive clause. Leave unknown fields alone."""
    positive = text.lower().split(", not ")[0].split(". leave ")[0]
    quality, gate = prediction
    for token, value in (("cleared", "pass"), ("passed inspection", "pass"),
                         ("rework", "fail"), ("faulty", "fail"), ("needing repair", "fail")):
        if token in positive:
            quality = value
    if "inventory" in positive or "restock" in positive:
        gate = "restock"
    elif any(word in positive for word in ("ship ", "outbound", "to the customer")):
        gate = "ship"
    return quality, gate
