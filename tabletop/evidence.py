"""Binary identity inference with persistent scanner faults and costly verification."""
from dataclasses import dataclass
from functools import lru_cache

# duration, verification cost
TOOLS = {"scan": (2, .45), "weigh": (4, 1.35), "ask": (7, 3.8)}
POLICIES = ("single", "vote", "verify", "independent", "no-trust", "no-risk",
            "no-sensing", "shortest", "fifo", "race")


@dataclass(frozen=True)
class Belief:
    # Joint probabilities over (target A/B, normal/stuck).
    mass: tuple
    first: int
    reliability: float

    @property
    def p(self):
        return sum(self.mass[:2])

    def outcomes(self, tool):
        for bit in (0, 1):
            weights = []
            for i, prior in enumerate(self.mass):
                accuracy = {"scan": self.reliability, "weigh": .88, "ask": .975}[tool]
                likelihood = accuracy if i // 2 == bit else 1 - accuracy
                if tool == "scan" and i % 2:
                    likelihood = float(bit == self.first)
                weights.append(prior * likelihood)
            prob = sum(weights)
            if prob:
                yield bit, prob, Belief(tuple(x / prob for x in weights), self.first, self.reliability)

    def observe(self, tool, bit):
        return next(b for result, _, b in self.outcomes(tool) if result == bit)


def initial(first, reliability, sticky, policy):
    if policy == "independent":
        sticky = 0
    if policy == "no-trust":
        reliability = .90
    weights = []
    for bit in (0, 1):
        p = reliability if bit == first else 1 - reliability
        weights.extend([p * (1 - sticky), p * sticky])
    return Belief(tuple(weights), first, reliability)


def available(log):
    return tuple(t for t in TOOLS if log.count(t) < (2 if t == "scan" else 1))


@lru_cache(maxsize=30000)
def options(b, log, loss, slack, depth=2):
    """Receding horizon. A reversible check only pays its time and tool cost."""
    scores = {"commit": min(b.p, 1 - b.p) * loss + max(0, -slack) * .8}
    if depth:
        for tool in available(log):
            duration, price = TOOLS[tool]
            scores[tool] = price + sum(
                prob * min(options(child, log + (tool,), loss, slack - duration, depth - 1).values())
                for _, prob, child in b.outcomes(tool))
    return scores


def choose(policy, b, log, bits, loss, slack):
    scores = options(b, log, 25 if policy == "no-risk" else loss, slack)
    pick = int(b.p < .5)
    action = min(scores, key=scores.get)
    if policy in ("single", "no-sensing"):
        action = "commit"
    elif policy == "vote":
        action = "scan" if len(bits) < 3 else "commit"
        pick = int(sum(bits) > len(bits) / 2)
    elif policy == "verify":
        action = next(iter(available(log)), "commit")
    return action, pick, scores
