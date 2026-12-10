"""Continual device calibration from delayed external audits, with paired rollouts."""
import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from random import Random
from statistics import fmean

from .__main__ import positive, write_json
from .dispatch import run
from .race import table
from .warehouse import generate, parse, TEXTS, KEYS

MODES = ("fixed", "lifetime", "recent")
PROFILES = ((.97, .62), (.62, .97), (.97, .62))
DELAY = 2
DECAY = .92


@dataclass
class Memory:
    good: float = 0
    bad: float = 0

    def update(self, mode, audits):
        if mode == "fixed":
            return
        if mode == "recent":
            self.good *= DECAY
            self.bad *= DECAY
        self.good += sum(audits)
        self.bad += len(audits) - sum(audits)

    @property
    def trust(self):
        return (9 + self.good) / (10 + self.good + self.bad)


def batch(seed, step, length):
    """Simulator only. Two orders per device. No per-ticket historical calibration."""
    rng = Random(f"shift:{seed}:{step}")
    rates = PROFILES[min(step // length, len(PROFILES) - 1)]
    jobs, audits = [], [[], []]
    for i, job in enumerate(generate(seed * 100000 + step, 4)):
        device = i % 2
        def scan():
            return job.passed ^ int(rng.random() >= rates[device])
        first = scan()
        repeats = [first if job.stuck else scan() for _ in range(2)]
        jobs.append(replace(job, ticket=replace(job.ticket, audits=()),
                            readings=(first, *repeats, *job.readings[3:])))
        if rng.random() < .75:
            audits[device].append(int(first == job.passed))
    return jobs, audits, rates


def fresh(seed):
    return dict(seed=seed, step=0, pending={}, counts={m: [{}, {}] for m in MODES})


def advance(state, length, parsed, capture=False):
    step, seed = state["step"], state["seed"]
    feedback = state["pending"].pop(str(step), [[], []])
    jobs, future, rates = batch(seed, step, length)
    rows, tracks = [], {}
    for mode in MODES:
        bank = [Memory(**x) for x in state["counts"][mode]]
        for memory, audit in zip(bank, feedback):
            memory.update(mode, audit)
        state["counts"][mode] = [asdict(x) for x in bank]
        trust = [bank[i % 2].trust for i in range(4)]
        results, events = run(jobs, "race", parsed, trace=capture, reliability=trust)
        if capture:
            tracks[mode] = dict(events=events, results=results, trust=trust)
        for i, r in enumerate(results):
            device = i % 2
            rows.append(dict(seed=seed, shift=step + 1, phase=step // length + 1,
                             order=i, device="AB"[device], mode=mode, trust=trust[i],
                             actual=rates[device], mae=abs(trust[i] - rates[device]),
                             audited=len(feedback[device]), hits=sum(feedback[device]), **r))
    state["pending"][str(step + DELAY)] = future
    state["step"] += 1
    return rows, dict(shift=step + 1, tracks=tracks, jobs=[
        dict(**asdict(j.ticket), truth="AB"[j.target()], instruction=TEXTS[j.ticket.text],
             stuck=j.stuck) for j in jobs])


def aggregate(rows):
    return {k: round(fmean(r[k] for r in rows), 6)
            for k in ("mae", "success", "loss", "verify", "ask", "late", "brier")}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seed", type=int, default=7506)
    cli.add_argument("--streams", type=positive, default=5)
    cli.add_argument("--length", type=positive, default=50, help="shifts per phase")
    cli.add_argument("--steps", type=positive, help="additional shifts per stream")
    cli.add_argument("--resume", type=Path, help="checkpoint including prior rows")
    cli.add_argument("--cache", type=Path, help="RACE raw.json or grounding.json")
    cli.add_argument("--out", type=Path, default=Path("runs/continual"))
    args = cli.parse_args()
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    if args.resume:
        if args.cache:
            cli.error("Resume uses the saved language predictions")
        saved = json.loads(args.resume.read_text(encoding="utf8"))
        states, rows, gallery = saved["states"], saved["rows"], saved["gallery"]
        length, parsed = saved["length"], saved["parsed"]
        if saved["settings"] != [DECAY, DELAY, list(map(list, PROFILES))]:
            cli.error("Incompatible experiment settings")
    else:
        states = [fresh(args.seed + i) for i in range(args.streams)]
        length, rows, gallery = args.length, [], []
        cache = json.loads(args.cache.read_text(encoding="utf8")) if args.cache else None
        parsed = [list(cache[t] if cache is not None else parse(t)) for t in TEXTS]
        if any(tuple(x) not in KEYS for x in parsed):
            cli.error("Invalid language prediction")
    stop = states[0]["step"] + args.steps if args.steps else 3 * length
    if not states[0]["step"] < stop <= 3 * length:
        cli.error("Choose a positive remaining interval within three phases")
    for step in range(states[0]["step"], stop):
        for i, state in enumerate(states):
            capture = i == 0 and step % length in (0, min(10, length - 1), length - 1)
            batch_rows, view = advance(state, length, parsed, capture)
            rows.extend(batch_rows)
            if capture:
                gallery.append(view)
    write_json(root / "checkpoint.json", dict(states=states, rows=rows, gallery=gallery, length=length,
               parsed=parsed, settings=[DECAY, DELAY, PROFILES]))
    table(root / "orders.csv", rows)
    summary, curves = [], []
    for mode in MODES:
        group = [r for r in rows if r["mode"] == mode]
        for phase in (0, 1, 2, 3):
            part = [r for r in group if not phase or r["phase"] == phase]
            if part:
                summary.append(dict(mode=mode, phase=phase or "all", orders=len(part), **aggregate(part)))
        print(mode, aggregate(group))
        for step in range(1, stop + 1):
            part = [r for r in group if r["shift"] == step]
            for device in "AB":
                subset = [r for r in part if r["device"] == device]
                curves.append(dict(mode=mode, shift=step, device=device, actual=subset[0]["actual"],
                                   trust=fmean(r["trust"] for r in subset), **aggregate(subset)))
    table(root / "metrics.csv", summary)
    table(root / "curves.csv", curves)
    template = Path(__file__).with_name("continual.html").read_text(encoding="utf8")
    data = dict(summary=summary, curves=curves, length=length, stop=stop, streams=len(states),
                gallery=gallery, seed=states[0]["seed"])
    (root / "index.html").write_text(template.replace("__DATA__", json.dumps(data)), encoding="utf8")


if __name__ == "__main__":
    main()
