"""Reproduce the paired warehouse benchmark and export offline branch replays."""
import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

from .__main__ import positive, write_json
from .dispatch import run
from .evidence import POLICIES
from .llm import LocalModel
from .warehouse import generate, guard, parse, TEXTS, KEYS


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay(jobs, parsed, level, seed):
    tracks = {}
    for policy in ("race", "vote", "shortest", "verify", "independent", "fifo", "no-risk"):
        results, events = run(jobs, policy, parsed, trace=True)
        tracks[policy] = dict(results=results, events=events)
    for e in tracks["race"]["events"]:
        if e["scores"]:
            e["branches"] = {}
            for a in e["scores"]:
                results, events = run(jobs, "race", parsed, {(e["i"], e["n"]): a}, True)
                e["branches"][a] = dict(loss=sum(r["loss"] for r in results),
                                        errors=sum(1 - r["success"] for r in results),
                                        end=events[-1]["end"], events=events, results=results)
    return dict(level=level, seed=seed, jobs=[dict(**asdict(j.ticket), truth="AB"[j.target()],
                instruction=TEXTS[j.ticket.text], stuck=j.stuck) for j in jobs], tracks=tracks)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--count", type=positive, default=100, help="seeds per difficulty")
    cli.add_argument("--seed", type=int, default=7506)
    cli.add_argument("--out", type=Path, default=Path("runs/race"))
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--live", action="store_true")
    group.add_argument("--cache", type=Path)
    cli.add_argument("--endpoint", default="http://127.0.0.1:8080")
    cli.add_argument("--guard", action="store_true", help="check explicit public clauses")
    args = cli.parse_args()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    model = LocalModel(args.endpoint, "qwen3-1.7b", 42, 96, 120) if args.live else None
    cache = json.loads(args.cache.read_text(encoding="utf-8")) if args.cache else None
    parsed = [tuple(cache[t]) if cache is not None else parse(t, model) for t in TEXTS]
    write_json(out / "raw.json", dict(zip(TEXTS, parsed)))
    if args.guard:
        parsed = [guard(t, p) for t, p in zip(TEXTS, parsed)]
    if any(p not in KEYS for p in parsed):
        cli.error("Invalid quality or gate")
    write_json(out / "grounding.json", dict(zip(TEXTS, parsed)))
    write_json(out / "config.json", dict(seed=args.seed, guard=args.guard, count=args.count, policies=POLICIES,
               parser="live" if model else "cache" if cache is not None else "rule",
               exact=sum(x == y for x, y in zip(parsed, KEYS)), templates=len(TEXTS)))
    rows, gallery = [], []
    for level in range(1, 6):
        for seed in range(args.seed, args.seed + args.count):
            jobs = generate(seed, level)
            for policy in POLICIES:
                results, _ = run(jobs, policy, parsed)
                rows.extend(dict(level=level, seed=seed, policy=policy, order=i, **r)
                            for i, r in enumerate(results))
            if seed < args.seed + 3:
                gallery.append(replay(jobs, parsed, level, seed))
    table(out / "orders.csv", rows)
    summary = []
    for level in range(6):
        for policy in POLICIES:
            batch = [r for r in rows if r["policy"] == policy and (not level or r["level"] == level)]
            means = {k: round(fmean(r[k] for r in batch), 6) for k in results[0]}
            summary.append(dict(level=level or "all", policy=policy, orders=len(batch), **means))
            if not level:
                print(policy, means["success"], means["loss"])
    table(out / "metrics.csv", summary)
    template = Path(__file__).with_name("race.html").read_text(encoding="utf-8")
    data = json.dumps(gallery[::-1], separators=(",", ":")).replace("</", "<\\/")
    (out / "workbench.html").write_text(template.replace("__REPLAYS__", data), encoding="utf-8")


if __name__ == "__main__":
    main()

