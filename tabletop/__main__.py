"""CLI entry point. Run with python -m tabletop."""

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

from .agent import SEARCH_STATES, add_search_recovery, evaluate_case, execute
from .cases import benchmark, demo_case, demo_plans, read_case
from .figures import write_comparison
from .llm import InferenceError, LocalModel
from .sim import can_finish, validate_case


METHODS = ("initial", "self-review", "feedback", "feedback-search", "search-only")


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_replay(path, data):
    template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    path.write_text(template.replace("__TRACE_JSON__", payload, 1), encoding="utf-8")


def summary(records):
    rows = []
    for method in METHODS:
        base_success = [record["methods"]["initial"][0]["success"] for record in records]
        attempts = [record["methods"][method] for record in records]
        outcomes = [sequence[-1]["success"] for sequence in attempts]
        initial_failures = len(records) - sum(base_success)
        repaired = sum(not before and after for before, after in zip(base_success, outcomes))
        regressions = sum(before and not after for before, after in zip(base_success, outcomes))
        uses_draft = method != "search-only"
        rows.append({"method": method, "cases": len(records), "successes": sum(outcomes),
                     "success_rate": sum(outcomes) / len(records), "initial_failures": initial_failures if uses_draft else None,
                     "repaired": repaired if uses_draft else None,
                     "repair_rate": repaired / initial_failures if uses_draft and initial_failures else None,
                     "initial_successes": sum(base_success) if uses_draft else None, "regressions": regressions if uses_draft else None,
                     "model_calls": sum(sum("source" not in attempt for attempt in sequence) for sequence in attempts),
                     "extra_model_calls": sum(sum("source" not in attempt for attempt in sequence[1:]) for sequence in attempts),
                     "search_recoveries": sum(sequence[-1].get("source") == "bounded-search" and sequence[-1]["success"] for sequence in attempts) if uses_draft else None,
                     "invalid_initial_plans": sum(not record["methods"]["initial"][0]["parsed"] for record in records) if uses_draft else None})
    return rows


def demo(destination):
    case = demo_case()
    validate_case(case)
    initial_plan, repaired_plan = demo_plans()
    first = execute(case, case.initial, json.dumps({"moves": [asdict(move) for move in initial_plan]}), 0)
    repair = execute(case, first["state"], json.dumps({"moves": [asdict(move) for move in repaired_plan]}), 1)
    record = {"case": asdict(case), "methods": {"initial": [first], "feedback": [first, repair]}}
    result = {"mode": "scripted-demo", "records": [record]}
    write_json(destination / "traces.json", result)
    write_replay(destination / "replay.html", result)
    write_comparison(destination / "comparison.svg", case, first, repair)
    print(f"Scripted demo: {first['failure']['code']} -> success={repair['success']}")


def evaluate(args, destination):
    model = LocalModel(args.endpoint, args.model, args.seed, args.max_tokens, args.timeout)
    selected = [read_case(args.scenario)] if args.scenario else [case for case in benchmark() if not args.case or case.id in args.case]
    if args.case and set(args.case) != {case.id for case in selected}:
        raise ValueError("Unknown case ID. Use python -m tabletop cases to list available cases.")
    if args.limit:
        selected = selected[:args.limit]
    records = []
    start = time.monotonic()
    metadata = {"mode": "live-model", "inference": asdict(model), "max_repairs": args.repairs,
                "search_state_budget": SEARCH_STATES}
    for index, case in enumerate(selected, start=1):
        validate_case(case)
        if not can_finish(case.initial, case.goals):
            raise ValueError(f"Benchmark case {case.id} is unsatisfiable")
        tick = time.monotonic()
        record = evaluate_case(case, model, args.repairs)
        record["elapsed_seconds"] = round(time.monotonic() - tick, 3)
        records.append(record)
        # Always keep a valid partial trace, but mark it explicitly as incomplete.
        write_json(destination / "traces.json", {**metadata, "complete": False, "records": records})
        statuses = "/".join("ok" if record["methods"][method][-1]["success"] else "fail" for method in METHODS)
        print(f"{index:2}/{len(selected)} {case.id}: {statuses} ({record['elapsed_seconds']:.1f}s)", flush=True)
    result = {**metadata, "complete": True, "elapsed_seconds": round(time.monotonic() - start, 3),
              "records": records}
    write_results(destination, result)


def write_results(destination, result):
    rows = summary(result["records"])
    with (destination / "summary.csv").open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(destination / "traces.json", result)
    write_replay(destination / "replay.html", result)
    for row in rows:
        print(f"{row['method']:<16} {row['successes']}/{row['cases']} successful; extra calls={row['extra_model_calls']}")


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    scripted = commands.add_parser("demo", help="generate a fully offline scripted replay")
    scripted.add_argument("--out", type=Path, default=Path("runs/demo"))
    commands.add_parser("cases", help="list the fixed evaluation cases")
    recover = commands.add_parser("recover", help="add bounded search results to a completed live trace")
    recover.add_argument("trace", type=Path)
    recover.add_argument("--out", type=Path, required=True)
    live = commands.add_parser("evaluate", help="run all paired baselines on a local model")
    live.add_argument("--endpoint", default="http://127.0.0.1:8080")
    live.add_argument("--model", default="qwen3-1.7b")
    live.add_argument("--seed", type=int, default=42)
    live.add_argument("--max-tokens", type=positive, default=256)
    live.add_argument("--timeout", type=positive, default=120)
    live.add_argument("--repairs", type=int, choices=(1, 2), default=2)
    live.add_argument("--limit", type=positive, help="evaluate just the first N cases")
    selection = live.add_mutually_exclusive_group()
    selection.add_argument("--case", action="append", help="evaluate only named cases; repeatable")
    selection.add_argument("--scenario", type=Path, help="evaluate one authored JSON scenario instead of the benchmark")
    live.add_argument("--out", type=Path, default=Path("runs/evaluation"))
    args = parser.parse_args()
    try:
        if args.command == "cases":
            print("\n".join(case.id for case in benchmark()))
            return 0
        if args.command in ("evaluate", "recover") and (args.out / "traces.json").exists():
            raise ValueError("Choose a fresh --out directory to keep existing results.")
        args.out.mkdir(parents=True, exist_ok=True)
        if args.command == "demo":
            demo(args.out)
        elif args.command == "recover":
            result = json.loads(args.trace.read_text(encoding="utf-8"))
            if result.get("mode") != "live-model" or not result.get("complete") or not result.get("records"):
                raise ValueError("Recovery requires a complete live-model trace.")
            for record in result["records"]:
                add_search_recovery(record)
            write_results(args.out, {**result, "search_state_budget": SEARCH_STATES})
        else:
            evaluate(args, args.out)
        print(f"Replay: {(args.out / 'replay.html').resolve()}")
        return 0
    except (InferenceError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
