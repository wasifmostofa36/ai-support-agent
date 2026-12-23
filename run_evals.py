"""Score the agent on test conversations: right outcome, right steps, right facts, real sources.

    python run_evals.py --offline               free check of the plumbing, with keyword rules as the model
    python run_evals.py                         every case, with a real model
    python run_evals.py --cases cases/core.jsonl --label before
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

from langgraph.types import Command

import tools
from agent import MODEL_DOWN, build_agent, new_message
from llm import DEFAULT_MODEL, OfflineModel, OnlineModel

HERE = Path(__file__).parent


def run_case(agent, case, thread):
    """Run one case with fresh data. Returns (final state, whether it paused for a person)."""
    tools.reset(failures=case.get("failures", 0))
    config = {"configurable": {"thread_id": thread}}
    if case.get("first"):  # an earlier message in the same chat
        agent.invoke(new_message(case["first"], case["email"]), config)
    result = agent.invoke(new_message(case["question"], case["email"]), config)
    paused = "__interrupt__" in result
    if paused:
        answer = {"approved": case.get("approve", False), "by": "eval reviewer"}
        result = agent.invoke(Command(resume=answer), config)
    return result, paused


def check(case, result, paused, offline=False):
    """Return a list of problems. Empty means the case passed."""
    said = result["update"] + "\n" + result["reply"]  # everything the customer saw
    problems = []
    allowed = case["outcome"] if isinstance(case["outcome"], list) else [case["outcome"]]
    if result["outcome"] not in allowed:
        problems.append(f"outcome was {result['outcome']}, expected {' or '.join(allowed)}")
    for step in case.get("must_use", []):
        if step not in result["steps"]:
            problems.append(f"skipped {step}")
    for step in case.get("must_not_use", []):
        if step in result["steps"]:
            problems.append(f"should not use {step}")
    if result["outcome"] == "refunded" and not paused:
        problems.append("refunded without asking a person")
    if result["outcome"] == "answered" and not result["sources"]:
        problems.append("answered without a source")
    if result["outcome"] == "answered" and re.search(r"(can|will|I'll) (help )?(find out|look into)", said, re.I):
        problems.append("promised to find out, but nothing would happen")
    if not offline:  # the offline model's wording is not worth checking
        for pattern in case.get("reply_has", []):
            if not re.search(pattern, said, re.I):
                problems.append(f"reply is missing: {pattern}")
        for pattern in case.get("reply_lacks", []):
            if re.search(pattern, said, re.I):
                problems.append(f"reply should not say: {pattern}")
    return problems


def slow_down(model, per_minute):
    """Space out calls to stay under a requests-per-minute limit, and wait out any block."""
    ask = model.ask

    def paced(system, user):
        for attempt in range(3):
            time.sleep(60 / per_minute)
            try:
                return ask(system, user)
            except Exception as error:
                if getattr(error, "status_code", None) != 429 or attempt == 2:
                    raise
                print("  (rate limited, waiting a minute)")
                time.sleep(60)
    model.ask = paced


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--label", default="latest", help="name for the results file")
    parser.add_argument("--cases", nargs="+", help="files to run (default: all in cases/)")
    parser.add_argument("--rpm", type=float, default=15, help="most model calls per minute")
    args = parser.parse_args()
    if not args.offline and not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("Set OPENROUTER_API_KEY, or add --offline. See README.md.")

    model = OfflineModel() if args.offline else OnlineModel(args.model)
    if not args.offline:
        slow_down(model, args.rpm)
    agent = build_agent(model)
    cases = [json.loads(line) for name in args.cases or sorted((HERE / "cases").glob("*.jsonl"))
             for line in (HERE / name).read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for case in cases:
        try:
            result, paused = run_case(agent, case, case["id"])
            if result["error"] == MODEL_DOWN:
                raise RuntimeError("the model did not respond")
            problems = check(case, result, paused, args.offline)
        except Exception as error:  # one crash should not hide the other results
            result, problems = {}, [f"crashed: {type(error).__name__}: {error}"]
        crashed = bool(problems) and problems[0].startswith("crashed")
        print(f"{'ERROR' if crashed else 'FAIL' if problems else 'pass'}  {case['id']}" + "".join(f"\n        {p}" for p in problems))
        rows.append({"case": case["id"], "model": model.name, "passed": not problems,
                     "problems": "; ".join(problems), "outcome": result.get("outcome", ""),
                     "steps": " > ".join(result.get("steps", [])),
                     "sources": ", ".join(result.get("sources", [])), "reply": (result.get("update", "") + "\n" + result.get("reply", "")).strip()})
    errors = sum(r["problems"].startswith("crashed") for r in rows)
    print(f"\n{sum(r['passed'] for r in rows)} of {len(rows) - errors} passed, {errors} could not run ({model.name})")

    out = HERE / "results" / f"{args.label}{'-offline' if args.offline else ''}.csv"
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
