"""Run the same test conversations on several models and compare them.

    python compare_models.py --limit 3         quick, cheap trial
    python compare_models.py                   every case, one run per model
    python compare_models.py --runs 3          three runs each, to see how much scores move

Finished runs are saved and skipped, so it is safe to stop and start again.
Changed the rules or the cases? Use a new --name, or you will see the old scores.
"""
import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path

from agent import MODEL_DOWN, build_agent
from llm import OnlineModel
from run_evals import HERE, check, run_case

MODELS = [
    "openai/gpt-6-luna",
    "anthropic/claude-haiku-5.5",
    "deepseek/deepseek-v4.1-flash-1214",
    "mistralai/mistral-5-flash",
]
MAX_ERRORS = 3  # a run with more cases than this that could not run is not counted


class MeteredModel(OnlineModel):
    """The same model calls, with pacing, timing and cost added."""

    def __init__(self, name, per_minute):
        super().__init__(name)
        self.gap, self.last = 60 / per_minute, 0.0
        self.seconds, self.cost, self.error = 0.0, 0.0, ""

    def ask(self, system, user):
        for attempt in range(3):
            time.sleep(max(0.0, self.last + self.gap - time.monotonic()))
            self.last = start = time.monotonic()
            try:
                reply = self.chat.invoke([("system", system), ("user", user)])
            except Exception as error:
                self.error = f"{type(error).__name__}: {error}"[:300]
                if getattr(error, "status_code", None) != 429 or attempt == 2:
                    raise
                print("  (rate limited, waiting a minute)", flush=True)
                time.sleep(60)
                continue
            self.seconds += time.monotonic() - start
            usage = reply.response_metadata.get("token_usage") or {}
            self.cost += usage.get("cost") or 0.0  # OpenRouter reports what each call cost
            return str(reply.text)


def mistake(expected, outcome, problems):
    """Name the kind of failure. Some matter more to a customer than others."""
    if not problems:
        return ""
    if problems[0].startswith("crashed"):
        return "could not run"
    if outcome == "handed_off" and "handed_off" not in expected:
        return "needless ticket"
    if "handed_off" in expected and outcome not in expected:
        return "missed handoff"
    return "other"


def run_model(name, cases, per_minute):
    model = MeteredModel(name, per_minute)
    agent = build_agent(model)
    rows = []
    for case in cases:
        model.seconds = model.cost = 0.0
        expected = case["outcome"] if isinstance(case["outcome"], list) else [case["outcome"]]
        try:
            result, paused = run_case(agent, case, case["id"])
            if result["error"] == MODEL_DOWN:
                raise RuntimeError(model.error or "the model did not respond")
            problems = check(case, result, paused)
        except Exception as error:
            result, problems = {}, [f"crashed: {type(error).__name__}: {error}"]
        kind = mistake(expected, result.get("outcome", ""), problems)
        print(f"  {'pass' if not problems else kind:16}{case['id']}", flush=True)
        rows.append({"case": case["id"], "model": name, "passed": not problems, "mistake": kind,
                     "problems": "; ".join(problems), "expected": " or ".join(expected),
                     "outcome": result.get("outcome", ""), "steps": " > ".join(result.get("steps", [])),
                     "sources": ", ".join(result.get("sources", [])), "seconds": round(model.seconds, 2),
                     "cost": round(model.cost, 6),
                     "reply": (result.get("update", "") + "\n" + result.get("reply", "")).strip()})
        if sum(r["mistake"] == "could not run" for r in rows) > MAX_ERRORS:
            print("  stopping this run: too many cases could not run")
            break
    return rows


def save(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def report(runs, total, weight):
    """runs: {model: [rows of each finished run]}"""
    lines = ["# Model comparison", "",
             f"The same {total} test conversations and the same rules, with a different model each time.", "",
             "| Model | Passed, each run | Average | Missed handoffs | Needless tickets | Penalty | Other | "
             "Could not run | Model time per chat (median) | Cost per 1,000 chats |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, finished in runs.items():
        if not finished:
            continue
        rows = [r for run in finished for r in run]
        ran = [r for r in rows if r["mistake"] != "could not run"]
        scores = [f"{sum(r['passed'] for r in run)}/{sum(r['mistake'] != 'could not run' for r in run)}" for run in finished]

        def count(kind):
            return sum(r["mistake"] == kind for r in rows)
        cost = 1000 * sum(r["cost"] for r in ran) / len(ran)
        lines.append(f"| {name} | {', '.join(scores)} | {sum(r['passed'] for r in ran) / len(ran):.0%} "
                     f"| {count('missed handoff')} | {count('needless ticket')} "
                     f"| {weight * count('missed handoff') + count('needless ticket')} | {count('other')} "
                     f"| {count('could not run')} | {statistics.median(r['seconds'] for r in ran):.1f}s "
                     f"| {f'${cost:.2f}' if cost else 'not reported'} |")
    lines += ["", "Mistakes are added up across a model's runs. A missed handoff means it answered, or did "
              f"something else, when a person was needed. Penalty counts each one as {weight} needless "
              "tickets, a weight chosen before the test was run. Lower is better. The instructions were "
              "written and adjusted on openai/gpt-6-luna, so that model has a head start. Costs are what OpenRouter reported.", "",
              "## Cases that failed", "", "| Case | " + " | ".join(n for n in runs if runs[n]) + " |",
              "|---" * (1 + sum(bool(f) for f in runs.values())) + "|"]
    names = dict.fromkeys(r["case"] for f in runs.values() for run in f for r in run)
    for case in names:
        cells = []
        for name, finished in runs.items():
            if finished:
                mine = [r for run in finished for r in run if r["case"] == case and r["mistake"] != "could not run"]
                failed = sum(not r["passed"] for r in mine)
                cells.append(f"failed {failed} of {len(mine)}" if failed else "")
        if any(cells):
            lines.append(f"| {case} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def load(path):
    with open(path, encoding="utf-8", newline="") as f:
        return [{**r, "passed": r["passed"] == "True", "seconds": float(r["seconds"]), "cost": float(r["cost"])}
                for r in csv.DictReader(f)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--limit", type=int, help="only the first N cases, saved separately")
    parser.add_argument("--cases", nargs="+", help="files to run (default: all in cases/)")
    parser.add_argument("--name", default="full", help="folder name for this set of runs")
    parser.add_argument("--miss-weight", type=int, default=15, help="needless tickets one missed handoff is worth")
    parser.add_argument("--rpm", type=float, default=15, help="most model calls per minute")
    parser.add_argument("--out", default=HERE / "results" / "models")
    args = parser.parse_args()
    if not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("Set OPENROUTER_API_KEY first. See README.md.")

    cases = [json.loads(line) for path in args.cases or sorted((HERE / "cases").glob("*.jsonl"))
             for line in (HERE / path).read_text(encoding="utf-8").splitlines() if line.strip()][:args.limit]
    out = Path(args.out) / (f"trial-{args.limit}" if args.limit else args.name)
    out.mkdir(parents=True, exist_ok=True)

    for number in range(1, args.runs + 1):  # one round of every model, then the next round
        for name in args.models:
            path = out / f"{name.replace('/', '_')}-run{number}.csv"
            if path.exists():
                print(f"Already done: {name}, run {number}. Changed the rules or cases? Use a new --name.")
                continue
            print(f"\n{name}, run {number}", flush=True)
            rows = run_model(name, cases, args.rpm)
            errors = sum(r["mistake"] == "could not run" for r in rows)
            if errors > min(MAX_ERRORS, len(rows) - 1):
                save(path.with_suffix(".incomplete"), rows)
                print(f"Not counted: {errors} cases could not run. First reason: "
                      + next(r["problems"] for r in rows if r["mistake"] == "could not run")[:300])
                continue
            save(path, rows)
            print(f"{sum(r['passed'] for r in rows)} of {len(rows) - errors} passed, {errors} could not run, "
                  f"cost ${sum(r['cost'] for r in rows):.3f}")

    runs = {name: [load(p) for p in sorted(out.glob(f"{name.replace('/', '_')}-run*.csv"))] for name in args.models}
    if any(runs.values()):
        text = report(runs, len(cases), args.miss_weight)
        (out / "comparison.md").write_text(text, encoding="utf-8")
        print("\n" + text + f"\nSaved in {out}")


if __name__ == "__main__":
    main()
