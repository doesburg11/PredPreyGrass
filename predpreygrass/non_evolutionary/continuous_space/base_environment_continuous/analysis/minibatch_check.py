"""Verdict of the minibatch test (RESULTS.md, section 4).

Reads each run's training log (runs/train_<label>_*.log), its elapsed time
(runs/time_<label>.txt, written by the queue) and its final check
(runs/final_check_<label>.json). Arm A (minibatch 1024): MB-01, MB-03, MB-05;
arm B (minibatch 4096): MB-02, MB-04, MB-06; pair k is (MB-0{2k-1}, MB-0{2k}).

Usage, from the repository root:

    python -m ...analysis.minibatch_check RUNS_DIR OUTPUT.json
    python -m ...analysis.minibatch_check RUNS_DIR OUTPUT.json --kill-check A_LABEL B_LABEL

Exit codes: 0 a verdict (MET or NOT MET) was written, or the kill check
passed; 3 the kill check failed (the queue stops); 2 missing or invalid
data (an error, never counted as a result).
"""

import argparse
import json
import math
import re
import sys
from pathlib import Path

ITERATIONS = 3000
SETTLE_EPISODES = 5  # Mean episodes per iteration over the next 100 iterations.
WINDOW = 100
COEXIST_PER_RUN = 35  # of 50; the lowest of BE-01..BE-05.
COEXIST_POOLED_MARGIN = 15  # of 150: B pooled >= A pooled - 15.
RETURN_RATIO = 0.8
SPEED_RATIO = 0.75
PAIRS = (("mb01", "mb02"), ("mb03", "mb04"), ("mb05", "mb06"))
RETURNS = ("return_end", "predator_return_end", "prey_return_end")
LINE = re.compile(r"^iter (\d+)/(\d+)\s+episode_return_mean=(\S+)\s+num_episodes=(\S+)\s+module_returns=(\{.*\})\s+([\d.]+)s$")
MODULE = re.compile(r"'(predator|prey)_policy': (?:np\.float64\()?([-+\w.]+)\)?")


class DataError(Exception):
    pass


def _number(text):
    try:
        value = float(text)
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def parse_log(path):
    """Per iteration: dict with return, predator, prey (None when no episode
    ended), episodes (0 when none) and seconds."""
    rows = []
    for line in Path(path).read_text().splitlines():
        match = LINE.match(line)
        if match:
            modules = dict(MODULE.findall(match.group(5)))
            rows.append(
                {
                    "return": _number(match.group(3)),
                    "predator": _number(modules["predator"]) if "predator" in modules else None,
                    "prey": _number(modules["prey"]) if "prey" in modules else None,
                    "episodes": _number(match.group(4)) or 0.0,
                    "seconds": float(match.group(6)),
                }
            )
    return rows


def settled_at(episodes):
    """First iteration (1-based) from which the mean episodes per iteration
    over the next WINDOW iterations is at most SETTLE_EPISODES; None if none."""
    for start in range(len(episodes) - WINDOW + 1):
        if sum(episodes[start : start + WINDOW]) / WINDOW <= SETTLE_EPISODES:
            return start + 1
    return None


def _mean_end(rows, key):
    values = [r[key] for r in rows[-WINDOW:] if r[key] is not None]
    return sum(values) / len(values) if values else None


def run_metrics(runs_dir, label, need_time=True):
    runs_dir = Path(runs_dir)
    logs = sorted(runs_dir.glob(f"train_{label}_*.log"))
    if len(logs) != 1:
        raise DataError(f"{label}: expected one training log, found {len(logs)}")
    rows = parse_log(logs[0])
    if not rows:
        raise DataError(f"{label}: no iterations in {logs[0]}")
    episodes = [r["episodes"] for r in rows]
    metrics = {
        "log": str(logs[0]),
        "iterations": len(rows),
        "iteration_hours": sum(r["seconds"] for r in rows) / 3600,
        "settled_at": settled_at(episodes),
        "episodes_end": sum(episodes[-WINDOW:]) / min(WINDOW, len(episodes)),
        "return_end": _mean_end(rows, "return"),
        "predator_return_end": _mean_end(rows, "predator"),
        "prey_return_end": _mean_end(rows, "prey"),
    }
    timing = runs_dir / f"time_{label}.txt"
    if timing.is_file():
        start, end = (float(x) for x in timing.read_text().split())
        metrics["wall_hours"] = (end - start) / 3600
    elif need_time:
        raise DataError(f"{label}: no elapsed time {timing}")
    check = runs_dir / f"final_check_{label}.json"
    if not check.is_file():
        raise DataError(f"{label}: no final check {check}")
    summary = json.loads(check.read_text())["summary"]
    if summary.get("episodes") != 50 or not isinstance(summary.get("coexisting"), int):
        raise DataError(f"{label}: final check is not 50 episodes with a coexisting count")
    metrics["coexisting"] = summary["coexisting"]
    return metrics


def per_run_bars(m):
    """T2 and the per-run part of T3 for an arm-B run. (A run whose last 100
    iterations average at most 5 episodes has settled by definition, so
    settling is reported but not a separate bar.)"""
    return {
        "T2_complete": m["iterations"] == ITERATIONS,
        "T2_episodes_end": m["episodes_end"] <= SETTLE_EPISODES,
        "T3_coexisting": m["coexisting"] >= COEXIST_PER_RUN,
    }


def pair_speed(a, b):
    return b["wall_hours"] <= SPEED_RATIO * a["wall_hours"]


def verdict(pairs):
    a_runs, b_runs = [p[0] for p in pairs], [p[1] for p in pairs]
    for m in a_runs + b_runs:
        missing = [k for k in RETURNS if m[k] is None]
        if missing:
            raise DataError(f"{m['log']}: no {missing} in the last {WINDOW} iterations")
    mean = lambda xs: sum(xs) / len(xs)
    a_pooled = sum(m["coexisting"] for m in a_runs)
    b_pooled = sum(m["coexisting"] for m in b_runs)
    returns = {f"{arm}_{k}": mean([m[k] for m in runs]) for arm, runs in (("A", a_runs), ("B", b_runs)) for k in RETURNS}
    tests = {
        "T1_speed": all(pair_speed(a, b) for a, b in pairs),
        "T2_sustainable": all(per_run_bars(m)[k] for m in b_runs for k in ("T2_complete", "T2_episodes_end")),
        "T3_coexistence": all(per_run_bars(m)["T3_coexisting"] for m in b_runs) and b_pooled >= a_pooled - COEXIST_POOLED_MARGIN,
        "T4_return": all(returns[f"B_{k}"] >= RETURN_RATIO * returns[f"A_{k}"] for k in RETURNS),
    }
    return tests, {"A_coexisting": a_pooled, "B_coexisting": b_pooled, **returns}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs_dir")
    parser.add_argument("output")
    parser.add_argument("--kill-check", nargs=2, metavar=("A_LABEL", "B_LABEL"), default=None)
    args = parser.parse_args()
    try:
        if args.kill_check:
            a, b = (run_metrics(args.runs_dir, label) for label in args.kill_check)
            bars = {**per_run_bars(b), "T1_pair_speed": pair_speed(a, b)}
            out = {"A": a, "B": b, "bars": bars}
            Path(args.output).write_text(json.dumps(out, indent=1))
            print(json.dumps(out, indent=1))
            sys.exit(0 if all(bars.values()) else 3)
        pairs = [(run_metrics(args.runs_dir, a), run_metrics(args.runs_dir, b)) for a, b in PAIRS]
        tests, pooled = verdict(pairs)
    except (DataError, OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        sys.exit(2)
    out = {
        "pairs": [{"A": a, "B": b} for a, b in pairs],
        "tests": tests,
        "pooled": pooled,
        "verdict": "MET" if all(tests.values()) else "NOT MET",
    }
    Path(args.output).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
