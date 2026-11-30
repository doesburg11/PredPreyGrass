"""Batch runner + analysis for eco_evolutionary_erl_coevolution.

One tool for both the step-0 regression check and step-1 calibration/
comparison: runs (strategy x seed) jobs in parallel worker processes, one
JSON line per finished run in `<out-dir>/results.jsonl` (resume-safe: a
rerun skips every (tag, strategy, seed) already recorded), plus a per-run
population time series in `<out-dir>/timeseries/`.

Usage:
    # step 0 regression check: 20 seeds x 5 strategies, 50k-step budget
    python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.study run \\
        --preset step0 --seeds 1-20 --steps 50000 --workers 20 --out-dir ~/simulation_results/erl_results/coevo_step0

    # ...then compare against the erl_baldwin §9 logs, run-for-run
    python -m ...study analyze --out-dir ~/simulation_results/erl_results/coevo_step0 --compare-study

    # step 1 calibration: one tag per parameter setting, ERL only
    python -m ...study run --preset step1 --strategies ERL --seeds 1-8 --steps 30000 \\
        --tag thr14 --set carnivore_reproduction_energy_threshold=14 --out-dir .../coevo_step1_sweep

`end_reason` per run: "agent_extinct", "carnivore_extinct" (only possible
when immigration is off; the run then stops if `end_on_carnivore_extinction`
is set), or "budget". Survival time (§9's metric) is `agent_extinction_step`
or the budget; coexistence time (step 1's metric) is `end_step`.
"""

import argparse
import fcntl
import json
import os
import re
import time
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import (
    CARN_OBS_LAYOUTS,
    GENOME_CARNIVORE_MODES,
    N_ACTIONS,
    STRATEGIES,
)

_MEMORY = CARN_OBS_LAYOUTS["rich_memory"]

STUDY_LOGS = Path.home() / "simulation_results" / "erl_results" / "erl_full_study_logs"
STUDY_BUDGET = 1_000_000


def parse_seeds(text: str) -> list[int]:
    seeds = []
    for part in text.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            seeds.extend(range(int(lo), int(hi) + 1))
        else:
            seeds.append(int(part))
    return list(dict.fromkeys(seeds))  # dedupe, keep order


def parse_overrides(pairs: list[str]) -> dict:
    out = {}
    for pair in pairs:
        key, value = pair.split("=", 1)
        try:
            out[key] = json.loads(value)
        except json.JSONDecodeError:
            out[key] = value
    return out


def run_one(job: dict) -> dict:
    """Run a single world to extinction or budget. Top-level so worker processes can pickle it."""
    from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.config import PRESETS
    from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import ErlWorld

    cfg = {**PRESETS[job["preset"]], **job["overrides"], "strategy": job["strategy"], "seed": job["seed"]}
    for key in job["overrides"]:
        if key not in PRESETS[job["preset"]]:
            raise KeyError(f"--set {key}: not a config key")
    world = ErlWorld(cfg, np.random.default_rng(cfg["seed"]))
    end_on_carnivore = cfg.get("end_on_carnivore_extinction", False)

    # Step 2: one row per carnivore lifetime (deaths as they happen, survivors
    # at the end as censored) -- per-generation trait data for the Hunt
    # selection-vs-drift test. Only written when carnivores carry genomes.
    carn_rows = []
    if world.carnivore_mode in GENOME_CARNIVORE_MODES:
        world.on_carnivore_death = lambda c, step: carn_rows.append(_carnivore_record(c, step, censored=False))
    sample_every = job["sample_every"]
    prey_log = PreyLog(world, cfg.get("prey_log_mod", 0)) if cfg.get("prey_log_mod", 0) else None

    start = time.time()
    agent_ext = carnivore_ext = None
    series = []
    while world.current_step < job["steps"]:
        world.step()
        step = world.current_step
        counts = world.population_counts()
        if carnivore_ext is None and counts["carnivore"] == 0 and not world.immigration_active():
            carnivore_ext = step  # permanent: no immigration left to bring them back
        if step % sample_every == 0:
            series.append(_sample(world, counts))
        if counts["agent"] == 0:
            agent_ext = step
            break
        if carnivore_ext is not None and end_on_carnivore:
            break
    if not series or series[-1][0] != world.current_step:
        series.append(_sample(world, world.population_counts()))

    if agent_ext is not None:
        end_reason = "agent_extinct"
    elif carnivore_ext is not None and end_on_carnivore:
        end_reason = "carnivore_extinct"
    else:
        end_reason = "budget"

    n_prey_logged = None
    if prey_log is not None:
        n_prey_logged = prey_log.finish(
            Path(job["out_dir"]) / "prey_lineage" / f"{job['tag']}_{job['strategy']}_seed{job['seed']}.npz")

    ts_dir = Path(job["out_dir"]) / "timeseries"
    ts_dir.mkdir(parents=True, exist_ok=True)
    with open(ts_dir / f"{job['tag']}_{job['strategy']}_seed{job['seed']}.csv", "w") as f:
        f.write(",".join(SAMPLE_FIELDS) + "\n")
        f.writelines(",".join(str(v) for v in row) + "\n" for row in series)
    if world.carnivore_mode in GENOME_CARNIVORE_MODES:
        carn_rows.extend(_carnivore_record(c, world.current_step, censored=True) for c in world.carnivores if c.alive)
        carn_dir = Path(job["out_dir"]) / "carnivore_lineage"
        carn_dir.mkdir(parents=True, exist_ok=True)
        with open(carn_dir / f"{job['tag']}_{job['strategy']}_seed{job['seed']}.csv", "w") as f:
            fields = carnivore_fields(world.carn_obs_dim)
            f.write(",".join(fields) + "\n")
            f.writelines(",".join(str(row[k]) for k in fields) + "\n" for row in carn_rows)

    return {
        "tag": job["tag"],
        "preset": job["preset"],
        "overrides": job["overrides"],
        "strategy": job["strategy"],
        "seed": job["seed"],
        "budget": job["steps"],
        "end_step": world.current_step,
        "end_reason": end_reason,
        "agent_extinction_step": agent_ext,
        "carnivore_extinction_step": carnivore_ext,
        "final_agents": world.population_counts()["agent"],
        "final_carnivores": world.population_counts()["carnivore"],
        # Over the sampled series including the terminal row (so never empty).
        "mean_agents": float(np.mean([row[1] for row in series])),
        "mean_carnivores": float(np.mean([row[2] for row in series])),
        "deaths": {species: dict(counter) for species, counter in world.deaths.items()},
        "carnivore_births": world.carnivore_births,
        "carnivore_kills": world.carnivore_kills,
        "carnivore_steps": world.carnivore_steps,
        "carnivore_immigrants": world.carnivore_immigrants,
        "n_prey_logged": n_prey_logged,
        "wall_seconds": round(time.time() - start, 1),
    }


def run_identity(r: dict) -> tuple:
    """Everything that defines a tag's experiment besides strategy/seed. All
    rows under one tag must share it -- resume and analysis both check this."""
    return (r["preset"], json.dumps(r["overrides"], sort_keys=True), r["budget"])


def append_result(path: Path, result: dict):
    """One whole line per call under an exclusive lock, so several concurrent
    `study run` processes (e.g. one per sweep tag) can share results.jsonl."""
    with open(path, "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.write(json.dumps(result) + "\n")
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


SAMPLE_FIELDS = [
    "step", "agent_count", "carnivore_count", "carnivore_kills", "carnivore_steps",
    "carn_pursuit", "carn_avoid", "carn_generation", "carn_persist",
    # "mixed" competition test (0 otherwise): mutant count, per-type cumulative births/steps
    "carn_mutants", "resident_births", "mutant_births", "resident_steps", "mutant_steps",
    "resident_deaths", "mutant_deaths",
]


def _sample(world, counts) -> tuple:
    """One time-series row; kills/steps are cumulative, so a window's kill rate
    is d(kills)/d(carnivore_steps). The carn_* traits are NaN under "fsa"."""
    stats = world.carnivore_genome_stats()
    return (
        world.current_step, counts["agent"], counts["carnivore"], world.carnivore_kills,
        world.carnivore_steps, round(stats["carn_pursuit"], 4), round(stats["carn_avoid"], 4),
        round(stats["carn_generation"], 2), round(stats["carn_persist"], 4),
        sum(1 for c in world.carnivores if c.alive and c.ctype == 1),
        world.type_births[0], world.type_births[1], world.type_steps[0], world.type_steps[1],
        world.type_deaths[0], world.type_deaths[1],
    )


def carnivore_fields(obs_dim: int) -> list[str]:
    return (
        ["carnivore_id", "generation", "born_step", "death_step", "censored", "offspring_count", "kills",
         "live_persist"]
        + [f"w{i}_{j}" for i in range(obs_dim) for j in range(N_ACTIONS)]
        + [f"b{j}" for j in range(N_ACTIONS)]
    )


def _carnivore_record(c, death_step: int, censored: bool) -> dict:
    row = {
        "carnivore_id": c.carnivore_id, "generation": c.generation, "born_step": c.born_step,
        "death_step": death_step, "censored": int(censored), "offspring_count": c.offspring_count,
        "kills": c.kills,
        # "erl" + "rich_memory": the LEARNED persistence at death (mean previous-move i ->
        # action i of the live network); the genome's is in the w columns. NaN otherwise.
        "live_persist": round(float(np.mean([c.live_weights[_MEMORY["prev"] + j, j] for j in range(N_ACTIONS)])), 5)
        if c.live_weights is not None and c.live_weights.shape[0] == _MEMORY["dim"] else float("nan"),
    }
    for i in range(c.genome.action_weights.shape[0]):
        for j in range(N_ACTIONS):
            row[f"w{i}_{j}"] = round(float(c.genome.action_weights[i, j]), 5)
    for j in range(N_ACTIONS):
        row[f"b{j}"] = round(float(c.genome.action_bias[j]), 5)
    return row


_MASK64 = (1 << 64) - 1
PREY_LOG_NAMESPACE = 0xB0B12


def splitmix64(x: int) -> int:
    """Standard SplitMix64 finaliser (Steele, Lea & Flood 2014), modulo 2^64."""
    z = (x + 0x9E3779B97F4A7C15) & _MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    return z ^ (z >> 31)


def prey_logged(agent_id: int, mod: int) -> bool:
    """§12 logging rule: deterministic, no random draws, not periodic in the id."""
    return splitmix64(agent_id + PREY_LOG_NAMESPACE) % mod == 0


class PreyLog:
    """§12: one record per selected prey (deaths as they happen, survivors at the
    end as censored): innate action network A, the neutral markers, and the live
    (learned) action network at death. Installs `world.on_agent_death`; reads
    state only, never draws random numbers."""

    def __init__(self, world, mod: int):
        if world.n_prey_markers <= 0:
            raise ValueError("prey_log_mod needs prey_markers > 0")
        self.world, self.mod, self.rows = world, int(mod), []
        world.on_agent_death = lambda agent, step: self._record(agent, step, False)

    def _record(self, agent, death_step: int, censored: bool):
        if prey_logged(agent.agent_id, self.mod):
            self.rows.append((agent.agent_id, agent.born_step, agent.generation, death_step, int(censored),
                              agent.genome.action_weights.copy(), agent.genome.action_bias.copy(),
                              agent.marker_w.copy(), agent.marker_b.copy(),
                              agent.action_weights.copy(), agent.action_bias.copy()))

    def finish(self, path: Path) -> int:
        world = self.world
        for agent in world.agents:
            if agent.alive:
                self._record(agent, world.current_step, True)
        ids = [r[0] for r in self.rows]
        expected = [i for i in range(world._next_agent_id) if prey_logged(i, self.mod)]
        if sorted(ids) != expected:
            raise RuntimeError(f"prey log integrity: {len(ids)} records vs {len(expected)} selected births")
        cols = list(zip(*self.rows)) if self.rows else [[]] * 11
        path.parent.mkdir(parents=True, exist_ok=True)
        f32 = np.float32
        np.savez_compressed(
            path,
            agent_id=np.array(cols[0], dtype=np.int64), born_step=np.array(cols[1], dtype=np.int64),
            generation=np.array(cols[2], dtype=np.int64), death_step=np.array(cols[3], dtype=np.int64),
            censored=np.array(cols[4], dtype=np.int8),
            a_w=np.array(cols[5], dtype=f32), a_b=np.array(cols[6], dtype=f32),
            m_w=np.array(cols[7], dtype=f32), m_b=np.array(cols[8], dtype=f32),
            l_w=np.array(cols[9], dtype=f32), l_b=np.array(cols[10], dtype=f32),
        )
        return len(self.rows)


def load_results(out_dir: Path) -> list[dict]:
    path = out_dir / "results.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def cmd_run(args):
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from multiprocessing import Pool

    out_dir = Path(args.out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    overrides = parse_overrides(args.set)
    existing = [r for r in load_results(out_dir) if r["tag"] == args.tag]
    identity = (args.preset, json.dumps(overrides, sort_keys=True), args.steps)
    if existing and run_identity(existing[0]) != identity:
        raise SystemExit(
            f"tag {args.tag!r} already has results with a different setup "
            f"{run_identity(existing[0])} vs. now {identity} -- use a new --tag."
        )
    done = {(r["tag"], r["strategy"], r["seed"]) for r in existing}
    jobs = [
        {
            "tag": args.tag, "preset": args.preset, "overrides": overrides,
            "strategy": strategy, "seed": seed, "steps": args.steps,
            "sample_every": args.sample_every, "out_dir": str(out_dir),
        }
        for strategy in args.strategies.split(",")
        for seed in parse_seeds(args.seeds)
        if (args.tag, strategy, seed) not in done
    ]
    print(f"{len(jobs)} jobs to run ({len(done)} already done) -> {out_dir}", flush=True)
    if not jobs:
        return
    # Longest-expected first (ERL survives longest) so the tail isn't one straggler.
    order = {s: i for i, s in enumerate(["ERL", "L", "E", "B", "F"])}
    jobs.sort(key=lambda j: order.get(j["strategy"], 9))
    with Pool(args.workers) as pool:
        for i, result in enumerate(pool.imap_unordered(run_one, jobs), 1):
            append_result(out_dir / "results.jsonl", result)
            print(
                f"[{time.strftime('%H:%M:%S')}] {i}/{len(jobs)} {result['tag']} {result['strategy']} "
                f"seed {result['seed']}: {result['end_reason']} at {result['end_step']} "
                f"(agents {result['final_agents']}, carnivores {result['final_carnivores']}, "
                f"{result['wall_seconds']}s)",
                flush=True,
            )


def study_survival(strategy: str, seed: int) -> int | None:
    """Agent extinction step from erl_baldwin's §9 log, or STUDY_BUDGET if it survived."""
    path = STUDY_LOGS / f"{strategy}_seed{seed}.log"
    if not path.exists():
        return None
    text = path.read_text()
    m = re.search(r"extinction at step (\d+)", text)
    if m:
        return int(m.group(1))
    return STUDY_BUDGET if "Reached step limit" in text else None


def cmd_analyze(args):
    from scipy.stats import mannwhitneyu

    out_dir = Path(args.out_dir).expanduser()
    results = load_results(out_dir)
    if not results:
        print("no results")
        return
    for tag in sorted({r["tag"] for r in results}):
        rows = [r for r in results if r["tag"] == tag]
        if len({run_identity(r) for r in rows}) > 1:
            print(f"\n=== tag {tag!r}: SKIPPED -- rows with different setups: {sorted({run_identity(r) for r in rows})}")
            continue
        budget = rows[0]["budget"]
        print(f"\n=== tag {tag!r}  preset={rows[0]['preset']}  overrides={rows[0]['overrides']}  budget={budget:,}")
        print(f"{'strat':5s} {'n':>3s} {'median':>9s} {'mean':>9s} {'full':>5s}  {'agent-ext':>9s} {'carn-ext':>8s}"
              f" {'mean_agents':>11s} {'mean_carn':>9s}  deaths (agent: carnivore/starve/other)")
        by_strategy = {}
        for strategy in STRATEGIES:
            rs = [r for r in rows if r["strategy"] == strategy]
            if not rs:
                continue
            ends = np.array([r["end_step"] for r in rs])
            by_strategy[strategy] = ends
            full = np.mean([r["end_reason"] == "budget" for r in rs])
            n_agent_ext = sum(r["end_reason"] == "agent_extinct" for r in rs)
            n_carn_ext = sum(r["carnivore_extinction_step"] is not None for r in rs)
            d = {k: sum(r["deaths"]["agent"].get(k, 0) for r in rs) for k in ("carnivore", "starvation")}
            total = sum(sum(r["deaths"]["agent"].values()) for r in rs)
            other = total - d["carnivore"] - d["starvation"]
            share = (lambda x: f"{100 * x / total:.0f}%") if total else (lambda x: "-")
            mean_a = np.mean([r["mean_agents"] for r in rs if r["mean_agents"] is not None] or [np.nan])
            mean_c = np.mean([r["mean_carnivores"] for r in rs if r["mean_carnivores"] is not None] or [np.nan])
            print(f"{strategy:5s} {len(rs):3d} {np.median(ends):9,.0f} {ends.mean():9,.0f} {full:5.0%}  "
                  f"{n_agent_ext:9d} {n_carn_ext:8d} {mean_a:11.1f} {mean_c:9.1f}  "
                  f"{share(d['carnivore'])}/{share(d['starvation'])}/{share(other)}")
        # Runs that reach the budget are right-censored; with one common budget
        # per tag they are ties at `budget`, i.e. this tests the ordinal endpoint
        # "time to end, capped at budget" (the same test erl_baldwin §9 used).
        # `end_step` is agent survival under step 0 and coexistence time (either
        # species' extinction) under step 1.
        if "ERL" in by_strategy and len(by_strategy) > 1:
            for strategy, ends in by_strategy.items():
                if strategy == "ERL":
                    continue
                p = mannwhitneyu(by_strategy["ERL"], ends, alternative="two-sided").pvalue
                print(f"  ERL vs {strategy}: Mann-Whitney p={p:.2g}")

        if args.compare_study:
            # Step-0 regression check: every run must match §9 exactly, truncated to this budget.
            mismatches, compared = [], 0
            for r in rows:
                expected = study_survival(r["strategy"], r["seed"])
                if expected is None:
                    continue
                compared += 1
                got = r["agent_extinction_step"] if r["agent_extinction_step"] is not None else budget
                if min(expected, budget) != got:
                    mismatches.append((r["strategy"], r["seed"], min(expected, budget), got))
            print(f"  vs. erl_baldwin §9 logs: {compared - len(mismatches)}/{compared} runs match exactly")
            for m in mismatches:
                print(f"    MISMATCH {m[0]} seed {m[1]}: §9={m[2]} now={m[3]}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    run = sub.add_parser("run")
    from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.config import PRESETS
    run.add_argument("--preset", choices=sorted(PRESETS), default="step0")
    run.add_argument("--strategies", default=",".join(STRATEGIES))
    run.add_argument("--seeds", default="1-20", help="e.g. 1-20 or 1,5,9")
    run.add_argument("--steps", type=int, default=50_000, help="Step budget per run.")
    run.add_argument("--workers", type=int, default=20)
    run.add_argument("--sample-every", type=int, default=500, help="Population time-series resolution.")
    run.add_argument("--tag", default="default", help="Label for this parameter setting (sweeps).")
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                     help="Config override on top of the preset; repeatable.")
    run.add_argument("--out-dir", required=True)
    run.set_defaults(func=cmd_run)

    analyze = sub.add_parser("analyze")
    analyze.add_argument("--out-dir", required=True)
    analyze.add_argument("--compare-study", action="store_true",
                         help="Check every run against erl_baldwin's §9 logs (step-0 regression check).")
    analyze.set_defaults(func=cmd_analyze)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
