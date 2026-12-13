"""Gifts in the two-food world: what is a gift of meat or fruit worth in births against its cost, and how often could a
predator give? Registered in PREREG.md.

    .conda/bin/python -m predpreygrass.non_evolutionary.discrete_space.complementary_gift_screen.screen --out <dir> --workers 10
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from predpreygrass.non_evolutionary.discrete_space.complementary_gift_screen import engine

# ---- registered settings (PREREG.md) ----
RATIO, COST, OFTEN = 3.0, 0.01, 0.05
BOOT, BOOT_SEED, BOOT_SHARE = 100, 0, 0.95
INTERVALS, INTERVAL_SEED = 1000, 1
MIN_PAIRS = 1000
MIN_EPISODES = 0.90
HALFWAY, HALFWAY_LEVEL, HALFWAY_SEED = 200, 0.04, 2
CELLS = tuple(engine.CELLS)
FIELDS = ("n", "w", "wB", "wC", "wA", "B", "C", "A", "giver_steps", "predator_steps")


# ---- playing episodes --------------------------------------------------------------

_CACHE = {}
_STOP = None  # set in every worker: raised by the first episode that fails


def _init(stop=None):
    import torch

    global _STOP
    _STOP = stop
    torch.set_num_threads(1)
    engine.use_fast_positions()


def _guarded(task):
    """One episode; None, without playing, once an episode has failed in any worker."""
    if _STOP is not None and _STOP.is_set():
        return None
    try:
        return _play(task)
    except BaseException:
        if _STOP is not None:
            _STOP.set()
        raise


def _play(task):
    world, model, index = task
    if (world, model) not in _CACHE:
        config, modules = engine.load_world(engine.WORLDS[world]["models"][model])
        env, branch = engine.RecordingEnv(config), engine.RecordingEnv(config)
        branch.reset(seed=0)
        _CACHE[(world, model)] = (env, branch, modules)
    env, branch, modules = _CACHE[(world, model)]
    return engine.episode(world, model, index, env, branch, modules)


def tasks(first, last, worlds=("shared",)):
    """Episodes first..last-1 of every model of the given worlds, models taking turns."""
    out = []
    for index in range(first, last):
        for world in worlds:
            for model in engine.WORLDS[world]["models"]:
                if index < engine.WORLDS[world]["episodes"]:
                    out.append((world, model, index))
    return out


def run(todo, done, path, workers, label):
    """Play the episodes not yet on file and append each to `path` as it finishes. If one fails, no further episode is
    started and the failure is raised; an episode that was being played may still end and be written, a valid record."""
    todo = [t for t in todo if t not in done]
    start = time.time()
    if Path(path).exists() and Path(path).stat().st_size and not open(path, "rb").read()[-1:] == b"\n":
        open(path, "a").write("\n")  # a line cut off by a kill: closed here, left out by load()
    stop = multiprocessing.Event()
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(stop,)) as pool, open(path, "a") as out:
        futures = [pool.submit(_guarded, t) for t in todo]
        try:
            for k, future in enumerate(as_completed(futures), 1):
                record = future.result()
                if record is None:  # not played: an episode failed in a worker, and its failure follows
                    continue
                out.write(json.dumps(record) + "\n")
                out.flush()
                if k % 20 == 0 or k == len(todo):
                    print(f"{label}: {k} of {len(todo)} episodes, {time.time() - start:.0f} s", flush=True)
            if stop.is_set():
                raise RuntimeError("an episode failed in a worker")
        except BaseException:
            stop.set()
            for future in futures:
                future.cancel()
            raise


def load(path):
    """The episodes on file, each (world, model, index) once. A line cut off by a kill is left out (that episode is then
    played again); a second copy of an episode is left out too, so no episode can count twice."""
    out, seen = [], set()
    if Path(path).exists():
        for line in open(path):
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            key = (record["world"], record["model"], record["index"])
            if key not in seen:
                seen.add(key)
                out.append(record)
    return out


def _fingerprint(run_name) -> str:
    """sha256 over a saved run's configuration and every file of the checkpoint that is played."""
    config_path, checkpoint = engine.world_paths(run_name)
    digest = hashlib.sha256()
    for name, f in [("run_config.json", Path(config_path))] + sorted(
            (str(f.relative_to(checkpoint)), f) for f in Path(checkpoint).rglob("*") if f.is_file()):
        content = f.read_bytes()
        digest.update(f"{name}:{len(content)}:".encode() + content)
    return digest.hexdigest()


def manifest() -> dict:
    """What the episodes on file were made with: the registered settings, the code and the trained models. A run may
    only be continued with the same."""
    here = Path(__file__).resolve().parent
    files = [here / "engine.py", here / "screen.py", Path(engine.envmod.__file__)]
    return {"files": {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
            "models": {f"{world} {model}": _fingerprint(run_name) for world, spec in engine.WORLDS.items()
                       for model, run_name in spec["models"].items()},
            "settings": {"gift": engine.GIFT, "keep": engine.KEEP, "reach": engine.REACH, "horizon": engine.HORIZON,
                         "pairs": engine.PAIRS, "window": list(engine.WINDOW), "cells": {k: list(v) for k, v in engine.CELLS.items()},
                         "worlds": json.loads(json.dumps(engine.WORLDS)), "checkpoint": engine.CHECKPOINT}}


def claim(out) -> None:
    """Refuse a folder whose episodes were made with other code, settings or models, or whose make is unknown; else note
    in it what this run is made with."""
    made_with, now = out / "manifest.json", manifest()
    if made_with.exists():
        if json.loads(made_with.read_text()) != now:
            raise SystemExit(f"{out} holds episodes made with other code, settings or models; use a new folder")
    elif (out / "episodes.jsonl").exists() and (out / "episodes.jsonl").stat().st_size:
        raise SystemExit(f"{out} holds episodes but no record of what they were made with; use a new folder")
    made_with.write_text(json.dumps(now, indent=1))


# ---- sums per episode --------------------------------------------------------------


def weight(trial) -> float:
    """A drawn pair stands for all givers of its cell at that saved state."""
    return trial["givers"] / trial["drawn"]


def episode_sums(record, cell, keep=lambda trial: True) -> np.ndarray:
    """One row of FIELDS for an episode and a cell: number of drawn pairs, weights, weighted and plain sums of the
    benefit, the cost and the difference in births of all predators, and the counts behind "how often"."""
    n = w = wB = wC = wA = B = C = A = 0.0
    for t in record["trials"]:
        if t["cell"] != cell or not keep(t):
            continue
        b = t["receiver_births_gift"] - t["receiver_births_none"]
        c = t["giver_births_none"] - t["giver_births_gift"]
        a = t["all_births_gift"] - t["all_births_none"]
        k = weight(t)
        n, w, wB, wC, wA, B, C, A = n + 1, w + k, wB + k * b, wC + k * c, wA + k * a, B + b, C + c, A + a
    tally = record["tally"]
    return np.array([n, w, wB, wC, wA, B, C, A, tally["giver_steps"][cell], tally["predator_steps"]])


def table(records, cell, keep=lambda trial: True) -> np.ndarray:
    """Rows of episode_sums, in the order of the episodes' index (so resamples do not depend on the order on file)."""
    rows = [episode_sums(r, cell, keep) for r in sorted(records, key=lambda r: r["index"])]
    return np.array(rows).reshape(-1, len(FIELDS))


def measures(total) -> dict:
    """Benefit, cost and how often from summed FIELDS. NaN where there are no pairs."""
    s = dict(zip(FIELDS, total))
    div = lambda x, y: float(x / y) if y > 0 else float("nan")  # noqa: E731
    return {"pairs": int(s["n"]), "benefit": div(s["wB"], s["w"]), "cost": div(s["wC"], s["w"]),
            "all_births": div(s["wA"], s["w"]), "benefit_plain": div(s["B"], s["n"]), "cost_plain": div(s["C"], s["n"]),
            "all_births_plain": div(s["A"], s["n"]), "often": div(s["giver_steps"], s["predator_steps"])}


def meets(m) -> bool:
    """The three bars. False without pairs."""
    if m["pairs"] == 0:
        return False
    return bool(m["benefit"] > 0 and m["benefit"] >= RATIO * m["cost"] and m["cost"] >= COST and m["often"] >= OFTEN)


def meets_alone(m) -> bool:
    """What each model alone has to show."""
    if m["pairs"] == 0:
        return False
    return bool(m["benefit"] > 0 and m["cost"] > 0 and m["benefit"] >= RATIO * m["cost"] and m["often"] >= OFTEN)


def resamples(tables, n, seed):
    """n resamples of whole episodes, drawn with replacement within each model; yields the pooled sums."""
    rng = np.random.default_rng(seed)
    for _ in range(n):
        total = np.zeros(len(FIELDS))
        for rows in tables:
            if len(rows):
                total += rows[rng.integers(0, len(rows), len(rows))].sum(axis=0)
        yield total


def interval(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    return [float(np.percentile(values, 5)), float(np.percentile(values, 95))] if len(values) else [float("nan")] * 2


# ---- one cell ------------------------------------------------------------------------


def cell_result(by_model, cell) -> dict:
    """Everything registered for a cell of one world. `by_model`: {model: its episode records}."""
    tables = [table(records, cell) for records in by_model.values()]
    pooled = measures(sum(t.sum(axis=0) for t in tables))
    alone = {model: measures(t.sum(axis=0)) for model, t in zip(by_model, tables)}
    held = sum(meets(measures(total)) for total in resamples(tables, BOOT, BOOT_SEED))
    boot = [measures(total) for total in resamples(tables, INTERVALS, INTERVAL_SEED)]
    spans = {"benefit": interval([b["benefit"] for b in boot]), "cost": interval([b["cost"] for b in boot]),
             "benefit_minus_3_cost": interval([b["benefit"] - RATIO * b["cost"] for b in boot]),
             "all_births": interval([b["all_births"] for b in boot]), "often": interval([b["often"] for b in boot])}
    bars = meets(pooled)
    each = all(meets_alone(m) for m in alone.values())
    stable = held >= BOOT_SHARE * BOOT
    enough = pooled["pairs"] >= MIN_PAIRS
    out = {**pooled, "by_model": alone, "intervals": spans, "resamples_meeting_bars": held, "meets_bars": bars,
           "each_model": each, "stable": stable, "enough_pairs": enough, "passes": bars and each and stable and enough,
           "all_but_pairs": bars and each and stable and not enough}
    out["reading"] = "passes" if out["passes"] else reading(pooled, spans)
    return out


def reading(pooled, spans) -> str:
    """The first registered reading that applies to a cell that does not pass. Without a measurement: could not tell."""
    if pooled["often"] < OFTEN:
        return "too seldom"
    if np.isnan(pooled["often"]) or pooled["pairs"] == 0 or np.isnan(spans["cost"] + spans["benefit_minus_3_cost"]).any():
        return "could not tell"
    if spans["benefit_minus_3_cost"][1] < 0:
        return "worth less than 3 times its cost"
    if spans["cost"][0] <= 0:
        return "no cost shown"
    return "could not tell"


def outcome(cells, played) -> str:
    """PASSED first; INCONCLUSIVE only if no cell passes."""
    if any(c["passes"] for c in cells.values()):
        return "PASSED"
    short = any(n < MIN_EPISODES * engine.WORLDS["shared"]["episodes"] for n in played.values())
    if short or any(c["all_but_pairs"] for c in cells.values()):
        return "INCONCLUSIVE"
    return "NOT PASSED"


# ---- reported, not judged ----------------------------------------------------------------


def reported(by_model, cell) -> dict:
    """Composition of the drawn pairs and the splits by sex, for one cell of one world."""
    records = [r for rs in by_model.values() for r in rs]
    trials = [t for r in records for t in r["trials"] if t["cell"] == cell]
    share = lambda key: float(np.mean([t[key] for t in trials])) if trials else float("nan")  # noqa: E731
    out = {"same_band": share("same_band"), "parent_child": share("parent_child"),
           "receiver_alive_gift": share("receiver_alive_gift"), "receiver_alive_none": share("receiver_alive_none"),
           "giver_alive_gift": share("giver_alive_gift"), "giver_alive_none": share("giver_alive_none"),
           "giver_store": share("giver_store"), "receiver_store": share("receiver_store"), "by_sex": {}}
    for giver_female in (False, True):
        for receiver_female in (False, True):
            keep = lambda t, g=giver_female, r=receiver_female: t["giver_female"] == g and t["receiver_female"] == r  # noqa: E731
            m = measures(sum(table(rs, cell, keep).sum(axis=0) for rs in by_model.values()))
            name = f"{'female' if giver_female else 'male'} to {'female' if receiver_female else 'male'}"
            out["by_sex"][name] = {k: m[k] for k in ("pairs", "benefit", "cost")}
    tally = lambda key: sum(r["tally"][key][cell] for r in records)  # noqa: E731
    steps = sum(r["tally"]["predator_steps"] for r in records)
    out["often_reach_5"] = tally("giver_steps_wide") / steps if steps else float("nan")
    out["receiver_share_of_steps"] = tally("receiver_steps") / steps if steps else float("nan")
    out["receiver_has_giver"] = (tally("receiver_steps_with_giver") / tally("receiver_steps")
                                 if tally("receiver_steps") else float("nan"))
    return out


def food_left(records) -> dict:
    """Food left at death in the episodes without gifts, by cause of death, and as a share of the food taken in."""
    out, taken = {}, sum(r["intake"]["meat"] + r["intake"]["fruit"] for r in records)
    left_all = 0.0
    for cause in ("fruit", "meat", "hunt"):
        n = sum(r["deaths"][cause]["n"] for r in records)
        meat = sum(r["deaths"][cause]["meat_left"] for r in records)
        fruit = sum(r["deaths"][cause]["fruit_left"] for r in records)
        left_all += meat + fruit
        out[cause] = {"deaths": n, "meat_left_each": meat / n if n else float("nan"),
                      "fruit_left_each": fruit / n if n else float("nan"), "share_of_food_taken": (meat + fruit) / taken if taken else float("nan")}
    out["all"] = {"share_of_food_taken": left_all / taken if taken else float("nan"), "food_taken": taken,
                  "meat_taken": sum(r["intake"]["meat"] for r in records), "episodes": len(records),
                  "mean_length": float(np.mean([r["length"] for r in records])) if records else float("nan"),
                  "births_per_episode": float(np.mean([r["births_total"] for r in records])) if records else float("nan")}
    return out


def swaps(by_model) -> dict:
    """Share of predator-steps in which a predator is part of at least one pair that could swap meat for fruit (reported
    only): pooled and for each model, in total and by the sex of the one with meat and of the one with fruit."""
    def shares(records):
        steps = sum(r["tally"]["predator_steps"] for r in records)
        return {kind: sum(r["tally"]["swap_steps"][kind] for r in records) / steps if steps else float("nan")
                for kind in engine.SWAPS}
    return {"pooled": shares([r for rs in by_model.values() for r in rs]), **{model: shares(rs) for model, rs in by_model.items()}}


# ---- halfway and verdict -------------------------------------------------------------------


def split(records, world):
    return {model: [r for r in records if r["world"] == world and r["model"] == model] for model in engine.WORLDS[world]["models"]}


def halfway(records) -> dict:
    """Only how often a predator is a giver, in the first HALFWAY episodes of each Shared model. Stop if the 99th
    percentile of 1,000 resamples lies below HALFWAY_LEVEL in every cell."""
    by_model = {m: [r for r in rs if r["index"] < HALFWAY] for m, rs in split(records, "shared").items()}
    out = {}
    for cell in CELLS:
        tables = [table(rs, cell) for rs in by_model.values()]
        often = [measures(total)["often"] for total in resamples(tables, INTERVALS, HALFWAY_SEED)]
        out[cell] = {"often": measures(sum(t.sum(axis=0) for t in tables))["often"], "percentile_99": float(np.percentile(often, 99))}
    out["stop"] = all(out[cell]["percentile_99"] < HALFWAY_LEVEL for cell in CELLS)
    return out


def verdict(records, stopped=False) -> dict:
    shared, unshared = split(records, "shared"), split(records, "unshared")
    cells = {cell: cell_result(shared, cell) for cell in CELLS}
    played = {model: len(rs) for model, rs in shared.items()}
    out = {"outcome": "NOT PASSED" if stopped else outcome(cells, played), "stopped_at_halfway": stopped,
           "episodes": {"shared": played, "unshared": {m: len(rs) for m, rs in unshared.items()}}, "cells": cells,
           "reported": {"shared": {cell: reported(shared, cell) for cell in CELLS},
                        "food_left_shared": food_left([r for rs in shared.values() for r in rs]),
                        "swap_shared": swaps(shared)}}
    if any(unshared.values()):
        out["unshared"] = {cell: {**cell_result(unshared, cell), **reported(unshared, cell)} for cell in CELLS}
        out["reported"]["food_left_unshared"] = food_left([r for rs in unshared.values() for r in rs])
        out["reported"]["swap_unshared"] = swaps(unshared)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    lock = open(a.out / "lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)  # one writer at a time
    except OSError:
        raise SystemExit(f"another run is writing to {a.out}")
    claim(a.out)
    path = a.out / "episodes.jsonl"
    done = lambda: {(r["world"], r["model"], r["index"]) for r in load(path)}  # noqa: E731
    run(tasks(0, HALFWAY), done(), path, a.workers, "first half")
    check = halfway(load(path))
    (a.out / "halfway.json").write_text(json.dumps(check, indent=1))
    print("halfway, how often only:", json.dumps(check), flush=True)
    if not check["stop"]:
        rest = tasks(HALFWAY, engine.WORLDS["shared"]["episodes"]) + tasks(0, engine.WORLDS["unshared"]["episodes"], ("unshared",))
        run(rest, done(), path, a.workers, "second half and the unshared world")
    v = verdict(load(path), stopped=check["stop"])
    (a.out / "verdict.json").write_text(json.dumps(v, indent=1))
    print(json.dumps({"outcome": v["outcome"], "cells": {c: v["cells"][c]["reading"] for c in CELLS}}, indent=1))


if __name__ == "__main__":
    main()
