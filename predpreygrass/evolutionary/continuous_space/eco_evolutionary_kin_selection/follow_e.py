"""Follow-up E (DESIGN.md, pre-registered 2026-12-04): is helping parents and
children more than drift?

Follow-up D repeated with four replicate runs per checkpoint and arm, which
differ only in the help seed (SEEDS = 1-4; D's seed 0 is not reused).
LoggingParentChildHelping is D's world plus a log, which draws no random
numbers, so seed 0 reproduces D exactly (tested):

- at each catcher event, the number of living hunters at d <= 1 (the family
  pool), in every arm;
- for each help, the recipient's relation to the catcher: "parent" (the
  catcher's parent, or a co-copy of it), "child" (the reverse), "copy"
  (d = 0: co-copies), or "other" (global arm, not family); and its r.

The gate (on H, the mean over the replicates of h_late per checkpoint and
arm): supported if H family > H neutral in >= 5 of 6, H global < H neutral
in >= 5 of 6, and the mean over checkpoints of H family - H neutral >= 0.1;
not supported if H family <= H neutral in >= 3 of 6; else inconclusive. H is
missing when fewer than MIN_REPLICATES replicates have an h_late; a missing H
counts as failing every check that uses it (condition 3 needs all six).

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_e OUT \\
        --checkpoints DIR [DIR ...] [--seeds 1 2 3 4] [--episodes 200] [--workers N]
    python -m ... follow_e OUT --report

writes OUT/<arm>_<checkpoint>_s<seed>.json per run, then OUT/summary.json and
OUT/output.txt.
"""

import argparse
import json
import os
import re
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_b import ARMS, C, EPISODES, h_late
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_d import (
    FAMILY_D,
    K,
    ParentChildHelpingDeerStagHunt,
    run_name,
)
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.relatedness import NEUTRAL

SEEDS = (1, 2, 3, 4)
MIN_REPLICATES = 3
RELATIONS = ("parent", "child", "copy", "other")


class LoggingParentChildHelping(ParentChildHelpingDeerStagHunt):
    def __init__(self, config=None, arm="neutral", help_seed=0):
        self.log = self._new_log()
        super().__init__(config, arm=arm, help_seed=help_seed)

    @staticmethod
    def _new_log():
        return {
            "pool_events": 0,
            "pool_size_sum": 0,
            "no_family": 0,
            "relations": {rel: {"n": 0, "r_sum": 0.0, "r_count": 0} for rel in RELATIONS},
        }

    def reset(self, *, seed=None, options=None):
        result = super().reset(seed=seed, options=options)
        self.log = self._new_log()
        return result

    def relation(self, a, b):
        """The relation of b to a: parent, child, copy (d = 0) or other."""
        up_a, up_b = self.ancestry(a), self.ancestry(b)
        shared = up_a.keys() & up_b.keys()
        if not shared:
            return "other"
        c = min(shared, key=lambda x: (up_a[x] + up_b[x], up_a[x]))
        d = up_a[c] + up_b[c]
        if d > FAMILY_D:
            return "other"
        if d == 0:
            return "copy"
        return "parent" if up_a[c] == 1 else "child"

    @staticmethod
    def _r(catcher, recipient, living):
        if len(living) < 2:
            return None
        g = np.array([p.genome[NEUTRAL] for p in living], dtype=float)
        if g.var() <= 1e-12:
            return None
        z = (g - g.mean()) / g.std()
        index = {id(p): i for i, p in enumerate(living)}
        return float(z[index[id(catcher)]] * z[index[id(recipient)]]) + 1.0 / (len(living) - 1)

    def _help(self, catcher, living):
        # The log first: it draws no random numbers.
        me = self.uid[catcher.id]
        family = [
            p for p in living if p is not catcher and (d := self.family_distance(me, self.uid[p.id])) is not None and d <= FAMILY_D
        ]
        self.log["pool_events"] += 1
        self.log["pool_size_sum"] += len(family)
        self.log["no_family"] += 0 if family else 1
        # Follow-up D's act, unchanged (same draws in the same order).
        self.help_stats["catcher_events"] += 1
        if self.arm == "neutral":
            return
        if self.help_rng.random() >= self.h[me]:
            return
        self.help_stats["intended"] += 1
        pool = self._pool(catcher, living)
        if not pool:
            self.help_stats["no_recipient"] += 1
            return
        recipient = pool[int(self.help_rng.integers(len(pool)))]
        if catcher.energy < C:
            self.help_stats["unable"] += 1
            return
        catcher.energy -= C
        recipient.energy = min(float(self.max_energy["predator"]), recipient.energy + K * C)
        self.help_stats["helped"] += 1
        r = self._r(catcher, recipient, living)
        if r is not None:
            self.help_stats["r_sum"] += r
            self.help_stats["r_count"] += 1
        rel = self.log["relations"][self.relation(me, self.uid[recipient.id])]
        rel["n"] += 1
        if r is not None:
            rel["r_sum"] += r
            rel["r_count"] += 1

    def episode_row(self):
        row = super().episode_row()
        row["log"] = json.loads(json.dumps(self.log))
        return row


# --- Runs ------------------------------------------------------------------


def run(checkpoint, arm, seed, episodes=EPISODES, overrides=None):
    import torch

    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.checkpoints import (
        evaluation_env_config,
        load_actors,
    )
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.environment import pooled_gene_pool
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.evaluate import play

    torch.set_num_threads(1)
    config = evaluation_env_config(checkpoint, overrides)
    env = LoggingParentChildHelping(config, arm=arm, help_seed=seed)
    actors = load_actors(checkpoint, env)
    pool = pooled_gene_pool(config["gene_initial_pool"])
    rows = []
    for k in range(episodes):
        row = play(env, actors, k, pool if k == 0 else None)
        rows.append({"episode": k + 1, "outcome": row["outcome"], **env.episode_row()})
    return rows


def _job(args):
    checkpoint, arm, seed, episodes, out = args
    rows = run(checkpoint, arm, seed, episodes)
    path = Path(out) / f"{arm}_{run_name(checkpoint)}_s{seed}.json"
    path.write_text(json.dumps({"checkpoint": str(checkpoint), "arm": arm, "seed": seed, "rows": rows}) + "\n")
    return str(path)


# --- The gate ----------------------------------------------------------------


def replicate_means(late):
    """late: {checkpoint: {arm: [h_late or None per replicate]}} ->
    {checkpoint: {arm: H or None}}."""
    out = {}
    for c, arms in late.items():
        out[c] = {}
        for arm, values in arms.items():
            kept = [v for v in values if v is not None]
            out[c][arm] = float(np.mean(kept)) if len(kept) >= MIN_REPLICATES else None
    return out


def gate(means):
    """means: {checkpoint: {arm: H or None}}. The DESIGN.md gate."""
    cs = sorted(means)

    def have(c, *arms):
        return all(means[c].get(a) is not None for a in arms)

    above = sum(1 for c in cs if have(c, "family", "neutral") and means[c]["family"] > means[c]["neutral"])
    below = sum(1 for c in cs if have(c, "global", "neutral") and means[c]["global"] < means[c]["neutral"])
    not_above = sum(1 for c in cs if have(c, "family", "neutral") and means[c]["family"] <= means[c]["neutral"])
    complete = len(cs) == 6 and all(have(c, "family", "neutral") for c in cs)
    diffs = [means[c]["family"] - means[c]["neutral"] for c in cs if have(c, "family", "neutral")]
    mean_diff = float(np.mean(diffs)) if diffs else None
    if above >= 5 and below >= 5 and complete and mean_diff >= 0.1:
        verdict = "kin selection supported"
    elif not_above >= 3:
        verdict = "not supported"
    else:
        verdict = "inconclusive"
    return {
        "family_above_neutral": above,
        "global_below_neutral": below,
        "family_not_above_neutral": not_above,
        "mean_family_minus_neutral": mean_diff,
        "all_six_complete": complete,
        "verdict": verdict,
    }


_NAME = re.compile(r"^(family|global|neutral)_(.+)_s(\d+)$")


def report(out):
    out = Path(out)
    runs = []
    for p in sorted(out.glob("*_s*.json")):
        m = _NAME.match(p.stem)
        if m:
            runs.append((m.group(1), m.group(2), int(m.group(3)), json.loads(p.read_text())["rows"]))
    late = {}
    for arm, c, seed, rows in sorted(runs, key=lambda x: (x[1], ARMS.index(x[0]), x[2])):
        late.setdefault(c, {}).setdefault(arm, []).append(h_late(rows))
    means = replicate_means(late)
    g = gate(means)

    def fmt(v):
        return "n/a" if v is None else f"{v:.3f}"

    lines = ["checkpoint | H family | H global | H neutral | family replicates | global replicates | neutral replicates"]
    for c in sorted(means):
        reps = [", ".join(fmt(v) for v in late[c].get(arm, [])) for arm in ARMS]
        lines.append(f"{c} | " + " | ".join(fmt(means[c].get(arm)) for arm in ARMS) + " | " + " | ".join(reps))
    # diagnostics, pooled over checkpoints and replicates, per arm
    diag = {}
    for arm in ARMS:
        rs = [r for a, _, _, rows in runs if a == arm for r in rows]
        if not rs:
            continue
        rel = {k: {"n": 0, "r_sum": 0.0, "r_count": 0} for k in RELATIONS}
        for r in rs:
            for k in RELATIONS:
                for f in ("n", "r_sum", "r_count"):
                    rel[k][f] += r["log"]["relations"][k][f]
        helps = sum(v["n"] for v in rel.values())
        events = sum(r["log"]["pool_events"] for r in rs)
        diag[arm] = {
            "helps": helps,
            "relation_share": {k: (v["n"] / helps if helps else None) for k, v in rel.items()},
            "relation_r": {k: (v["r_sum"] / v["r_count"] if v["r_count"] else None) for k, v in rel.items()},
            "mean_family_pool": sum(r["log"]["pool_size_sum"] for r in rs) / events if events else None,
            "no_family_share": sum(r["log"]["no_family"] for r in rs) / events if events else None,
            "helps_per_catcher_event": sum(r["helped"] for r in rs) / max(1, sum(r["catcher_events"] for r in rs)),
            "max_generation": max((r["max_generation"] for r in rs if r["max_generation"] is not None), default=None),
        }
    lines += ["", "diagnostics (all episodes, pooled over checkpoints and replicates):"]
    for arm, d in diag.items():
        share = ", ".join(f"{k} {fmt(v)}" for k, v in d["relation_share"].items())
        rr = ", ".join(f"{k} {fmt(v)}" for k, v in d["relation_r"].items())
        lines.append(
            f"{arm}: helps/event {d['helps_per_catcher_event']:.3f}; family pool {fmt(d['mean_family_pool'])}; "
            f"no family {fmt(d['no_family_share'])}; recipients: {share}; r: {rr}"
        )
    lines += ["", json.dumps(g, indent=1)]
    summary = {"h_late": late, "H": means, "gate": g, "diagnostics": diag, "runs": len(runs)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "output.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--checkpoints", nargs="*", default=[])
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if not args.report:
        jobs = [(c, arm, s, args.episodes, args.out) for c in args.checkpoints for s in args.seeds for arm in ARMS]
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            for path in pool.map(_job, jobs):
                print("done", path, flush=True)
    report(args.out)


if __name__ == "__main__":
    main()
