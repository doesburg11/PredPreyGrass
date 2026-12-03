"""Follow-up B (DESIGN.md, pre-registered 2026-12-03): does a helping gene
spread when help goes to family, and not when it goes to anyone?

HelpingDeerStagHunt is KinTrackingDeerStagHunt plus a heritable helping gene h
in [0, 1], kept outside the genome the policies observe:

- first-episode founders (an outside pool) get H0; later founders copy the h
  of the hunter they copy (kin_tracking's founder link), unmutated, as the
  genome; a newborn gets its parent's h + N(0, H_MUTATION_STD), clipped;
- at each catch, each catching hunter still alive helps with probability h
  (arms family and global): it gives C energy, if it has at least C, and a
  recipient gains K * C, capped at the energy maximum. The help is applied at
  the catch, before the catch's own energy is added (the parent world applies
  gains, costs and starvation in one method). No recipient: no help, no cost;
- family: a living hunter at pedigree distance d <= FAMILY_D, over the
  environment's whole lifetime (founder links count 0 births, so families
  carry over between episodes), drawn uniformly; global: any other living
  hunter, drawn uniformly; neutral: h is inherited but never acts;
- h, the help decisions and the recipient choice use their own generator
  (help_seed), so the neutral arm's episodes are the parent world's.

run(checkpoint, arm, episodes) plays consecutive episodes in one environment
with the checkpoint's frozen policies, as training does: the first episode's
founders come from the checkpoint's pooled gene pool (as evaluate.py), every
later one from the previous episode's survivors. Episode k uses seed k.

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_b OUT \\
        --checkpoints DIR [DIR ...] [--episodes 200] [--workers N]
    python -m ... follow_b OUT --report

writes OUT/<arm>_<run>.json per run, then OUT/summary.json and OUT/output.txt
with the gate (DESIGN.md).
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.kin_tracking import KinTrackingDeerStagHunt
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.relatedness import NEUTRAL

ARMS = ("family", "global", "neutral")
H0 = 0.5
H_MUTATION_STD = 0.05
C = 0.5
K = 1.75
FAMILY_D = 4
MAX_LINKS = 256
EPISODES = 200
LATE = (151, 200)  # episodes, 1-based, inclusive


class HelpingDeerStagHunt(KinTrackingDeerStagHunt):
    def __init__(self, config=None, arm="neutral", help_seed=0):
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        self.arm = arm
        self.help_rng = np.random.default_rng(np.random.SeedSequence([int(help_seed), 0x4E1F]))
        self.h = {}  # uid -> h
        self.life_parent = {}  # uid -> [parent uid or None, births], over the environment's lifetime
        self._ancestry = {}
        self.help_stats = self._new_help_stats()
        super().__init__(config)

    @staticmethod
    def _new_help_stats():
        return {"catcher_events": 0, "intended": 0, "helped": 0, "no_recipient": 0, "unable": 0, "r_sum": 0.0, "r_count": 0}

    # --- h and the lifetime pedigree --------------------------------------

    def _new_uid(self, predator, parent, births):
        uid = super()._new_uid(predator, parent, births)
        self.life_parent[uid] = [parent, births]
        if births:  # a newborn: mutate the parent's h
            h = self.h.get(parent, H0) + self.help_rng.normal(0.0, H_MUTATION_STD)
            self.h[uid] = float(min(1.0, max(0.0, h)))
        else:  # a founder: copy the h of the hunter it copies
            self.h[uid] = self.h.get(parent, H0) if parent is not None else H0
        return uid

    def ancestry(self, uid):
        """{ancestor uid: births from uid}, up to FAMILY_D births."""
        if uid not in self._ancestry:
            found, current, births = {uid: 0}, uid, 0
            for _ in range(MAX_LINKS):
                link = self.life_parent.get(current)
                if link is None or link[0] is None:
                    break
                births += link[1]
                if births > FAMILY_D:
                    break
                current = link[0]
                found.setdefault(current, births)
            self._ancestry[uid] = found
        return self._ancestry[uid]

    def family_distance(self, a, b):
        up_a, up_b = self.ancestry(a), self.ancestry(b)
        shared = up_a.keys() & up_b.keys()
        return min(up_a[c] + up_b[c] for c in shared) if shared else None

    def reset(self, *, seed=None, options=None):
        result = super().reset(seed=seed, options=options)
        self.help_stats = self._new_help_stats()
        return result

    # --- The act ------------------------------------------------------------

    def _pool(self, catcher, living):
        others = [p for p in living if p is not catcher]
        if self.arm == "global":
            return others
        me = self.uid[catcher.id]
        return [p for p in others if (d := self.family_distance(me, self.uid[p.id])) is not None and d <= FAMILY_D]

    def _help(self, catcher, living):
        self.help_stats["catcher_events"] += 1
        if self.arm == "neutral":
            return
        if self.help_rng.random() >= self.h[self.uid[catcher.id]]:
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
        if len(living) >= 2:
            g = np.array([p.genome[NEUTRAL] for p in living], dtype=float)
            if g.var() > 1e-12:
                z = (g - g.mean()) / g.std()
                index = {id(p): i for i, p in enumerate(living)}
                self.help_stats["r_sum"] += float(z[index[id(catcher)]] * z[index[id(recipient)]]) + 1.0 / (len(living) - 1)
                self.help_stats["r_count"] += 1

    def _energy(self, catches, eaten, terminateds, truncateds, infos):
        living = [p for p in self.predators if p.alive]
        for hunters, _, _ in catches:
            for catcher in hunters:
                if catcher.alive:
                    self._help(catcher, living)
        super()._energy(catches, eaten, terminateds, truncateds, infos)

    def episode_row(self):
        living = [p for p in self.predators if p.alive]
        hs = [self.h[self.uid[p.id]] for p in living]
        s = self.help_stats
        return {
            "hunters": len(living),
            "mean_h": float(np.mean(hs)) if hs else None,
            "max_generation": max((p.generation for p in living), default=None),
            **{k: v for k, v in s.items()},
        }


# --- Runs ------------------------------------------------------------------


def run(checkpoint, arm, episodes=EPISODES, overrides=None):
    import torch

    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.checkpoints import (
        evaluation_env_config,
        load_actors,
    )
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.environment import pooled_gene_pool
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.evaluate import play

    torch.set_num_threads(1)
    config = evaluation_env_config(checkpoint, overrides)
    env = HelpingDeerStagHunt(config, arm=arm, help_seed=0)
    actors = load_actors(checkpoint, env)
    pool = pooled_gene_pool(config["gene_initial_pool"])
    rows = []
    for k in range(episodes):
        row = play(env, actors, k, pool if k == 0 else None)
        rows.append({"episode": k + 1, "outcome": row["outcome"], **env.episode_row()})
    return rows


def _job(args):
    checkpoint, arm, episodes, out = args
    rows = run(checkpoint, arm, episodes)
    name = f"{arm}_{Path(checkpoint).resolve().parent.name if Path(checkpoint).name.startswith('checkpoint') else Path(checkpoint).name}"
    path = Path(out) / f"{name}.json"
    path.write_text(json.dumps({"checkpoint": str(checkpoint), "arm": arm, "rows": rows}) + "\n")
    return str(path)


def h_late(rows):
    """Mean of the episode-end mean h over the late episodes that end with
    hunters alive; None if none do."""
    values = [r["mean_h"] for r in rows if LATE[0] <= r["episode"] <= LATE[1] and r["mean_h"] is not None]
    return float(np.mean(values)) if values else None


def gate(late):
    """late: {checkpoint: {arm: h_late or None}}. The DESIGN.md gate."""
    checkpoints = sorted(late)
    above = sum(
        1
        for c in checkpoints
        if None not in (late[c].get("family"), late[c].get("neutral")) and late[c]["family"] > late[c]["neutral"]
    )
    below = sum(
        1
        for c in checkpoints
        if None not in (late[c].get("global"), late[c].get("neutral")) and late[c]["global"] < late[c]["neutral"]
    )
    not_above = sum(
        1
        for c in checkpoints
        if None not in (late[c].get("family"), late[c].get("neutral")) and late[c]["family"] <= late[c]["neutral"]
    )
    diffs = [
        late[c]["family"] - late[c]["global"] for c in checkpoints if None not in (late[c].get("family"), late[c].get("global"))
    ]
    mean_diff = float(np.mean(diffs)) if diffs else None
    if above >= 5 and below >= 5 and mean_diff is not None and mean_diff >= 0.1:
        verdict = "kin selection supported"
    elif not_above >= 3:
        verdict = "not supported"
    else:
        verdict = "inconclusive"
    return {
        "family_above_neutral": above,
        "global_below_neutral": below,
        "family_not_above_neutral": not_above,
        "mean_family_minus_global": mean_diff,
        "verdict": verdict,
    }


def report(out):
    out = Path(out)
    runs = [json.loads(p.read_text()) for p in sorted(out.glob("*_*.json")) if p.name != "summary.json"]
    late, lines = {}, []
    lines.append(
        "arm checkpoint | h_late | episodes ending with hunters (151-200) | max generation | helps per catcher event | recipient r"
    )
    for r in sorted(runs, key=lambda r: (r["checkpoint"], ARMS.index(r["arm"]))):
        rows = r["rows"]
        name = (
            Path(r["checkpoint"]).resolve().parent.name
            if Path(r["checkpoint"]).name.startswith("checkpoint")
            else Path(r["checkpoint"]).name
        )
        late.setdefault(name, {})[r["arm"]] = h_late(rows)
        late_rows = [x for x in rows if LATE[0] <= x["episode"] <= LATE[1]]
        events = sum(x["catcher_events"] for x in rows)
        helped = sum(x["helped"] for x in rows)
        rc = sum(x["r_count"] for x in rows)
        rs = sum(x["r_sum"] for x in rows)
        gen = max((x["max_generation"] for x in rows if x["max_generation"] is not None), default=None)
        hl = late[name][r["arm"]]
        lines.append(
            f"{r['arm']:<8} {name} | {'n/a' if hl is None else f'{hl:.3f}'} | {sum(x['hunters'] > 0 for x in late_rows)}/{len(late_rows)} | {gen} | "
            f"{helped / events if events else 0:.3f} | {'n/a' if not rc else f'{rs / rc:.3f}'}"
        )
    g = gate(late)
    lines += ["", json.dumps(g, indent=1)]
    (out / "summary.json").write_text(json.dumps({"h_late": late, "gate": g}, indent=1) + "\n")
    (out / "output.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--checkpoints", nargs="*", default=[])
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--workers", type=int, default=18)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if not args.report:
        jobs = [(c, arm, args.episodes, args.out) for c in args.checkpoints for arm in ARMS]
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            for path in pool.map(_job, jobs):
                print("done", path, flush=True)
    report(args.out)


if __name__ == "__main__":
    main()
