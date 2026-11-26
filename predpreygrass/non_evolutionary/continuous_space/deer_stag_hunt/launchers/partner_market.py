"""Step 3 of EvolvedCooperation's partner_choice_fairness/PREREG_SCREEN.md (descriptive, eval only):
do the same hunters meet again often enough for choosing partners to matter?

Plays the section 2.2 evaluation (50 seeded episodes per checkpoint, the run's own config, actions sampled
as in evaluate.py) in a subclass of DeerStagHunt that only logs: every catch (physics step, deer class and
energy, participant ids, each participant's realized gain after the energy cap), each predator's first
physics step and its death step with cause. environment.py is not changed.

    python -m predpreygrass.non_evolutionary.continuous_space.deer_stag_hunt.launchers.partner_market \\
        touch_1 touch_2 touch_3 [--episodes 50] [--workers 16] [--out results/partner_market.json]
"""

import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from predpreygrass.non_evolutionary.continuous_space.deer_stag_hunt import evaluate
from predpreygrass.non_evolutionary.continuous_space.deer_stag_hunt.environment import DeerStagHunt

HERE = Path(__file__).resolve().parents[1]
_worker = {}


class LoggingDeerStagHunt(DeerStagHunt):
    def reset(self, *, seed=None, options=None):
        self.log = {"catches": [], "born": {}, "died": {}}
        self._in_reset = True
        out = super().reset(seed=seed, options=options)
        self._in_reset = False
        self.log["born"] = {p.id: 0 for p in self.predators}  # initial predators enter at step 0
        return out

    def _animal(self, species, number, position):
        a = super()._animal(species, number, position)
        if species == "predator" and not getattr(self, "_in_reset", True):
            self.log["born"][a.id] = self.time_step
        return a

    def _gain(self, animal, amount):
        before = animal.energy
        super()._gain(animal, amount)
        if self._gains is not None and animal.species == "predator":
            self._gains.append(animal.energy - before)

    _gains = None

    def _energy(self, catches, eaten, terminateds, truncateds, infos):
        # Predators gain energy only from catches, in super()'s catch loop: one _gain per living hunter,
        # catch by catch, in hunter order. Nothing dies inside that loop, so alive-ness is read now.
        records = [([p for p in hunters if p.alive], deer_energy, kind, len(hunters)) for hunters, deer_energy, kind in catches]
        self._gains = []
        try:
            super()._energy(catches, eaten, terminateds, truncateds, infos)
            gains = self._gains
        finally:
            self._gains = None
        if len(gains) != sum(len(r[0]) for r in records):
            raise RuntimeError("predator gains do not match catch participants")
        k = 0
        for alive, deer_energy, kind, n in records:
            self.log["catches"].append({
                "t": self.time_step, "kind": kind, "deer_energy": deer_energy, "n_hunters": n,
                "ids": [p.id for p in alive], "gains": gains[k:k + len(alive)],
            })
            k += len(alive)

    def _remove(self, animal, terminateds, truncateds, infos, reason):
        if animal.species == "predator":
            self.log["died"][animal.id] = (self.time_step, reason)
        super()._remove(animal, terminateds, truncateds, infos, reason)


def _init(checkpoint):
    import torch

    from predpreygrass.non_evolutionary.continuous_space.deer_stag_hunt.checkpoints import checkpoint_env_config, load_modules

    torch.set_num_threads(1)
    _worker["modules"] = load_modules(checkpoint)
    _worker["env"] = LoggingDeerStagHunt(checkpoint_env_config(checkpoint))


def _play(seed):
    env = _worker["env"]
    row = evaluate.play(env, _worker["modules"], seed)
    return {"seed": seed, "outcome": row["outcome"], "end": env.time_step, "log": env.log}


def km_median(durations, events):
    """Kaplan-Meier median (None if the survival curve never reaches 0.5)."""
    if not durations:
        return None
    order = np.argsort(durations, kind="stable")
    d = np.asarray(durations)[order]
    e = np.asarray(events)[order]
    at_risk, surv = len(d), 1.0
    i = 0
    while i < len(d):
        t = d[i]
        j = i
        deaths = 0
        while j < len(d) and d[j] == t:
            deaths += e[j]
            j += 1
        if deaths:
            surv *= 1 - deaths / at_risk
            if surv <= 0.5 + 1e-12:  # tolerance: products like (23/24)*...*(12/13) land just above 0.5
                return float(t)
        at_risk -= j - i
        i = j
    return None


def describe(episodes):
    joint = Counter()
    repeat = joint_total = 0
    pair_counts = Counter()
    intervals, events = [], []
    solo_energy = alive_steps = 0.0
    adult_gains = []
    for ep in episodes:
        log, end = ep["log"], ep["end"]
        seen_pairs = set()
        last_joint = {}
        for c in log["catches"]:
            ids = c["ids"]
            if c["n_hunters"] >= 2:
                joint[c["kind"]] += 1
                joint_total += 1
                pairs = {tuple(sorted(p)) for p in combinations(ids, 2)}
                if pairs & seen_pairs:
                    repeat += 1
                seen_pairs |= pairs
                for p in pairs:
                    pair_counts[(ep["seed"], p)] += 1
                for pid in ids:
                    if pid in last_joint:
                        intervals.append(c["t"] - last_joint[pid])
                        events.append(1)
                    last_joint[pid] = c["t"]
                if c["kind"] == "adult":
                    adult_gains.extend(c["gains"])
            else:
                solo_energy += sum(c["gains"])
        for pid, t0 in last_joint.items():  # censored: death or episode end before the next joint catch
            stop = log["died"].get(pid, (end, "end"))[0]
            intervals.append(stop - t0)
            events.append(0)
        for pid, born in log["born"].items():
            alive_steps += log["died"].get(pid, (end, "end"))[0] - born
    per_pair = list(pair_counts.values())
    return {
        "episodes": len(episodes),
        "joint_catches": dict(joint),
        "repeat_partner_rate": repeat / joint_total if joint_total else None,
        "pairs_that_co_catch": len(per_pair),
        "co_catches_per_pair_mean": float(np.mean(per_pair)) if per_pair else None,
        "share_pairs_co_catching_twice_or_more": float(np.mean([k >= 2 for k in per_pair])) if per_pair else None,
        "co_catches_per_pair_hist": dict(sorted(Counter(per_pair).items())),
        "co_catch_cadence_km_median": km_median(intervals, events),
        "co_catch_intervals": {"observed": int(sum(events)), "censored": int(len(events) - sum(events))},
        "solo_income_per_step": solo_energy / alive_steps if alive_steps else None,
        "joint_adult_gain_per_participant_mean": float(np.mean(adult_gains)) if adult_gains else None,
        "predator_alive_steps": alive_steps,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--out", default=str(HERE / "results" / "partner_market.json"))
    args = p.parse_args()
    out = {}
    for run in args.runs:
        ckpt = HERE / "runs" / run / "checkpoint"
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=_init, initargs=(str(ckpt),)) as pool:
            eps = sorted(pool.map(_play, range(args.episodes)), key=lambda r: r["seed"])
        out[run] = describe(eps)
        print(run, json.dumps(out[run], indent=1), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
