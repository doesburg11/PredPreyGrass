"""Follow-up G (DESIGN.md, pre-registered 2026-12-04): does helping parents
and children survive a cost paid in births?

DebtHelping is Follow-up E's world with the help's cost turned into a birth
debt, in both helping arms:

- at a help the catcher's energy is not reduced (E's act takes c, and this
  class gives it straight back) and its debt grows by c; the recipient still
  gains k c, and a catcher still needs at least c energy to help, as in E;
- just before each birth check, a hunter with debt whose energy has reached
  the birth threshold pays all its debt from its energy, then gives birth
  only if it is still at or above the threshold;
- debt is personal: not inherited (founder copies start without debt) and
  lost at death.

Runs: arms family and global, the six checkpoints, help seeds 1-4. E's
family, global and neutral runs are the references (--e-dir).

Gate A (does moving the cost into births lower helping?), on replicate
means H: yes if H family (debt) < H family (E) in >= 5 of 6 and the mean of
H family (E) - H family (debt) >= 0.1; no if H family (debt) >= H family (E)
in >= 3 of 6; else inconclusive. Gate B: E's gate with the debt arms
against E's neutral arm.

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_g OUT \\
        --checkpoints DIR [DIR ...] --e-dir E_OUT [--seeds 1 2 3 4] [--workers N]
    python -m ... follow_g OUT --report --e-dir E_OUT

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

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection import follow_e
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_b import C, EPISODES, h_late
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_d import run_name
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_e import SEEDS, LoggingParentChildHelping

ARMS = ("family", "global")  # the debt arms; neutral comes from E


class DebtHelping(LoggingParentChildHelping):
    def __init__(self, config=None, arm="family", help_seed=0):
        if arm not in ARMS:
            raise ValueError(f"arm must be one of {ARMS}")
        self.debt = {}  # uid -> energy owed
        self.debt_stats = self._new_debt_stats()
        super().__init__(config, arm=arm, help_seed=help_seed)

    @staticmethod
    def _new_debt_stats():
        return {"debt_incurred": 0.0, "debt_paid": 0.0, "payments": 0, "births": 0}

    def reset(self, *, seed=None, options=None):
        result = super().reset(seed=seed, options=options)
        self.debt = {}  # survivors' debt is not passed to their founder copies
        self.debt_stats = self._new_debt_stats()
        return result

    def _help(self, catcher, living):
        helped_before = self.help_stats["helped"]
        super()._help(catcher, living)
        if self.help_stats["helped"] > helped_before:
            catcher.energy += C  # E's act took c from the catcher: owe it instead
            uid = self.uid[catcher.id]
            self.debt[uid] = self.debt.get(uid, 0.0) + C
            self.debt_stats["debt_incurred"] += C

    def _reproduce(self, rewards, infos):
        threshold = self.threshold["predator"]
        for p in self.predators:
            if not p.alive:
                continue
            uid = self.uid[p.id]
            owed = self.debt.get(uid, 0.0)
            if owed > 0.0 and p.energy >= threshold:
                p.energy -= owed
                self.debt[uid] = 0.0
                self.debt_stats["debt_paid"] += owed
                self.debt_stats["payments"] += 1
        born = super()._reproduce(rewards, infos)
        self.debt_stats["births"] += sum(1 for child, _ in born if child.startswith("predator"))
        return born

    def episode_row(self):
        row = super().episode_row()
        s = dict(self.debt_stats)
        living = {self.uid[p.id] for p in self.predators if p.alive}
        s["debt_outstanding_living"] = float(sum(v for u, v in self.debt.items() if u in living))
        s["debt_lost_dead"] = float(s["debt_incurred"] - s["debt_paid"] - s["debt_outstanding_living"])
        row["debt"] = s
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
    env = DebtHelping(config, arm=arm, help_seed=seed)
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


# --- The gates ---------------------------------------------------------------

_NAME = re.compile(r"^(family|global|neutral)_(.+)_s(\d+)$")


def load_late(directory, arms):
    """{checkpoint: {arm: [h_late per replicate, by seed]}} for the given arms."""
    late = {}
    for p in sorted(Path(directory).glob("*_s*.json")):
        m = _NAME.match(p.stem)
        if not m or m.group(1) not in arms:
            continue
        rows = json.loads(p.read_text())["rows"]
        late.setdefault(m.group(2), {}).setdefault(m.group(1), []).append((int(m.group(3)), h_late(rows)))
    return {c: {a: [v for _, v in sorted(vals)] for a, vals in arms_.items()} for c, arms_ in late.items()}


def gate_a(debt, e):
    """debt, e: {checkpoint: H family or None}."""
    cs = sorted(set(debt) | set(e))
    both = [c for c in cs if debt.get(c) is not None and e.get(c) is not None]
    lower = sum(1 for c in both if debt[c] < e[c])
    not_lower = sum(1 for c in both if debt[c] >= e[c])
    complete = len(cs) == 6 and len(both) == 6
    mean_drop = float(np.mean([e[c] - debt[c] for c in both])) if both else None
    if lower >= 5 and complete and mean_drop >= 0.1:
        verdict = "yes: moving the cost into births lowers helping"
    elif not_lower >= 3:
        verdict = "no: moving the cost into births does not lower helping"
    else:
        verdict = "inconclusive"
    return {
        "debt_below_e": lower,
        "debt_not_below_e": not_lower,
        "mean_e_minus_debt": mean_drop,
        "all_six_complete": complete,
        "verdict": verdict,
    }


def report(out, e_dir):
    out = Path(out)
    g_late = load_late(out, ARMS)
    e_late = load_late(e_dir, ("family", "global", "neutral"))
    g_means = follow_e.replicate_means(g_late)
    e_means = follow_e.replicate_means(e_late)
    cs = sorted(set(g_means) | set(e_means))
    fam_debt = {c: g_means.get(c, {}).get("family") for c in cs}
    fam_e = {c: e_means.get(c, {}).get("family") for c in cs}
    a = gate_a(fam_debt, fam_e)
    b_means = {
        c: {"family": fam_debt[c], "global": g_means.get(c, {}).get("global"), "neutral": e_means.get(c, {}).get("neutral")}
        for c in cs
    }
    b = follow_e.gate(b_means)

    def fmt(v):
        return "n/a" if v is None else f"{v:.3f}"

    lines = ["checkpoint | H family debt | H family E | H global debt | H global E | H neutral E | family debt replicates"]
    for c in cs:
        lines.append(
            f"{c} | {fmt(fam_debt[c])} | {fmt(fam_e[c])} | {fmt(b_means[c]['global'])} | "
            f"{fmt(e_means.get(c, {}).get('global'))} | {fmt(b_means[c]['neutral'])} | "
            + ", ".join(fmt(v) for v in g_late.get(c, {}).get("family", []))
        )
    debt = {}
    for arm in ARMS:
        rows = [r for p in sorted(out.glob(f"{arm}_*_s*.json")) for r in json.loads(p.read_text())["rows"]]
        if not rows:
            continue
        tot = {
            k: sum(r["debt"][k] for r in rows)
            for k in ("debt_incurred", "debt_paid", "payments", "births", "debt_lost_dead", "debt_outstanding_living")
        }
        debt[arm] = {
            **tot,
            "debt_paid_per_birth": tot["debt_paid"] / tot["births"] if tot["births"] else None,
            "share_unpaid": 1 - tot["debt_paid"] / tot["debt_incurred"] if tot["debt_incurred"] else None,
            "helps_per_catcher_event": sum(r["helped"] for r in rows) / max(1, sum(r["catcher_events"] for r in rows)),
        }
    lines += ["", "debt (all episodes, pooled):"]
    for arm, d in debt.items():
        lines.append(
            f"{arm}: helps/event {d['helps_per_catcher_event']:.3f}; births {d['births']}; debt paid per birth "
            f"{fmt(d['debt_paid_per_birth'])}; share of debt never paid {fmt(d['share_unpaid'])}"
        )
    lines += ["", "gate A " + json.dumps(a, indent=1), "gate B " + json.dumps(b, indent=1)]
    summary = {"h_late_debt": g_late, "H_debt": g_means, "H_e": e_means, "gate_a": a, "gate_b": b, "debt": debt}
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
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--e-dir", required=True, help="Follow-up E's output directory (the references)")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if not args.report:
        jobs = [(c, arm, s, args.episodes, args.out) for c in args.checkpoints for s in args.seeds for arm in ARMS]
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            for path in pool.map(_job, jobs):
                print("done", path, flush=True)
    report(args.out, args.e_dir)


if __name__ == "__main__":
    main()
