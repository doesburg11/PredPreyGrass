"""Follow-up C (DESIGN.md, pre-registered 2026-12-03): which family label, if
any, keeps a recipient related enough across consecutive episodes for helping
to pay? A screen on Follow-up B's neutral world; nothing acts.

ScreeningDeerStagHunt is HelpingDeerStagHunt in the neutral arm (h never acts,
so the episodes are the rung 0 world's). At each catch, for each catcher still
alive and each label, it finds the living hunters the label counts as family
and records the mean over them of z_c z_m + 1 / (n - 1), z the neutral gene
standardised over the hunters alive (n, catcher included), as B logged its
recipients' r. Labels:

- d_le_1 .. d_le_4: pedigree distance <= D over the environment's lifetime
  (founder links count 0 births), as B;
- episode_d_le_4: distance <= 4 counting birth links only, so families
  restart each episode, as Follow-up A.

Per label, on episodes LATE (151-200) pooled over the checkpoints, with
episode x checkpoint as the bootstrap unit (2000 resamples, seed 0):
F0 share of catcher events with a family member >= MIN_FAMILY_SHARE;
F1 k_run = MARGIN / r_low <= K_MAX; F2 (k_run - 1) C <= the median catcher
gain over all catch events in the window. Go to follow-up D if any label
passes all three; D uses the passing label with the smallest k_run (ties: the
broader label). Otherwise stop.

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_c OUT \\
        --checkpoints DIR [DIR ...] [--episodes 200] [--workers N]
    python -m ... follow_c OUT --report

writes OUT/<run>.json per checkpoint, then OUT/summary.json and OUT/output.txt.
"""

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_a import MIN_FAMILY_SHARE, bootstrap
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_b import (
    EPISODES,
    FAMILY_D,
    LATE,
    MAX_LINKS,
    HelpingDeerStagHunt,
)
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.relatedness import NEUTRAL
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.rung1 import C, K_MAX, MARGIN

LABELS = ("d_le_1", "d_le_2", "d_le_3", "d_le_4", "episode_d_le_4")  # narrow to broad; the episode label last
LIFETIME_D = {"d_le_1": 1, "d_le_2": 2, "d_le_3": 3, "d_le_4": 4}
REPORT_WINDOWS = {"1-10": (1, 10), "11-50": (11, 50), "51-150": (51, 150), "151-200": LATE}


class ScreeningDeerStagHunt(HelpingDeerStagHunt):
    def __init__(self, config=None, help_seed=0):
        self._episode_ancestry = {}
        self.screen_stats = self._new_screen_stats()
        super().__init__(config, arm="neutral", help_seed=help_seed)

    @staticmethod
    def _new_screen_stats():
        return {label: {"events_with": 0, "r_sum": 0.0, "r_count": 0, "members": 0, "member_share_sum": 0.0} for label in LABELS}

    def episode_ancestry(self, uid):
        """{ancestor uid: births from uid} along birth links only, up to FAMILY_D
        births: a founder link (0 births) ends the line."""
        if uid not in self._episode_ancestry:
            found, current, births = {uid: 0}, uid, 0
            for _ in range(MAX_LINKS):
                link = self.life_parent.get(current)
                if link is None or link[0] is None or link[1] == 0:
                    break
                births += link[1]
                if births > FAMILY_D:
                    break
                current = link[0]
                found.setdefault(current, births)
            self._episode_ancestry[uid] = found
        return self._episode_ancestry[uid]

    def episode_distance(self, a, b):
        up_a, up_b = self.episode_ancestry(a), self.episode_ancestry(b)
        shared = up_a.keys() & up_b.keys()
        return min(up_a[c] + up_b[c] for c in shared) if shared else None

    def reset(self, *, seed=None, options=None):
        result = super().reset(seed=seed, options=options)
        self.screen_stats = self._new_screen_stats()
        return result

    def members(self, catcher, living):
        """{label: [hunters the label counts as family]}."""
        me = self.uid[catcher.id]
        out = {label: [] for label in LABELS}
        for p in living:
            if p is catcher:
                continue
            other = self.uid[p.id]
            d = self.family_distance(me, other)
            if d is not None:
                for label, limit in LIFETIME_D.items():
                    if d <= limit:
                        out[label].append(p)
            e = self.episode_distance(me, other)
            if e is not None and e <= FAMILY_D:
                out["episode_d_le_4"].append(p)
        return out

    def _help(self, catcher, living):
        super()._help(catcher, living)  # neutral: counts the catcher event only
        family = self.members(catcher, living)
        z = None
        if len(living) >= 2:
            g = np.array([p.genome[NEUTRAL] for p in living], dtype=float)
            if g.var() > 1e-12:
                z = dict(zip((id(p) for p in living), (g - g.mean()) / g.std()))
        for label, group in family.items():
            if not group:
                continue
            s = self.screen_stats[label]
            s["events_with"] += 1
            s["members"] += len(group)
            s["member_share_sum"] += len(group) / (len(living) - 1)
            if z is not None:
                r = float(np.mean([z[id(catcher)] * z[id(p)] for p in group])) + 1.0 / (len(living) - 1)
                if math.isfinite(r):
                    s["r_sum"] += r
                    s["r_count"] += 1

    def episode_row(self):
        row = super().episode_row()
        row["labels"] = {label: dict(v) for label, v in self.screen_stats.items()}
        return row


# --- Runs ------------------------------------------------------------------


def run(checkpoint, episodes=EPISODES, overrides=None):
    import torch

    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.checkpoints import (
        evaluation_env_config,
        load_actors,
    )
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.environment import pooled_gene_pool
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.evaluate import play

    torch.set_num_threads(1)
    config = evaluation_env_config(checkpoint, overrides)
    env = ScreeningDeerStagHunt(config, help_seed=0)
    actors = load_actors(checkpoint, env)
    pool = pooled_gene_pool(config["gene_initial_pool"])
    rows = []
    for k in range(episodes):
        row = play(env, actors, k, pool if k == 0 else None)
        rows.append(_row(env, k + 1, row["outcome"]))
    return rows


def _row(env, episode, outcome):
    row = {"episode": episode, "outcome": outcome, **env.episode_row()}
    if LATE[0] <= episode <= LATE[1]:
        row["gains"] = [round(float(e[8]), 6) for e in env.kin_record()["catches"]]
    return row


def run_name(checkpoint):
    p = Path(checkpoint)
    return p.resolve().parent.name if p.name.startswith("checkpoint") else p.name


def _job(args):
    checkpoint, episodes, out = args
    rows = run(checkpoint, episodes)
    path = Path(out) / f"{run_name(checkpoint)}.json"
    path.write_text(json.dumps({"checkpoint": str(checkpoint), "rows": rows}) + "\n")
    return str(path)


# --- The screen --------------------------------------------------------------


def _window(rows, window):
    return [r for r in rows if window[0] <= r["episode"] <= window[1]]


def label_result(runs, label, window=LATE, resamples=2000, seed=0):
    """runs: {name: rows}. Pooled r, its interval and the three checks for one label."""
    rows = [r for name in sorted(runs) for r in _window(runs[name], window)]
    per = [(r["labels"][label]["r_sum"], r["labels"][label]["r_count"]) for r in rows]
    point, ci, count = bootstrap(per, resamples, seed)
    events = sum(r["catcher_events"] for r in rows)
    with_family = sum(r["labels"][label]["events_with"] for r in rows)
    share = with_family / events if events else 0.0
    r_low = ci[0] if ci else None
    k_star = 1.0 / r_low if r_low is not None and r_low > 0 else math.inf
    k_run = MARGIN * k_star
    gains = [g for r in rows for g in r.get("gains", [])]
    median_gain = float(np.median(gains)) if gains else None
    created = (k_run - 1.0) * C
    checks = {
        "F0_act_happens": share >= MIN_FAMILY_SHARE,
        "F1_transfer_not_food": k_run <= K_MAX,
        "F2_ecology_kept": median_gain is not None and created <= median_gain,
    }
    members = sum(r["labels"][label]["members"] for r in rows)
    member_share = sum(r["labels"][label]["member_share_sum"] for r in rows)
    return {
        "r": point,
        "r_ci": ci,
        "r_events": count,
        "r_low": r_low,
        "k_star": k_star,
        "k_run": k_run,
        "catcher_events": events,
        "events_with_family": with_family,
        "family_share": share,
        "mean_family_members": members / with_family if with_family else None,
        "mean_share_of_others_in_family": member_share / with_family if with_family else None,
        "median_catcher_gain": median_gain,
        "energy_created_per_act": created,
        "checks": checks,
        "pass": all(checks.values()),
    }


def choose(results):
    """The passing label with the smallest k_run; ties go to the broader label
    (later in LABELS). None if no label passes."""
    passing = [(results[label]["k_run"], -LABELS.index(label), label) for label in LABELS if results[label]["pass"]]
    return min(passing)[2] if passing else None


def r_by_window(rows, label):
    out = {}
    for name, window in REPORT_WINDOWS.items():
        w = _window(rows, window)
        rc = sum(r["labels"][label]["r_count"] for r in w)
        out[name] = sum(r["labels"][label]["r_sum"] for r in w) / rc if rc else None
    return out


def _json(x):
    if isinstance(x, float) and math.isinf(x):
        return None
    if isinstance(x, dict):
        return {k: _json(v) for k, v in x.items()}
    return x


def report(out, resamples=2000, seed=0):
    out = Path(out)
    runs = {p.stem: json.loads(p.read_text())["rows"] for p in sorted(out.glob("*.json")) if p.name != "summary.json"}
    results = {label: label_result(runs, label, LATE, resamples, seed) for label in LABELS}
    chosen = choose(results)
    verdict = f"go to follow-up D with {chosen} (k = {results[chosen]['k_run']:.2f})" if chosen else "stop"
    by_run = {
        name: {
            label: {
                "r_by_window": r_by_window(rows, label),
                "late_family_share": (
                    sum(r["labels"][label]["events_with"] for r in _window(rows, LATE))
                    / max(1, sum(r["catcher_events"] for r in _window(rows, LATE)))
                ),
            }
            for label in LABELS
        }
        for name, rows in runs.items()
    }
    lines = [f"runs: {', '.join(sorted(runs))}; window episodes {LATE[0]}-{LATE[1]}", ""]
    lines.append("label | r (95% CI) | k_run | family share | members | median gain | created | F0 F1 F2")
    for label in LABELS:
        x = results[label]
        ci = "n/a" if not x["r_ci"] else f"{x['r_ci'][0]:.3f} to {x['r_ci'][1]:.3f}"
        r = "n/a" if x["r"] is None else f"{x['r']:.3f}"
        k = "inf" if math.isinf(x["k_run"]) else f"{x['k_run']:.2f}"
        created = "inf" if math.isinf(x["energy_created_per_act"]) else f"{x['energy_created_per_act']:.2f}"
        members = "n/a" if x["mean_family_members"] is None else f"{x['mean_family_members']:.1f}"
        gain = "n/a" if x["median_catcher_gain"] is None else f"{x['median_catcher_gain']:.2f}"
        flags = " ".join("pass" if v else "fail" for v in x["checks"].values())
        lines.append(f"{label:<15} | {r} ({ci}) | {k} | {x['family_share']:.2f} | {members} | {gain} | {created} | {flags}")
    lines += ["", "r by window (episodes), per run:"]
    for name in sorted(by_run):
        for label in LABELS:
            w = by_run[name][label]["r_by_window"]
            lines.append(f"{name} {label:<15} " + " ".join(f"{k}: {'n/a' if v is None else f'{v:.3f}'}" for k, v in w.items()))
    lines += ["", f"verdict: {verdict}"]
    summary = {"labels": _json(results), "chosen": chosen, "verdict": verdict, "by_run": by_run, "window": list(LATE)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "output.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out")
    parser.add_argument("--checkpoints", nargs="*", default=[])
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if not args.report:
        jobs = [(c, args.episodes, args.out) for c in args.checkpoints]
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            for path in pool.map(_job, jobs):
                print("done", path, flush=True)
    report(args.out)


if __name__ == "__main__":
    main()
