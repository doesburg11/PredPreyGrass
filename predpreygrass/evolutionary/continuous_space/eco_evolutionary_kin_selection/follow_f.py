"""Follow-up F (DESIGN.md, pre-registered 2026-12-04): why does helping
parents pay? A screen on Follow-up E's family arm, rerun with more logging.

TracingParentChildHelping is E's world plus a trace that draws no random
numbers, so each run reproduces E's family run (checked against E's rows).
For each catcher event with at least one family member alive it records:

- treated (help happened) or untreated (the draw against h said no); events
  where the draw said yes but no help happened (no recipient, or the catcher
  too poor) are left out;
- the catcher's h; the family pool and, among it, the "parent" line (the
  catcher's parent or a co-copy of it);
- births over the next W physics steps (or to the episode's end) by the
  catcher (B_catcher), by the pool (B_family) and by its parent line
  (B_siblings);
- for helps: r_h (z_c z_m + 1 / (n - 1) on h over the hunters alive) and
  r_neutral (E's r); whether the recipient was within k C below the birth
  threshold before the help (near), and whether the catcher, after its meal,
  ended below the threshold by less than C (blocked).

The criteria (episodes LATE, pooled over runs; bootstrap over run x episode
units, 2000 resamples, seed 0; h deciles fixed on all events):
- (1) accounts if the 95% lower bound of mean r_h >= 1 / K;
- (2)+(3) account if r_bar * D_family + D_catcher has a 95% interval above
  0 (r_bar: the helps' mean r_neutral; D: treated - untreated, within h
  deciles, weighted by the deciles' event counts);
- (3) is the main channel if r_bar * D_siblings > -D_catcher (points).

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_f OUT \\
        --checkpoints DIR [DIR ...] [--seeds 1 2 3 4] [--workers N] [--e-dir E_OUT]
    python -m ... follow_f OUT --report [--e-dir E_OUT]

writes OUT/family_<checkpoint>_s<seed>.json per run, then OUT/summary.json and
OUT/output.txt.
"""

import argparse
import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

for _variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_variable, "1")

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_b import C, EPISODES, LATE
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_d import FAMILY_D, K, run_name
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.follow_e import SEEDS, LoggingParentChildHelping

W = 1000  # physics steps
H_BINS = 10
RESAMPLES = 2000


class TracingParentChildHelping(LoggingParentChildHelping):
    def __init__(self, config=None, arm="family", help_seed=0):
        self._new_trace()
        super().__init__(config, arm=arm, help_seed=help_seed)

    def _new_trace(self):
        self.births_by = {}  # parent uid -> [physics steps of its births]
        self.events = []  # [step, catcher, treated, h, pool, parent line, help or None]
        self._step_events = []
        self._last_help = None

    def reset(self, *, seed=None, options=None):
        result = super().reset(seed=seed, options=options)
        self._new_trace()
        return result

    def _new_uid(self, predator, parent, births):
        uid = super()._new_uid(predator, parent, births)
        if births:
            self.births_by.setdefault(parent, []).append(self.time_step)
        return uid

    def _r(self, catcher, recipient, living):
        # Called by E's act once per help, with the recipient: the hook for r_h.
        r = super()._r(catcher, recipient, living)
        r_h = None
        if len(living) >= 2:
            h = np.array([self.h[self.uid[p.id]] for p in living], dtype=float)
            if h.var() > 1e-12:
                z = (h - h.mean()) / h.std()
                index = {id(p): i for i, p in enumerate(living)}
                r_h = float(z[index[id(catcher)]] * z[index[id(recipient)]]) + 1.0 / (len(living) - 1)
        self._last_help = {"recipient": recipient, "r_neutral": r, "r_h": r_h}
        return r

    def _help(self, catcher, living):
        me = self.uid[catcher.id]
        pool = [
            p for p in living if p is not catcher and (d := self.family_distance(me, self.uid[p.id])) is not None and d <= FAMILY_D
        ]
        before = dict(self.help_stats)
        energy = {id(p): float(p.energy) for p in living}
        h = self.h[me]
        self._last_help = None
        super()._help(catcher, living)
        if not pool:
            return
        helped = self.help_stats["helped"] > before["helped"]
        refused = self.help_stats["intended"] == before["intended"]
        if not helped and not refused:
            return  # the draw said yes but no help happened
        pool_uids = [self.uid[p.id] for p in pool]
        line = [u for u in pool_uids if self.relation(me, u) == "parent"]
        help_info = None
        if helped:
            last = self._last_help
            threshold = float(self.threshold["predator"])
            e_rec = energy[id(last["recipient"])]
            help_info = {
                "r_h": last["r_h"],
                "r_neutral": last["r_neutral"],
                "near": threshold - K * C <= e_rec < threshold,
                "recipient_energy": e_rec,
                "catcher_energy": energy[id(catcher)],
            }
        event = [self.time_step, me, helped, h, pool_uids, line, help_info]
        self.events.append(event)
        if helped:
            self._step_events.append((catcher, event))

    def _energy(self, catches, eaten, terminateds, truncateds, infos):
        self._step_events = []
        super()._energy(catches, eaten, terminateds, truncateds, infos)
        threshold = float(self.threshold["predator"])
        for catcher, event in self._step_events:
            e = float(catcher.energy)
            event[6]["blocked"] = bool(e < threshold <= e + C)

    def births_between(self, uid, start, end):
        return sum(1 for s in self.births_by.get(uid, ()) if start < s <= end)

    def trace(self):
        """Compact per-event rows: [treated, h, B_catcher, B_family, B_siblings,
        r_h, r_neutral, near, blocked, steps observed]."""
        end_step = self.time_step
        rows = []
        for step, me, treated, h, pool, line, info in self.events:
            end = min(step + W, end_step)
            bc = self.births_between(me, step, end)
            bf = sum(self.births_between(u, step, end) for u in pool)
            bs = sum(self.births_between(u, step, end) for u in line)
            if info is None:
                rows.append([int(treated), round(h, 6), bc, bf, bs, None, None, None, None, end - step])
            else:
                rows.append(
                    [
                        int(treated),
                        round(h, 6),
                        bc,
                        bf,
                        bs,
                        None if info["r_h"] is None else round(info["r_h"], 6),
                        None if info["r_neutral"] is None else round(info["r_neutral"], 6),
                        int(info["near"]),
                        int(info.get("blocked", False)),
                        end - step,
                    ]
                )
        return rows


# --- Runs ------------------------------------------------------------------


def run(checkpoint, seed, episodes=EPISODES, overrides=None):
    import torch

    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.checkpoints import (
        evaluation_env_config,
        load_actors,
    )
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.environment import pooled_gene_pool
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_deer_stag_hunt.evaluate import play

    torch.set_num_threads(1)
    config = evaluation_env_config(checkpoint, overrides)
    env = TracingParentChildHelping(config, arm="family", help_seed=seed)
    actors = load_actors(checkpoint, env)
    pool = pooled_gene_pool(config["gene_initial_pool"])
    rows, traces = [], {}
    for k in range(episodes):
        row = play(env, actors, k, pool if k == 0 else None)
        rows.append({"episode": k + 1, "outcome": row["outcome"], **env.episode_row()})
        if LATE[0] <= k + 1 <= LATE[1]:
            traces[k + 1] = env.trace()
    return rows, traces


def _job(args):
    checkpoint, seed, episodes, out = args
    rows, traces = run(checkpoint, seed, episodes)
    path = Path(out) / f"family_{run_name(checkpoint)}_s{seed}.json"
    path.write_text(
        json.dumps({"checkpoint": str(checkpoint), "arm": "family", "seed": seed, "rows": rows, "traces": traces}) + "\n"
    )
    return str(path)


# --- The screen --------------------------------------------------------------


def unit_tables(units, edges):
    """units: list of event-row lists (one per run x episode). Returns arrays:
    S[u, bin, treated, (n, Bc, Bf, Bs)], R[u, (r_h sum, r_h n, r_n sum, r_n n,
    helps, near, blocked)]."""
    S = np.zeros((len(units), H_BINS, 2, 4))
    R = np.zeros((len(units), 7))
    for i, events in enumerate(units):
        for treated, h, bc, bf, bs, r_h, r_n, near, blocked, _ in events:
            b = min(int(np.searchsorted(edges, h, side="right")), H_BINS - 1)
            S[i, b, treated] += (1, bc, bf, bs)
            if treated:
                R[i, 4] += 1
                R[i, 5] += near
                R[i, 6] += blocked
                if r_h is not None:
                    R[i, 0] += r_h
                    R[i, 1] += 1
                if r_n is not None:
                    R[i, 2] += r_n
                    R[i, 3] += 1
    return S, R


def effects(S, R):
    """From summed tables: D_catcher, D_family, D_siblings (within-bin
    treated - untreated means, weighted by the bins' event counts, bins with
    both groups only), mean r_h, mean r_neutral, balance."""
    n = S[:, :, 0]
    usable = (S[:, 0, 0] > 0) & (S[:, 1, 0] > 0)
    w = n.sum(axis=1) * usable
    out = {}
    for j, name in ((1, "D_catcher"), (2, "D_family"), (3, "D_siblings")):
        with np.errstate(invalid="ignore", divide="ignore"):
            diff = S[:, 1, j] / S[:, 1, 0] - S[:, 0, j] / S[:, 0, 0]
        out[name] = float(np.sum(np.where(usable, diff, 0.0) * w) / w.sum()) if w.sum() else math.nan
    out["r_h"] = R[0] / R[1] if R[1] else math.nan
    out["r_neutral"] = R[2] / R[3] if R[3] else math.nan
    out["balance"] = out["r_neutral"] * out["D_family"] + out["D_catcher"]
    out["sibling_balance"] = out["r_neutral"] * out["D_siblings"] + out["D_catcher"]
    return out


def screen(units, resamples=RESAMPLES, seed=0):
    hs = np.array([e[1] for events in units for e in events], dtype=float)
    edges = np.quantile(hs, np.linspace(0, 1, H_BINS + 1)[1:-1]) if len(hs) else np.zeros(H_BINS - 1)
    S, R = unit_tables(units, edges)
    point = effects(S.sum(axis=0), R.sum(axis=0))
    rng = np.random.default_rng(seed)
    draws = {k: [] for k in point}
    for _ in range(resamples):
        weights = np.bincount(rng.integers(0, len(units), len(units)), minlength=len(units)).astype(float)
        e = effects(np.tensordot(weights, S, axes=1), weights @ R)
        for k, v in e.items():
            draws[k].append(v)
    ci = {}
    for k, v in draws.items():
        v = np.array(v)
        v = v[np.isfinite(v)]
        ci[k] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else None
    totals = R.sum(axis=0)
    checks = {
        "1_gene_level_r": ci["r_h"] is not None and ci["r_h"][0] >= 1.0 / K,
        "2_3_birth_balance": ci["balance"] is not None and ci["balance"][0] > 0,
        "3_siblings_main_channel": bool(point["r_neutral"] * point["D_siblings"] > -point["D_catcher"]),
    }
    return {
        "point": point,
        "ci": ci,
        "checks": checks,
        "events": int(S[:, :, :, 0].sum()),
        "treated": int(S[:, :, 1, 0].sum()),
        "untreated": int(S[:, :, 0, 0].sum()),
        "helps_near_threshold": float(totals[5] / totals[4]) if totals[4] else None,
        "helps_blocking_catcher": float(totals[6] / totals[4]) if totals[4] else None,
        "h_decile_edges": [float(x) for x in edges],
        "units": len(units),
    }


_NAME = re.compile(r"^family_(.+)_s(\d+)$")


def e_match(out, e_dir):
    """{run: True if F's rows (without its trace) equal E's family rows}."""
    result = {}
    for p in sorted(Path(out).glob("family_*_s*.json")):
        e_path = Path(e_dir) / p.name
        if not e_path.exists():
            result[p.stem] = None
            continue
        result[p.stem] = json.loads(p.read_text())["rows"] == json.loads(e_path.read_text())["rows"]
    return result


def report(out, e_dir=None, resamples=RESAMPLES):
    out = Path(out)
    match = e_match(out, e_dir) if e_dir else {}
    units, used = [], []
    for p in sorted(out.glob("family_*_s*.json")):
        if not _NAME.match(p.stem) or match.get(p.stem) is False:
            continue  # a run that does not reproduce E is void
        used.append(p.stem)
        traces = json.loads(p.read_text())["traces"]
        units += [traces[k] for k in sorted(traces, key=int)]
    result = screen(units, resamples)
    pt, ci = result["point"], result["ci"]

    def f(k):
        c = ci[k]
        return f"{pt[k]:.4f}" + ("" if c is None else f" ({c[0]:.4f} to {c[1]:.4f})")

    lines = [
        f"runs used: {len(used)}; void (do not reproduce E): {[k for k, v in match.items() if v is False]}; "
        f"not compared: {[k for k, v in match.items() if v is None] if e_dir else 'no --e-dir'}",
        f"catcher events with family (episodes {LATE[0]}-{LATE[1]}): {result['events']} "
        f"(treated {result['treated']}, untreated {result['untreated']})",
        "",
        f"(1) r_h on h: {f('r_h')}; needed lower bound >= {1 / K:.3f}",
        f"    r_neutral: {f('r_neutral')}",
        f"(2)+(3) births within {W} steps, treated - untreated within h deciles:",
        f"    D_catcher {f('D_catcher')}; D_family {f('D_family')}; D_siblings {f('D_siblings')}",
        f"    balance r_neutral * D_family + D_catcher: {f('balance')}",
        f"    sibling balance r_neutral * D_siblings + D_catcher: {f('sibling_balance')}",
        f"helps with the recipient near the threshold: {result['helps_near_threshold']:.3f}; "
        f"helps whose cost left the catcher just below it: {result['helps_blocking_catcher']:.3f}",
        "",
        json.dumps(result["checks"], indent=1),
    ]
    summary = {"result": result, "e_match": match, "runs_used": used, "W": W, "window": list(LATE)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=lambda x: None) + "\n")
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
    parser.add_argument("--e-dir", default=None, help="Follow-up E's output directory, for the reproduction check")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if not args.report:
        jobs = [(c, s, args.episodes, args.out) for c in args.checkpoints for s in args.seeds]
        with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn")) as pool:
            for path in pool.map(_job, jobs):
                print("done", path, flush=True)
    report(args.out, args.e_dir)


if __name__ == "__main__":
    main()
