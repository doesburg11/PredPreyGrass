"""How related are a predator's neighbours in the discrete base world? Read-only replay of trained checkpoints.

Asked for by the user on 2026-12-27, after PredPreyGrass research_notes/like_with_like_in_ppg (entry check 11: like
sits next to like while helping is rare, relatedness of neighbours about 0.3 or more in the IR grid). The continuous
base world measured 0.03-0.04 within 200 (predpreygrass/non_evolutionary/continuous_space/base_environment_continuous,
RESULTS.md section 6); this measures the same quantity, with the same identity measure and control, in the discrete
world: a bounded 25 x 25 grid, predators move at most one cell per step (Moore moves), a newborn goes to the first
free cell of up, down, left, right of its parent (else a random free cell), episodes of 1,000 steps.

Usage (from the repository root):
    python -m predpreygrass.non_evolutionary.discrete_space.base_environment_discrete.analysis.neighbour_relatedness \
        --episodes 20 --out <json> <checkpoint_dir> [<checkpoint_dir> ...]
A checkpoint_dir is a checkpoint_XXXXXX folder; the environment settings are read from the run_config.json two levels
up (the run's own settings).

Lineage tags: at steps 0, W, 2W, ... (W = --window, default 250) every living predator becomes the founder of its own
lineage; each newborn takes its parent's tag. The parent of a newborn is found by recording each call of the
environment's spawn-position function (parent cell, returned cell) and matching the newborn's cell; the parent is the
predator on the recorded parent cell after the step (nothing moves between spawning and the end of the step).
Measured after every step, for predators only, at Chebyshev radii R = 1 (the 8 Moore neighbours, as in the IR grid),
2 and 4 cells (no wrap-around: the grid is bounded):
  - relatedness r_R relative to the population, pooled over steps: for each predator i with at least one neighbour,
    x_i = share of its neighbours with its tag, p_i = share of the other living predators with its tag;
    r = sum(x_i - p_i) / sum(1 - p_i) over all (i, step) with 2 or more lineages alive (as in the continuous script);
  - control from the same steps: tags shuffled among the living predators (expected 0);
  - by time since the tag (bins of W / 4); mean neighbours of a predator that has any; mean living predators;
  - births per predator-step; lineages left at the end of full windows and the most fertile lineage's share of births;
  - SE of the pooled r: bootstrap over episodes.
Policies act as in training (actions sampled from the policy). Nothing is written to the run directories.
Changed after the Codex review (2026-12-27): at the time limit the environment returns truncation without advancing;
the first version measured that duplicate frame (and with W = 250 started a new window on it), which pulled r slightly
toward 0. The loop now stops before that call. Rerun with the fix; the first outputs were replaced.

Predictions (2026-12-27, written before running): r at R = 1 at least 0.2 in every run ~55% (newborns start next to
the parent and predators move at most one cell per step on a small grid, more viscous than the continuous world);
r at R = 1 higher than at R = 4 in every run ~85%; r at R = 1 at least 0.3, entry check 11's bar, in every run ~30%.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from ray.rllib.core.rl_module.rl_module import RLModule

from predpreygrass.non_evolutionary.discrete_space.base_environment_discrete.predpreygrass_rllib_env import PredPreyGrass

RADII = (1, 2, 4)


def cheb_dist(xy):
    """Pairwise Chebyshev distances of cells xy (n x 2) on a bounded grid."""
    d = np.abs(xy[:, None, :] - xy[None, :, :])
    return d.max(-1)


def step_stats(tags, dist, radius):
    """Identity terms for one step: (sum x - p, sum 1 - p, focal count, neighbour count)."""
    n = len(tags)
    same = tags[:, None] == tags[None, :]
    np.fill_diagonal(same, False)
    nb = dist <= radius
    np.fill_diagonal(nb, False)
    cnt = nb.sum(1)
    num = den = 0.0
    nf = 0
    for i in range(n):
        if cnt[i] == 0:
            continue
        x = same[i][nb[i]].mean()
        p = same[i].sum() / (n - 1)
        num += x - p
        den += 1 - p
        nf += 1
    return num, den, nf, int(cnt.sum())


def load_modules(ck):
    root = Path(ck).resolve() / "learner_group" / "learner" / "rl_module"
    return {pid: RLModule.from_checkpoint(os.fspath(root / pid)) for pid in ("predator_policy", "prey_policy")}


def run_config(ck):
    return json.loads((Path(ck).resolve().parents[1] / "run_config.json").read_text())["config_env"]


def select_actions(modules, obs, generator):
    acts = {}
    for pid, prefix in (("predator_policy", "predator"), ("prey_policy", "prey")):
        ids = [a for a in obs if a.startswith(prefix)]
        if not ids:
            continue
        x = torch.as_tensor(np.stack([obs[a] for a in ids]), dtype=torch.float32)
        with torch.no_grad():
            logits = modules[pid]._forward_inference({"obs": x})["action_dist_inputs"]
        a = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)[:, 0]     # sampled, seeded
        acts.update({i: int(v) for i, v in zip(ids, a.tolist())})
    return acts


def episode(env, modules, seed, window):
    calls = []                                       # (parent cell, returned cell) of each spawn-position call
    original = env._find_available_spawn_position

    def wrapped(reference_position, occupied_positions):
        pos = original(reference_position, occupied_positions)
        calls.append((tuple(reference_position), None if pos is None else tuple(pos)))
        return pos

    env._find_available_spawn_position = wrapped
    generator = torch.Generator().manual_seed(seed)
    srng = np.random.default_rng((seed, 99))
    obs, _ = env.reset(seed=seed)
    tag = {}
    nbins = 4
    acc = {R: dict(num=0.0, den=0.0, focal=0, nb=0, steps=0, bins_num=[0.0] * nbins, bins_den=[0.0] * nbins,
                   null_num=0.0, null_den=0.0) for R in RADII}
    windows = []
    seen = set()
    n_sum = 0
    n_steps = 0
    births = 0
    unmatched = 0
    t = 0
    win_start = None

    def preds():
        return [a for a in env.agent_positions if a.startswith("predator")]

    def start_window(t):
        live = preds()
        for a in live:
            tag[a] = a
        windows.append(dict(start=t, founders=len(live), births_by_lineage={}, lineages_end=None, length=None))

    def end_window(t):
        if windows:
            windows[-1]["lineages_end"] = len({tag[a] for a in preds()})
            windows[-1]["length"] = t - windows[-1]["start"]

    seen.update(preds())
    while True:
        if env.current_step >= env.max_steps:        # the next call would only return truncation, without a step
            end_window(t)
            break
        if win_start is None or t - win_start >= window:
            end_window(t)
            win_start = t
            start_window(t)
        calls.clear()
        acting = {a: o for a, o in obs.items() if a in env.agent_positions}      # living agents only
        obs, _, terms, truncs, _ = env.step(select_actions(modules, acting, generator))
        t += 1
        cell_of = {env.agent_positions[a]: a for a in preds()}
        spawned = {ret: ref for ref, ret in calls if ret is not None}
        for a in preds():
            if a in seen:
                continue
            seen.add(a)
            births += 1
            ref = spawned.get(tuple(env.agent_positions[a]))
            parent = cell_of.get(ref) if ref is not None else None
            if parent is None or parent == a or parent not in tag:
                unmatched += 1
                tag[a] = a                            # unknown parent: its own lineage (counted)
            else:
                tag[a] = tag[parent]
            bl = windows[-1]["births_by_lineage"]
            bl[tag[a]] = bl.get(tag[a], 0) + 1
        live = preds()
        n_sum += len(live)
        n_steps += 1
        if len(live) >= 2:
            tags = np.array([tag[a] for a in live])
            if len(set(tags.tolist())) >= 2:
                xy = np.array([env.agent_positions[a] for a in live])
                dist = cheb_dist(xy)
                b = min(nbins - 1, int((t - win_start) / (window / nbins)))
                shuffled = srng.permutation(tags)
                for R in RADII:
                    num, den, nf, nn = step_stats(tags, dist, R)
                    n0, d0, _, _ = step_stats(shuffled, dist, R)
                    a_ = acc[R]
                    a_["num"] += num
                    a_["den"] += den
                    a_["focal"] += nf
                    a_["nb"] += nn
                    a_["steps"] += 1
                    a_["bins_num"][b] += num
                    a_["bins_den"][b] += den
                    a_["null_num"] += n0
                    a_["null_den"] += d0
        if terms.get("__all__") or truncs.get("__all__") or not live:
            end_window(t)
            break
    env._find_available_spawn_position = original
    out = dict(seed=seed, steps=t, predator_births=births, unmatched_parents=unmatched,
               mean_predators=n_sum / n_steps if n_steps else None, predator_steps=n_sum, windows=[])
    for w in windows:
        tot = sum(w["births_by_lineage"].values())
        out["windows"].append(dict(start=w["start"], length=w["length"], founders=w["founders"],
                                   lineages_end=w["lineages_end"], births=tot,
                                   top_lineage_birth_share=(max(w["births_by_lineage"].values()) / tot) if tot else None))
    for R in RADII:
        out[f"R{R}"] = dict(acc[R])
    return out


def pool(eps, R):
    k = f"R{R}"
    num = sum(e[k]["num"] for e in eps)
    den = sum(e[k]["den"] for e in eps)
    bn = np.sum([e[k]["bins_num"] for e in eps], 0)
    bd = np.sum([e[k]["bins_den"] for e in eps], 0)
    nn_ = sum(e[k]["null_num"] for e in eps)
    nd_ = sum(e[k]["null_den"] for e in eps)
    nums = np.array([e[k]["num"] for e in eps])
    dens = np.array([e[k]["den"] for e in eps])
    brng = np.random.default_rng(7)
    boot = []
    for _ in range(2000):                                     # bootstrap over episodes of the pooled ratio
        ix = brng.integers(0, len(eps), len(eps))
        if dens[ix].sum() > 0:
            boot.append(nums[ix].sum() / dens[ix].sum())
    focal = sum(e[k]["focal"] for e in eps)
    return dict(r=num / den if den > 0 else None,
                r_by_quarter=[float(n / d) if d > 0 else None for n, d in zip(bn, bd)],
                r_shuffled_tags=nn_ / nd_ if nd_ > 0 else None,
                r_se_bootstrap=float(np.std(boot, ddof=1)) if len(boot) > 1 else None,
                neighbours_per_focal=sum(e[k]["nb"] for e in eps) / focal if focal else None,
                focal_rows=focal, steps=sum(e[k]["steps"] for e in eps))


def mean_or_none(v):
    return float(np.mean(v)) if len(v) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoints", nargs="+")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=250)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    results = {}
    for ck in args.checkpoints:
        modules = load_modules(ck)
        env = PredPreyGrass(run_config(ck))
        eps = [episode(env, modules, args.seed + k, args.window) for k in range(args.episodes)]
        ws = [w for e in eps for w in e["windows"] if w["founders"] >= 2 and w["length"] >= args.window]
        summ = {f"R{R}": pool(eps, R) for R in RADII}
        ps = sum(e["predator_steps"] for e in eps)
        summ["demography"] = dict(
            mean_predators=mean_or_none([e["mean_predators"] for e in eps if e["mean_predators"] is not None]),
            births_per_predator_step=sum(e["predator_births"] for e in eps) / ps if ps else None,
            unmatched_parents=sum(e["unmatched_parents"] for e in eps), births=sum(e["predator_births"] for e in eps),
            steps_mean=float(np.mean([e["steps"] for e in eps])))
        summ["windows"] = dict(
            n=len(ws), founders_mean=mean_or_none([w["founders"] for w in ws]),
            lineages_end_mean=mean_or_none([w["lineages_end"] for w in ws]),
            share_founders_left=mean_or_none([w["lineages_end"] / w["founders"] for w in ws]),
            top_lineage_birth_share_mean=mean_or_none([w["top_lineage_birth_share"] for w in ws
                                                       if w["top_lineage_birth_share"] is not None]))
        name = Path(ck).resolve().parents[1].name
        results[name] = dict(checkpoint=os.fspath(Path(ck).resolve()), window=args.window, summary=summ, episodes=eps)
        print(name, json.dumps({k: (v if k in ("windows", "demography") else
                                    {x: v[x] for x in ("r", "r_shuffled_tags", "r_se_bootstrap", "r_by_quarter",
                                                       "neighbours_per_focal")})
                                for k, v in summ.items()}), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
