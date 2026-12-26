"""How related are a predator's neighbours, and how uneven are births? Read-only replay of trained checkpoints.

Asked for by the user on 2026-12-26 (PredPreyGrass research_notes/why_arising_fails, after section 3e: in the
indirect-reciprocity grid, helping became established from none only with related neighbours, r about 0.45 by
founder lineage). This measures the same quantity in the continuous base world, where nothing is inherited but the
lineage: the policies are trained and fixed, so relatedness here comes from demography (births near the parent,
movement, deaths) alone.

Usage (from the repository root):
    python -m predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.analysis.neighbour_relatedness \
        --episodes 20 --out <json> <run_dir> [<run_dir> ...]

Lineage tags, as in the grid probe: at physics steps 0, W, 2W, ... (W = --window, default 2000) every living predator
becomes the founder of its own lineage; each newborn takes its parent's tag (the parent's at birth). Measured after
every environment step (every action_repeat physics steps), for predators only, at neighbour radii R (default 50,
100, 200; birth places the newborn 32 from its parent; predators see 200):
  - neighbours within R (torus distance);
  - relatedness r_R relative to the population, pooled over steps: for each predator i with at least one neighbour,
    x_i = share of its neighbours with its tag, p_i = share of the other living predators with its tag;
    r = sum(x_i - p_i) / sum(1 - p_i) over all such (i, step) with 2 or more lineages alive. In a large population
    this is what the grid probe's slope of neighbours' mean marker on own marker measures when each lineage carries an
    independent random marker; with about 11 predators that slope is strongly biased downward (self-exclusion and few
    focal individuals per step: about -0.1 under random placement, and lower in a smoke run), so it is not used;
  - control from the same steps: r with the tags shuffled among the living predators at each step (expected 0);
  - by time since the tag (bins of W / 4);
  - lineages left at the end of each window, out of the founders at its start, and the share of the window's births
    by the most fertile founder lineage (summaries over full-length windows only; a window that the episode's end cuts
    short is measured for r but left out of these).
  - SE of the pooled r: bootstrap over episodes.
Changed after the Codex review (2026-12-26): living predators are env.predators (not filtered by env.active), a window
starts at the actual tag time, window summaries use full-length windows only, the SE is a bootstrap of the pooled
ratio.
Policies act as in training (stochastic). Nothing is written to the run directories.

Predictions (2026-12-26, written before running): at R = 200, pooled r below 0.2 in every run ~60% (predators move
fast relative to the world, 5 per step in 800 x 800, so newborns leave their parent quickly); r at R = 50 higher than
at R = 200 in every run ~80%; r in the first quarter of a window higher than in the last ~70%.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.checkpoints import (
    checkpoint_env_config,
    load_modules,
)
from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.environment import (
    PredPreyGrassContinuous,
)
from predpreygrass.non_evolutionary.continuous_space.base_environment_continuous.eval import select_actions

RADII = (50.0, 100.0, 200.0)


def torus_dist(xy, w, h):
    """Pairwise torus distances of points xy (n x 2)."""
    d = np.abs(xy[:, None, :] - xy[None, :, :])
    d[..., 0] = np.minimum(d[..., 0], w - d[..., 0])
    d[..., 1] = np.minimum(d[..., 1], h - d[..., 1])
    return np.sqrt((d ** 2).sum(-1))


def step_stats(tags, dist, radius):
    """Identity terms for one step: (sum x - p, sum 1 - p, focal count, neighbour count)."""
    n = len(tags)
    same = tags[:, None] == tags[None, :]
    np.fill_diagonal(same, False)
    nb = dist <= radius
    np.fill_diagonal(nb, False)
    cnt = nb.sum(1)
    num = den = 0.0
    rows = []
    for i in range(n):
        if cnt[i] == 0:
            continue
        x = same[i][nb[i]].mean()
        p = same[i].sum() / (n - 1)
        num += x - p
        den += 1 - p
        rows.append(i)
    return num, den, len(rows), int(cnt.sum())


def episode(env, modules, seed, window):
    births = []                                   # (time_step, child, parent) from _reproduce
    original = env._reproduce

    def wrapped(rewards, terminateds, truncateds, infos):
        born = original(rewards, terminateds, truncateds, infos)
        for child, parent in born:
            if child.startswith("predator"):
                births.append((env.time_step, child, parent))
        return born

    env._reproduce = wrapped
    generator = torch.Generator().manual_seed(seed)
    srng = np.random.default_rng((seed, 99))                 # tag shuffles of the control
    obs, _ = env.reset(seed=seed)
    tag = {}
    win_start = None
    nbins = 4
    acc = {R: dict(num=0.0, den=0.0, focal=0, nb=0, steps=0, bins_num=[0.0] * nbins, bins_den=[0.0] * nbins,
                   null_num=0.0, null_den=0.0) for R in RADII}
    windows = []
    seen_births = 0

    def start_window(t):
        live = [a.id for a in env.predators]                     # env.predators holds the living predators
        for a in live:
            tag[a] = a
        windows.append(dict(start=t, founders=len(live), births_by_lineage={}, lineages_end=None, length=None))

    def end_window():
        if windows:
            live = [a.id for a in env.predators]
            windows[-1]["lineages_end"] = len({tag[a] for a in live})
            windows[-1]["length"] = env.time_step - windows[-1]["start"]

    while True:
        t = env.time_step
        if win_start is None or t - win_start >= window:
            end_window()
            win_start = t                                       # the actual tag time (decisions can be cut short)
            start_window(t)
        acting = {a: obs[a] for a in env.active}
        obs, _, terms, truncs, _ = env.step(select_actions(modules, acting, generator, True))
        for (tb, child, parent) in births[seen_births:]:
            tag[child] = tag[parent]
            bl = windows[-1]["births_by_lineage"]
            bl[tag[child]] = bl.get(tag[child], 0) + 1
        seen_births = len(births)
        live = list(env.predators)
        if len(live) >= 2:
            tags = np.array([tag[a.id] for a in live])
            if len(set(tags.tolist())) >= 2:
                xy = np.array([[a.position.x, a.position.y] for a in live])
                dist = torus_dist(xy, env.width, env.height)
                b = min(nbins - 1, int((env.time_step - win_start) / (window / nbins)))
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
        if terms["__all__"] or truncs["__all__"]:
            end_window()
            break
    env._reproduce = original
    out = dict(seed=seed, physics_steps=env.time_step, predator_births=len(births), windows=[])
    for w in windows:
        tot = sum(w["births_by_lineage"].values())
        out["windows"].append(dict(start=w["start"], length=w["length"], founders=w["founders"],
                                   lineages_end=w["lineages_end"],
                                   births=tot,
                                   top_lineage_birth_share=(max(w["births_by_lineage"].values()) / tot) if tot else None))
    for R in RADII:
        a_ = acc[R]
        out[f"R{int(R)}"] = dict(num=a_["num"], den=a_["den"], focal=a_["focal"], nb=a_["nb"], steps=a_["steps"],
                                 bins_num=a_["bins_num"], bins_den=a_["bins_den"], null_num=a_["null_num"],
                                 null_den=a_["null_den"])
    return out


def pool(eps, R):
    k = f"R{int(R)}"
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
                focal_rows=focal, steps=sum(e[k]["steps"] for e in eps),
                r_by_episode=[e[k]["num"] / e[k]["den"] if e[k]["den"] > 0 else None for e in eps])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--window", type=int, default=2000)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    torch.set_num_threads(1)
    results = {}
    for run in args.runs:
        ck = (Path(run) / "checkpoint").resolve()
        cfg = checkpoint_env_config(ck)
        modules = load_modules(ck)
        env = PredPreyGrassContinuous(cfg)
        if args.window % env.action_repeat:
            raise SystemExit(f"--window must be a multiple of action_repeat ({env.action_repeat})")
        eps = [episode(env, modules, args.seed + k, args.window) for k in range(args.episodes)]
        ws = [w for e in eps for w in e["windows"] if w["founders"] >= 2 and w["length"] >= args.window]
        summ = {f"R{int(R)}": pool(eps, R) for R in RADII}
        def mean_or_none(v):
            return float(np.mean(v)) if len(v) else None
        summ["windows"] = dict(
            n=len(ws), founders_mean=mean_or_none([w["founders"] for w in ws]),
            lineages_end_mean=mean_or_none([w["lineages_end"] for w in ws]),
            share_founders_left=mean_or_none([w["lineages_end"] / w["founders"] for w in ws]),   # mean per window
            top_lineage_birth_share_mean=mean_or_none([w["top_lineage_birth_share"] for w in ws   # mean per window
                                                       if w["top_lineage_birth_share"] is not None]))
        results[Path(run).name] = dict(window=args.window, summary=summ, episodes=eps)
        print(Path(run).name, json.dumps({k: (v if k == "windows" else {x: v[x] for x in
                                          ("r", "r_shuffled_tags", "r_se_bootstrap", "r_by_quarter", "neighbours_per_focal")})
                                          for k, v in summ.items()}), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
