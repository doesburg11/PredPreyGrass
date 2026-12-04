"""Step 2d: Hamilton's force of selection in PPG from measured demography
(DESIGN.md). Reads the worker_*.jsonl files written by measure_ppg.py (with
parent ages logged) and computes per species, ages in decisions:

- L(x): Kaplan-Meier probability of being alive at the start of age x;
- m(x): births by parents aged x over animals at risk at age x;
- S(a) = sum_{x>=a} L(x) m(x) / sum_x L(x) m(x), the share of expected
  lifetime reproduction still ahead at age a (Hamilton's force of selection
  on an age-specific hazard, up to scaling, with r = 0);
- a50, a10: first ages with S(a) <= 0.5 and <= 0.1;

with 2000 bootstrap resamples of whole episodes, and the registered test T2d.

    python -m predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.force_of_selection <out>
"""

import argparse
import json
from pathlib import Path

import numpy as np

SPECIES = ("predator", "prey")
N_BOOT = 2000
MIN_BIRTHS = 200
# The registered step-2d dataset (DESIGN.md).
REGISTERED = {"episodes": 200, "seed_base": 2000}


def check_registered(out, episodes):
    """Refuse to issue T2d unless out holds exactly the registered run:
    CT-05's final checkpoint, 200 episodes with ids 0-199 (seeds 2000-2199),
    each once."""
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.measure_ppg import CT05

    settings = json.loads((Path(out) / "settings.json").read_text())
    problems = [f"{k} {settings.get(k)!r} != {v!r}" for k, v in REGISTERED.items() if settings.get(k) != v]
    if Path(settings.get("checkpoint", "")).resolve() != Path(CT05).resolve():
        problems.append(f"checkpoint {settings.get('checkpoint')!r} is not CT-05's final checkpoint")
    ids = sorted(e["episode"] for e in episodes)
    if ids != list(range(REGISTERED["episodes"])):
        problems.append(f"episode ids are not exactly 0-{REGISTERED['episodes'] - 1} once each ({len(ids)} episodes)")
    if problems:
        raise ValueError("not the registered step-2d dataset: " + "; ".join(problems))


def episode_counts(episode, species, max_age, founders=True):
    """(at_risk, deaths, births) per age 0..max_age for one episode.
    at_risk[x]: animals whose observed life reaches age x (alive at the start
    of age x, so censored animals count up to their last age)."""
    at_risk = np.zeros(max_age + 1)
    deaths = np.zeros(max_age + 1)
    births = np.zeros(max_age + 1)
    for life in episode["lives"]:
        if life["species"] != species or (not founders and life["founder"]):
            continue
        duration = min(life["end"] - life["birth"], max_age)
        at_risk[: duration + 1] += 1
        if life["cause"] != "censored":
            deaths[duration] += 1
        for age in life["births"]:
            births[min(age, max_age)] += 1
    return at_risk, deaths, births


def schedule(at_risk, deaths, births):
    """(L, m, S) from pooled counts. Age x is the number of decisions
    since birth at the decision's end; an animal dying during decision x
    is at risk at x and leaves L only from x + 1, and a birth during x
    counts in m(x) over the same at-risk set. L and m share this
    convention, so their product, and S, are those of an attained-age
    census."""
    q = np.divide(deaths, at_risk, out=np.zeros_like(deaths), where=at_risk > 0)
    survive = np.cumprod(1.0 - q)
    L = np.concatenate([[1.0], survive[:-1]])
    m = np.divide(births, at_risk, out=np.zeros_like(births), where=at_risk > 0)
    lm = L * m
    total = lm.sum()
    S = np.cumsum(lm[::-1])[::-1] / total if total > 0 else np.full_like(lm, np.nan)
    return L, m, S


def first_age_at_or_below(S, level):
    hits = np.flatnonzero(S <= level)
    return int(hits[0]) if len(hits) else None


def counts_by_episode(episodes, max_age, founders=True):
    return {s: np.array([episode_counts(e, s, max_age, founders) for e in episodes]) for s in SPECIES}


def ages_from(counts, index):
    out = {}
    for s in SPECIES:
        at_risk, deaths, births = counts[s][index].sum(axis=0)
        _, _, S = schedule(at_risk, deaths, births)
        out[s] = (first_age_at_or_below(S, 0.5), first_age_at_or_below(S, 0.1))
    return out


def analyze(out, n_boot=N_BOOT, seed=0, registered=True):
    out = Path(out)
    episodes = [json.loads(line) for p in sorted(out.glob("worker_*.jsonl")) for line in p.open()]
    if registered:
        check_registered(out, episodes)
    if any("births" not in life for e in episodes for life in e["lives"]):
        raise ValueError("these episodes have no parent ages; rerun measure_ppg.py")
    max_age = max(e["decisions"] for e in episodes)
    counts = counts_by_episode(episodes, max_age)
    every = np.arange(len(episodes))
    point = ages_from(counts, every)
    rng = np.random.default_rng(seed)
    boot = {"a50": [], "a10": []}
    for _ in range(n_boot):
        ages = ages_from(counts, rng.integers(0, len(episodes), len(episodes)))
        for k, key in enumerate(("a50", "a10")):
            pred, prey = ages["predator"][k], ages["prey"][k]
            boot[key].append(np.nan if pred is None or prey is None else prey - pred)
    result = {"episodes": len(episodes), "max_age_observed": max_age, "species": {}}
    curves = {}
    for s in SPECIES:
        at_risk, deaths, births = counts[s].sum(axis=0)
        L, m, S = schedule(at_risk, deaths, births)
        curves[s] = (L, m, S)
        nz = np.flatnonzero(births)
        result["species"][s] = {
            "births": int(births.sum()),
            "a50": point[s][0],
            "a10": point[s][1],
            "first_birth_age_p05": int(np.percentile(np.repeat(np.arange(len(births)), births.astype(int)), 5)) if births.sum() else None,
            "mean_parent_age": float((np.arange(len(births)) * births).sum() / births.sum()) if births.sum() else None,
            "net_reproduction_R0": float((L * m).sum()),
            "youngest_birth_age": int(nz[0]) if len(nz) else None,
            "a10_limited_by_episode_length": bool(point[s][1] is not None and point[s][1] >= 0.9 * max_age),
        }
    # Exploratory: founders excluded.
    no_founders = counts_by_episode(episodes, max_age, founders=False)
    result["exploratory_without_founders"] = {s: dict(zip(("a50", "a10"), v)) for s, v in ages_from(no_founders, every).items()}
    test = {}
    for key in ("a50", "a10"):
        diffs = np.array(boot[key], dtype=float)
        finite = diffs[~np.isnan(diffs)]
        lo, hi = np.percentile(finite, [2.5, 97.5]) if len(finite) else (np.nan, np.nan)
        k = 0 if key == "a50" else 1
        pred, prey = point["predator"][k], point["prey"][k]
        test[key] = {
            "prey_minus_predator": None if pred is None or prey is None else prey - pred,
            "ci95": None if np.isnan(lo) else [float(lo), float(hi)],
            "bootstrap_missing": int(np.isnan(diffs).sum()),
            "met": bool(pred is not None and prey is not None and prey < pred and not np.isnan(diffs).any() and hi < 0),
        }
    valid = all(result["species"][s]["births"] >= MIN_BIRTHS for s in SPECIES)
    result["T2d"] = {"met": bool(valid and test["a50"]["met"] and test["a10"]["met"]), "valid_births": valid, **test}
    if not registered:
        result["T2d"] = {"met": None, "note": "unregistered dataset (smoke test): no T2d verdict", **test}
    (out / "force_of_selection.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez(out / "force_of_selection.npz", **{f"{s}_{n}": v for s in SPECIES for n, v in zip("LmS", curves[s])})
    _plot(out, curves, result)
    print(json.dumps(result, indent=2))
    return result


def _plot(out, curves, result):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    colors = {"predator": "tab:red", "prey": "tab:blue"}
    for s in SPECIES:
        L, m, S = curves[s]
        x = np.arange(len(L))
        axes[0].plot(x, np.maximum(L, 1e-4), color=colors[s], label=s)
        width = 25
        bins = len(m) // width
        axes[1].plot(np.arange(bins) * width + width / 2, m[: bins * width].reshape(bins, width).mean(axis=1), color=colors[s], label=s)
        axes[2].plot(x, S, color=colors[s], label=f"{s}: a50 {result['species'][s]['a50']}, a10 {result['species'][s]['a10']}")
    axes[0].set_yscale("log")
    axes[0].set_ylim(1e-3, 1.05)
    axes[0].set_title("L(x): alive at the start of age x")
    axes[1].set_title("m(x): births per animal at risk (25-decision bins)")
    axes[2].set_title("S(a): share of lifetime reproduction ahead")
    for ax in axes:
        ax.set_xlabel("age (decisions)")
        ax.legend(fontsize=8)
    axes[2].axhline(0.5, color="k", ls=":", lw=0.8)
    axes[2].axhline(0.1, color="k", ls=":", lw=0.8)
    fig.tight_layout()
    fig.savefig(out / "step2d_force_of_selection.png", dpi=120)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out")
    parser.add_argument("--unregistered", action="store_true", help="smoke tests only: skip the registered-dataset check (no valid T2d)")
    args = parser.parse_args()
    analyze(args.out, registered=not args.unregistered)


if __name__ == "__main__":
    main()
