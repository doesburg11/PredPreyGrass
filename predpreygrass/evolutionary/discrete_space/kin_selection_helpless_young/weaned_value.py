"""Descendant value of a weaned infant (MEASURE_WEANED.md): a described measurement, not a registered test.

Two estimates, in the world of the helpless-infant screens (scale 4, DEPEND 60):
  * observed: descendants after WINDOW steps (ageing.credit) of infants dependent at the fork, split by whether they reached weaning in the
    original copy (an infant cannot reproduce before weaning);
  * rescue: in a second copy, up to K_MAX hungry infants (eligible as in the hungry-infant screen: energy below 2.5, a non-mother adult within 3
    cells) get enough energy to reach weaning without any feeding. Gain per rescue = rescue copy minus original; deaths averted per rescue =
    weaned in the rescue copy minus weaned in the original. Value per averted death = summed gain / summed deaths averted.
No cost copy. Seeds 50000 + 100 x policy index + i.
"""
import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

from ..eco_evolutionary_kin_selection import fast_world as f
from ..eco_evolutionary_kin_selection.ageing import credit, shift
from ..eco_evolutionary_kin_selection.simulation import run_jobs
from . import helpless_world as h
from . import infant_value as iv

POLICIES, SEEDS, FIRST_SEED = (43, 44, 45, 46, 47), 4, 50000
FORKS, WINDOW, HUNGRY, MARGIN = 6, 750, 2.5, 0.3
BOOT = 10_000


def seed_of(policy, i):
    return FIRST_SEED + 100 * POLICIES.index(policy) + i


def need(t0, born, depend, energy):
    """Extra energy so that an infant reaches weaning without any feeding: loss for every remaining dependent step, plus a margin."""
    steps = born + depend - t0  # dependent steps t0 + 1 ... born + depend
    return np.maximum(0.0, f.LOSS[f.PRED] * steps + MARGIN - energy)


def alive(sim, nums):
    return np.isin(nums, sim.w.get("num"))


def one_fork(sim, rng, window=WINDOW):
    w = sim.w
    t0 = w.t
    nums, born, x, y, mother = w.get("num"), w.get("born"), w.get("x"), w.get("y"), w.get("mother")
    energy = w.e[: w.n][w.a[0, : w.n] == f.PRED].copy()
    young, _ = iv.eligible(t0, born, x, y, energy, nums, mother, w.depend, HUNGRY)
    if not len(young):
        return "none"
    dep = np.flatnonzero((born > 0) & (t0 - born < w.depend))  # every infant dependent at the fork (observed part)
    k = min(iv.K_MAX, len(young))
    given = rng.permutation(young)[:k]
    rescue = sim.fork()
    extra = need(t0, born[given], w.depend, energy[given])
    shift(rescue, given, extra)
    wean_at = born + w.depend  # an infant has weaned if it is alive after the step where t - born == depend
    weaned_o, weaned_r = np.zeros(len(nums), bool), np.zeros(len(nums), bool)
    for t in range(1, window + 1):
        sim.step()
        rescue.step()
        dead = [n for n, s in (("original", sim), ("rescue", rescue)) if 0 in s.w.counts()]
        if dead:
            return {"extinct": dead, "step": t0, "after": t}
        due = np.flatnonzero(wean_at == t0 + t)
        if len(due):
            weaned_o[due] = alive(sim, nums[due])
            weaned_r[due] = alive(rescue, nums[due])
    base, plus = credit(sim, nums, t0), credit(rescue, nums, t0)
    rest = np.setdiff1d(np.arange(len(nums)), given)
    return {"step": t0, "predators": int(w.counts()[0]), "k": int(k), "dependent": len(dep),
            "observed": {"weaned": [float(v) for v in base[dep][weaned_o[dep]]], "died": [float(v) for v in base[dep][~weaned_o[dep]]]},
            "rescue": {"gain": [float(v) for v in (plus - base)[given]], "weaned original": [bool(v) for v in weaned_o[given]],
                       "weaned rescue": [bool(v) for v in weaned_r[given]], "extra energy": [float(v) for v in extra],
                       "infant age": [int(t0 - born[i]) for i in given], "living mother": [bool(v) for v in np.isin(mother[given], nums)],
                       "others": float((plus - base)[rest].sum())}}


def run(runs_dir, policy, seed, forks=FORKS, window=WINDOW):
    t0 = time.time()
    sim = h.Sim(runs_dir, policy, seed, iv.SCALE, iv.SIGMA, "cpu")
    for _ in range(iv.BURN):
        sim.step()
        if 0 in sim.w.counts():
            return {"policy": policy, "seed": seed, "end": "extinct", "forks": [], "seconds": time.time() - t0}
    rng = np.random.default_rng([seed, 43])
    out = []
    while len(out) < forks:
        r = one_fork(sim, rng, window)
        if isinstance(r, dict) and "extinct" in r:
            return {"policy": policy, "seed": seed, "end": "extinct", "forks": out, "lost fork": r, "seconds": time.time() - t0}
        if r == "none":
            sim.step()
            if 0 in sim.w.counts():
                return {"policy": policy, "seed": seed, "end": "extinct", "forks": out, "seconds": time.time() - t0}
            continue
        out.append(r)
    return {"policy": policy, "seed": seed, "end": "done", "forks": out, "seconds": time.time() - t0}


def one(job):
    runs, (k, i) = job
    return {"i": i, **run(runs, k, seed_of(k, i))}


def per_world(r):
    """Sums per world: observed weaned (sum, n), observed died (sum, n), rescue gain sum, rescues, deaths averted."""
    o = [x["observed"] for x in r["forks"]]
    q = [x["rescue"] for x in r["forks"]]
    gain = sum(sum(x["gain"]) for x in q)
    averted = sum(sum(b) - sum(a) for a, b in ((x["weaned original"], x["weaned rescue"]) for x in q))
    return np.array([sum(sum(x["weaned"]) for x in o), sum(len(x["weaned"]) for x in o), sum(sum(x["died"]) for x in o),
                     sum(len(x["died"]) for x in o), gain, sum(len(x["gain"]) for x in q), averted], float)


def value(gain, averted):
    """Summed gain / summed deaths averted; with no death averted the value is undefined and counted as +inf (against closing)."""
    gain, averted = np.asarray(gain, float), np.asarray(averted, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(averted > 0, gain / np.where(averted > 0, averted, 1), np.inf)


def summary(rows, boot=BOOT):
    s = np.array([per_world(r) for r in rows if r["forks"]])
    if not len(s):
        return None

    def stats(t):
        return {"observed, weaned infant": t[..., 0] / t[..., 1], "observed, infant that died": t[..., 2] / np.maximum(1, t[..., 3]),
                "share of dependent infants weaned": t[..., 1] / (t[..., 1] + t[..., 3]),
                "rescue gain per rescue": t[..., 4] / t[..., 5], "deaths averted per rescue": t[..., 6] / t[..., 5],
                "value per averted death": value(t[..., 4], t[..., 6])}

    point = stats(s.sum(0))
    t = s[np.random.default_rng(3).integers(0, len(s), (boot, len(s)))].sum(1)
    t = t[(t[:, 1] > 0) & (t[:, 5] > 0)]  # a resample of worlds without forks is not possible when every world has forks (rows filtered above)
    res = stats(t)
    q = lambda v: [float(np.quantile(v, 0.025, method="lower")), float(np.quantile(v, 0.975, method="higher"))]
    out = {k: {"estimate": float(point[k]), "interval": q(res[k])} for k in point}
    out["resamples with no death averted (value counted as unbounded)"] = float(np.mean(t[:, 6] <= 0))
    lost = [r["lost fork"]["extinct"] for r in rows if "lost fork" in r]
    out["forks lost to extinction, by copies that died"] = [", ".join(x) for x in lost]
    out["forks lost where only the rescue copy died"] = sum("original" not in x for x in lost)
    out["counts"] = {"worlds": len(s), "infants observed": int(s[:, 1].sum() + s[:, 3].sum()), "rescues": int(s[:, 5].sum()),
                     "deaths averted": float(s[:, 6].sum())}
    forks = [x for r in rows for x in r["forks"]]
    out["described"] = {"extra energy per rescue (median)": float(np.median([v for x in forks for v in x["rescue"]["extra energy"]])),
                        "rescued infants with a living mother (share)": float(np.mean([v for x in forks for v in x["rescue"]["living mother"]])),
                        "others per rescue": float(sum(x["rescue"]["others"] for x in forks) / max(1, out["counts"]["rescues"])),
                        "worlds done": sum(r["end"] == "done" for r in rows), "seconds per world (mean)": float(np.mean([r["seconds"] for r in rows]))}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=20)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if (a.out / "summary.json").exists():
        raise FileExistsError(a.out / "summary.json")
    rows = run_jobs(one, [(a.runs_dir, (k, i)) for i in range(SEEDS) for k in POLICIES], a.workers)
    with gzip.open(a.out / "runs.jsonl.gz", "wt") as fh:
        fh.writelines(json.dumps(r) + "\n" for r in rows)
    v = summary(rows)
    (a.out / "summary.json").write_text(json.dumps(v, indent=1))
    print(json.dumps(v, indent=1))


if __name__ == "__main__":
    main()
