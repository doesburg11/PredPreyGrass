"""The registered run (see PREREG.md): chains of cohorts in which newborns copy a surviving elder.

python -m ...erl_skill_copying.run           all worlds, writes data/result.json
python -m ...erl_skill_copying.run pilot     the pilot worlds, writes to runs/pilot.json"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from predpreygrass.evolutionary.discrete_space.erl_skill_copying.assay import newborn_net, places, run_cohort, skill
from predpreygrass.evolutionary.discrete_space.erl_skill_copying.worlds import PILOT_SEEDS, SEEDS, WORLDS

HERE = Path(__file__).parent
SPEEDS = {"fast": (0.5, 0.2), "own": (0.05, 0.02)}  # learning rates for good and bad news; "own" = the world's own
ARMS = ("learned", "birth", "swapped")
COHORTS, LIFE, TEST = 10, 200, 150
MIN_PLACES, MIN_WORLDS, ALPHA = 20, 20, 0.01
FLOOR = 0.01  # a world mean below this counts as this, so that ratios exist
BARS = {"fast": 1.25, "own": 1.10}


def test_food(path, nets, seed):
    """Means per predator over 150 steps with learning switched off, and the mean skill of the networks."""
    r = run_cohort(path, nets, TEST, seed, False)
    return {"food": float(r["food"].mean()), "kills": float(r["kills"].mean()), "births": float(r["births"].mean()), "alive": float((r["died"] > TEST).mean()),
            "skill": [float(x) for x in np.mean([skill(x) for x in nets], axis=0)]}


def chain(job):
    """One chain in one world. The arms of a world share the first newborns and the test seed."""
    world, speed, arm = job
    path, k = WORLDS / f"world_{world}.pkl", list(SPEEDS).index(speed) if speed in SPEEDS else 9
    first = np.random.default_rng([world, k, 1])
    n = places(path)
    if speed == "once":  # no chain: predators with the built-in hunting rule
        return job, test_food(path, [newborn_net(first, True) for _ in range(n)], world * 100 + 99)
    pick = np.random.default_rng([world, k, 2, ARMS.index(arm)])
    good, bad = SPEEDS[speed]
    nets, survivors, out = [newborn_net(first) for _ in range(n)], [], {}
    if arm == "learned":  # the same first newborns, before anybody copied
        out["after_0"] = test_food(path, nets, world * 100 + 99)
    for g in range(1, COHORTS + 1):
        r = run_cohort(path, nets, LIFE, world * 100 + g, True, {"carnivore_lr_positive": good, "carnivore_lr_negative": bad},
                       marks=(LIFE,), swapped=arm == "swapped")
        live = r["nets"][LIFE]
        elders = [j for j in range(n) if live[j] is not None]
        survivors.append(len(elders) / n)
        if elders:
            nets = [nets[j] if arm == "birth" else live[j] for j in pick.choice(elders, n)]
        else:  # nobody left to copy: the next newborns start without skill
            nets = [newborn_net(pick) for _ in range(n)]
        if g in (1, COHORTS):
            out[f"after_{g}"] = test_food(path, nets, world * 100 + 99)
    return job, {**out, "survivors": survivors}


def compare(a, b, bar):
    """Is a/b at least `bar` (geometric mean over worlds), and above 1 (one-sided Wilcoxon signed-rank test)?"""
    d = np.log(np.maximum(a, FLOOR) / np.maximum(b, FLOOR))
    p = float(wilcoxon(d, alternative="greater").pvalue) if np.any(d != 0) else 1.0
    ratio = float(np.exp(d.mean()))
    return {"ratio": ratio, "p": p, "worlds_above": int((d > 0).sum()), "worlds": len(d), "met": bool(ratio >= bar and p < ALPHA)}


def judge(res, worlds, speeds=tuple(SPEEDS)):
    def get(speed, arm, when=f"after_{COHORTS}", what="food"):
        return [res[w, speed, arm][when][what] for w in worlds]

    tests, hunting = {}, {}
    for s in speeds:
        tests[s] = {"learned_vs_birth": compare(get(s, "learned"), get(s, "birth"), BARS[s]),
                    "learned_vs_swapped": compare(get(s, "learned"), get(s, "swapped"), BARS[s]),
                    "learned_vs_newborn": compare(get(s, "learned"), get(s, "learned", "after_0"), BARS[s])}
        # outside the verdict: may the gain be called hunting, and what does one life give?
        hunting[s] = {f"kills_vs_{a}": compare(get(s, "learned", what="kills"), get(s, a, what="kills"), 1.0) for a in ("birth", "swapped")}
        hunting[s]["one_life"] = compare(get(s, "learned", "after_1"), get(s, "birth", "after_1"), 1.0)
    passed = {s: all(t["met"] for t in tests[s].values()) for s in speeds}
    if len(worlds) < MIN_WORLDS:
        verdict = "INVALID"
    elif not passed["fast"]:
        verdict = "STOP"
    elif "own" not in speeds:
        verdict = "GO ON WITH THE OWN SPEED"  # the check halfway
    else:
        verdict = "GO, ALSO AT THE WORLD'S OWN LEARNING SPEED" if passed["own"] else "GO, ONLY WITH FASTER LEARNING"
    return {"verdict": verdict, "worlds": worlds, "tests": tests, "outside_verdict": hunting}


def main(seeds, out, pilot=False):
    t = time.time()
    unfinished = [s for s in seeds if not (WORLDS / f"world_{s}.pkl").exists() and not (WORLDS / f"extinct_{s}.txt").exists()]
    if unfinished:
        sys.exit(f"INVALID: worlds not finished: {unfinished}")
    worlds = [s for s in seeds if (WORLDS / f"world_{s}.pkl").exists() and places(WORLDS / f"world_{s}.pkl") >= MIN_PLACES]
    res = {}
    out.parent.mkdir(parents=True, exist_ok=True)
    for speeds in (("fast",), ("fast", "own")):  # half of the run each; the second half only if the first passes
        jobs = [(w, speeds[-1], a) for w in worlds for a in ARMS] + [(w, "once", "builtin") for w in worlds if len(speeds) == 1]
        with Pool(30) as pool:
            for job, r in pool.imap_unordered(chain, jobs, chunksize=1):
                res[job] = r
                print(*job, f"{time.time() - t:.0f}s", flush=True)
        j = judge(res, worlds, speeds)
        out.write_text(json.dumps({**j, "raw": {"|".join(map(str, k)): v for k, v in sorted(res.items())}}, indent=1))
        print(json.dumps(j, indent=1), flush=True)
        if j["verdict"] in ("STOP", "INVALID") and not pilot:
            break


if __name__ == "__main__":
    main(PILOT_SEEDS, HERE / "runs" / "pilot.json", True) if sys.argv[1:] == ["pilot"] else main(SEEDS, HERE / "data" / "result.json")
