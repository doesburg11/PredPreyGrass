"""The registered run (see PREREG.md): does an inherited willingness to copy the parent spread from 10%?

python -m ...erl_evolving_skill_copying.run      writes data/result.json"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

from predpreygrass.evolutionary.discrete_space.erl_evolving_skill_copying.evolve import ARMS, founder_net, run
from predpreygrass.evolutionary.discrete_space.erl_skill_copying.assay import places
from predpreygrass.evolutionary.discrete_space.erl_skill_copying.worlds import SEEDS, WORLDS

OUT = Path(__file__).parent / "data" / "result.json"
SPEEDS = {"fast": (0.5, 0.2), "own": (0.05, 0.02)}  # as in erl_skill_copying; "own" = the world's own
REPEATS = {"fast": 1, "own": 3}
INBORN, START, STEPS, EVERY = 0.1, 0.1, 5000, 250
MIN_PLACES, MIN_WORLDS, ALPHA = 20, 20, 0.01
BARS = {"fast": 0.50, "own": 0.15}  # smallest mean difference in final share


def one(job):
    """The arms of a world and repeat share founders, places, who is willing, and seeds."""
    world, speed, repeat, arm = job
    path = WORLDS / f"world_{world}.pkl"
    n = places(path)
    rng = np.random.default_rng([world, 20, repeat, list(SPEEDS).index(speed)])
    nets = [founder_net(rng, INBORN) for _ in range(n)]
    willing = np.zeros(n, int)
    willing[rng.choice(n, max(1, round(START * n)), replace=False)] = 1
    seed = world * 100 + 10 * list(SPEEDS).index(speed) + repeat
    return job, run(path, nets, willing, arm, STEPS, seed, SPEEDS[speed], EVERY)


def final_share(rows):
    """Share of willing predators at the last look with living predators (a dead population does not count as zero)."""
    alive = [r for r in rows if r["predators"]]
    return alive[-1]["willing"] / alive[-1]["predators"]


def collapsed(rows):
    return not rows[-1]["predators"] or not rows[-1]["prey"]


def compare(a, b, bar):
    d = np.array(a) - np.array(b)
    p = float(wilcoxon(d, alternative="greater").pvalue) if np.any(d != 0) else 1.0
    return {"difference": float(d.mean()), "p": p, "worlds_above": int((d > 0).sum()), "worlds_below": int((d < 0).sum()),
            "met": bool(d.mean() >= bar and p < ALPHA)}


def start_share(res, w, s):
    first = res[w, s, 0, "learned"][0]  # the same founders count in every arm and repeat
    return first["willing"] / first["predators"]


def judge(res, worlds, speeds):
    out = {}
    for s in speeds:
        share = {a: [float(np.mean([final_share(res[w, s, r, a]) for r in range(REPEATS[s])])) for w in worlds] for a in ARMS}
        ends = {a: [res[w, s, r, a] for w in worlds for r in range(REPEATS[s])] for a in ARMS}
        out[s] = {"mean_share": {a: float(np.mean(share[a])) for a in ARMS},
                  "predators_gone": {a: sum(not e[-1]["predators"] for e in ends[a]) for a in ARMS},
                  "prey_gone": {a: sum(not e[-1]["prey"] for e in ends[a]) for a in ARMS},
                  "collapsed": {a: sum(map(collapsed, ends[a])) for a in ARMS}, "runs_per_arm": len(ends["learned"]),
                  "worlds_learned_above_start": sum(x > start_share(res, w, s) for x, w in zip(share["learned"], worlds)),
                  "learned_vs_neutral": compare(share["learned"], share["neutral"], BARS[s]),
                  "learned_vs_swapped": compare(share["learned"], share["swapped"], BARS[s])}
    def many(s, arm):
        return 5 * out[s]["collapsed"][arm] > out[s]["runs_per_arm"]

    passed = {s: out[s]["learned_vs_neutral"]["met"] and out[s]["learned_vs_swapped"]["met"] and not many(s, "learned") for s in speeds}
    if len(worlds) < MIN_WORLDS or any(many(s, "neutral") for s in speeds):
        verdict = "INVALID"
    elif not passed["fast"]:
        verdict = "NOT MET WITH FAST LEARNING, OWN SPEED NOT TESTED"
    elif "own" not in speeds:
        verdict = "GO ON WITH THE OWN SPEED"
    else:
        verdict = "PASSED AT BOTH LEARNING SPEEDS" if passed["own"] else "PASSED WITH FAST LEARNING ONLY"
    return {"verdict": verdict, "worlds": worlds, "speeds": out}


def main():
    t = time.time()
    unfinished = [s for s in SEEDS if not (WORLDS / f"world_{s}.pkl").exists() and not (WORLDS / f"extinct_{s}.txt").exists()]
    if unfinished:
        sys.exit(f"INVALID: worlds not finished: {unfinished}")
    worlds = [s for s in SEEDS if (WORLDS / f"world_{s}.pkl").exists() and places(WORLDS / f"world_{s}.pkl") >= MIN_PLACES]
    OUT.parent.mkdir(exist_ok=True)
    res = {}
    for speeds in (("fast",), ("fast", "own")):  # the own speed only if fast learning passes
        s = speeds[-1]
        jobs = [(w, s, r, a) for r in range(REPEATS[s]) for w in worlds for a in ARMS]
        with Pool(30) as pool:
            for job, rows in pool.imap_unordered(one, jobs, chunksize=1):
                res[job] = rows
                print(*job, f"share {final_share(rows):.2f} predators {rows[-1]['predators']} step {rows[-1]['step']} {time.time() - t:.0f}s", flush=True)
        j = judge(res, worlds, speeds)
        OUT.write_text(json.dumps({**j, "raw": {"|".join(map(str, k)): v for k, v in sorted(res.items())}}))
        print(json.dumps(j, indent=1), flush=True)
        if j["verdict"] != "GO ON WITH THE OWN SPEED":
            break


if __name__ == "__main__":
    main()
