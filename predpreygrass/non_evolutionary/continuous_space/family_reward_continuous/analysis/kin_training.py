"""Step 0, the halfway check and the tests of RESULTS.md, section 4: does a
family share change how predators use kin information?

Every trained run is played twice on the same seeds with measure_families.py,
with true kin labels and with fake ones (family_fake_labels). Each play's
output (a JSON file) is one input here. The kin index of a play is one sum
over its eligible samples divided by their number; a run's kin effect is
its true play's index minus its fake play's; the tested difference is the
shared run's kin effect minus the control run's.

Plays (from the repository root; M = the module's dotted path):

    python -m M.measure_families --checkpoint <run>/checkpoint --episodes 200 --seed 4000 --out true.json
    python -m M.measure_families --checkpoint <run>/checkpoint --episodes 200 --seed 4000 \\
        --set family_fake_labels=true --out fake.json

Step 0 (BE-01, kin inputs off, so both plays must be the same episodes):

    python -m M.measure_families --checkpoint <BE-01> --episodes 200 --seed 4000 \\
        --set predator_count=9 --set family_predator_count=3 [--set family_fake_labels=true] --out ...
    python -m M.analysis.kin_training step0 --true true.json --fake fake.json

Halfway check (iteration 1,500, 100 seeds from 3000) and final tests
(200 seeds from 4000), per pair:

    python -m M.analysis.kin_training halfway|final --control-true .. --control-fake .. \\
        --shared-true .. --shared-fake .. --out <report.json>

Verdict over the pairs:

    python -m M.analysis.kin_training verdict <pair 1 final report> [<pair 2 final report>]
"""

import argparse
import json

import numpy as np

RESAMPLES = 10_000
THRESHOLD = 0.03  # T1: the difference, in absolute value
HALFWAY_THRESHOLD = 0.015  # half of it
MIN_KIN_SAMPLES = 1000  # T1: eligible samples per play (final)
HALFWAY_EPISODES = 100
HALFWAY_FIRST_SEED = 3000
FINAL_FIRST_SEED = 4000
HALFWAY_MIN_COEXIST = 50  # of 100, per run
FINAL_EPISODES = 200
FINAL_MIN_COEXIST = 100  # of 200, per run (T2)
MAX_COEXIST_LOSS = 20  # T2: shared at most this many below control
MIN_BIRTH_GAIN = 0.10  # secondary


def load_play(path):
    with open(path) as f:
        return json.load(f)


def load(path):
    return load_play(path)["per_episode"]


def seeds(episodes):
    return [e["seed"] for e in episodes]


def kin_index(episodes):
    count = sum(e["kin_count"] for e in episodes)
    return sum(e["kin_sum"] for e in episodes) / count if count else None


def coexist(episodes):
    return sum(e["outcome"] == "coexist" for e in episodes)


def _arrays(episodes):
    return np.array([e["kin_sum"] for e in episodes], float), np.array([e["kin_count"] for e in episodes], float)


def _check_pair(true, fake):
    """The two plays of one run must be on the same seeds, in order."""
    if seeds(true) != seeds(fake):
        raise ValueError("the true and fake plays of a run must be on the same seeds")


def difference(control_true, control_fake, shared_true, shared_fake, rng, resamples=RESAMPLES):
    """The tested difference and its 95% bootstrap interval. Per resample the
    episodes of each run are drawn with replacement, independently for the
    two runs, the same draws for a run's true and fake plays (paired by
    seed). A resample in which a play has no eligible sample counts as 0."""
    _check_pair(control_true, control_fake)
    _check_pair(shared_true, shared_fake)
    indexes = {
        "control_true": kin_index(control_true),
        "control_fake": kin_index(control_fake),
        "shared_true": kin_index(shared_true),
        "shared_fake": kin_index(shared_fake),
    }
    result = {"indexes": indexes, "control_effect": None, "shared_effect": None, "difference": None}
    if all(value is not None for value in indexes.values()):
        result["control_effect"] = indexes["control_true"] - indexes["control_fake"]
        result["shared_effect"] = indexes["shared_true"] - indexes["shared_fake"]
        result["difference"] = result["shared_effect"] - result["control_effect"]

    def effects(true, fake):
        (true_sum, true_count), (fake_sum, fake_count) = _arrays(true), _arrays(fake)
        draws = rng.integers(0, len(true), size=(resamples, len(true)))
        tc, fc = true_count[draws].sum(1), fake_count[draws].sum(1)
        valid = (tc > 0) & (fc > 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            effect = true_sum[draws].sum(1) / tc - fake_sum[draws].sum(1) / fc
        return effect, valid

    control, control_valid = effects(control_true, control_fake)
    shared, shared_valid = effects(shared_true, shared_fake)
    diffs = np.where(control_valid & shared_valid, shared - control, 0.0)
    result["low"], result["high"] = (float(v) for v in np.percentile(diffs, [2.5, 97.5]))
    return result


def birth_gain(control, shared, rng, resamples=RESAMPLES):
    """Secondary: relative difference in predator births per episode (true
    plays), resampled independently per run. A resample with a control
    mean of 0 counts as 0; a control mean of 0 over all episodes: None."""
    c = np.array([e["predator_births"] for e in control], float)
    s = np.array([e["predator_births"] for e in shared], float)
    if c.mean() == 0:
        return {"gain": None, "low": 0.0, "high": 0.0}
    cm = c[rng.integers(0, len(c), size=(resamples, len(c)))].mean(1)
    sm = s[rng.integers(0, len(s), size=(resamples, len(s)))].mean(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        gains = np.where(cm > 0, sm / cm - 1, 0.0)
    low, high = np.percentile(gains, [2.5, 97.5])
    return {"gain": float(s.mean() / c.mean() - 1), "low": float(low), "high": float(high)}


def _plays(args):
    return [load_play(path) for path in (args.control_true, args.control_fake, args.shared_true, args.shared_fake)]


def _check_episodes(plays, episodes, first_seed):
    """Every play is on the registered seeds: first_seed, first_seed + 1,
    ... in order, each once."""
    expected = list(range(first_seed, first_seed + episodes))
    for play in plays:
        if seeds(play) != expected:
            raise ValueError(f"expected seeds {first_seed} to {first_seed + episodes - 1} in order, once each")


def check_play_files(control_true, control_fake, shared_true, shared_fake):
    """The four measure_families outputs of a pair: the true and fake plays
    of a run are of the same checkpoint, only the fake ones have fake
    labels, and the two runs are different checkpoints. Returns the two
    checkpoints."""
    for true, fake in ((control_true, control_fake), (shared_true, shared_fake)):
        if true["checkpoint"] is None or true["checkpoint"] != fake["checkpoint"]:
            raise ValueError("the true and fake plays of a run must be of the same checkpoint")
        if true["settings"].get("family_fake_labels") or not fake["settings"].get("family_fake_labels"):
            raise ValueError("only the fake play may have family_fake_labels")
        for key in set(true["settings"]) | set(fake["settings"]):
            if key != "family_fake_labels" and true["settings"].get(key) != fake["settings"].get(key):
                raise ValueError(f"the true and fake plays differ in {key}")
    if control_true["checkpoint"] == shared_true["checkpoint"]:
        raise ValueError("the control and shared runs must be different checkpoints")
    return {"control": control_true["checkpoint"], "shared": shared_true["checkpoint"]}


def step0(true, fake):
    """BE-01 does not see the labels: both plays must be the same episodes
    and the kin effect exactly 0."""
    _check_pair(true, fake)
    _check_episodes([true, fake], FINAL_EPISODES, FINAL_FIRST_SEED)
    same = all(a == b for a, b in zip(true, fake))
    t, f = kin_index(true), kin_index(fake)
    effect = None if t is None or f is None else t - f
    return {
        "same_episodes": same,
        "kin_index": t,
        "kin_effect": effect,
        "kin_samples": sum(e["kin_count"] for e in true),
        "passed": bool(same and effect == 0.0),
    }


def halfway(control_true, control_fake, shared_true, shared_fake):
    plays = [control_true, control_fake, shared_true, shared_fake]
    _check_episodes(plays, HALFWAY_EPISODES, HALFWAY_FIRST_SEED)
    result = difference(*plays, np.random.default_rng(0))
    stop = []
    if result["difference"] is None or abs(result["difference"]) < HALFWAY_THRESHOLD:
        stop.append(f"difference below {HALFWAY_THRESHOLD} in absolute value")
    if coexist(shared_true) < HALFWAY_MIN_COEXIST:
        stop.append(f"shared run: fewer than {HALFWAY_MIN_COEXIST} episodes with both species to the end")
    if coexist(control_true) < HALFWAY_MIN_COEXIST:
        stop.append(f"control run: fewer than {HALFWAY_MIN_COEXIST} episodes with both species to the end")
    result.update(
        coexist={"control": coexist(control_true), "shared": coexist(shared_true)},
        kin_samples={name: sum(e["kin_count"] for e in p) for name, p in zip(("control_true", "control_fake", "shared_true", "shared_fake"), plays)},
        stop=stop,
        decision="stop" if stop else "continue",
    )
    return result


def final(control_true, control_fake, shared_true, shared_fake):
    plays = [control_true, control_fake, shared_true, shared_fake]
    _check_episodes(plays, FINAL_EPISODES, FINAL_FIRST_SEED)
    result = difference(*plays, np.random.default_rng(0))
    samples = {name: sum(e["kin_count"] for e in p) for name, p in zip(("control_true", "control_fake", "shared_true", "shared_fake"), plays)}
    d = result["difference"]
    t1 = (
        d is not None
        and abs(d) >= THRESHOLD
        and (result["low"] > 0 or result["high"] < 0)
        and min(samples.values()) >= MIN_KIN_SAMPLES
    )
    c, s = coexist(control_true), coexist(shared_true)
    t2 = c >= FINAL_MIN_COEXIST and s >= FINAL_MIN_COEXIST and s >= c - MAX_COEXIST_LOSS
    births = birth_gain(control_true, shared_true, np.random.default_rng(0))
    secondary = births["gain"] is not None and births["gain"] >= MIN_BIRTH_GAIN and births["low"] > 0
    result.update(
        kin_samples=samples,
        coexist={"control": c, "shared": s},
        births=births,
        T1=bool(t1),
        T2=bool(t2),
        met=bool(t1 and t2),
        sign=None if d is None else (1 if d > 0 else -1 if d < 0 else 0),
        secondary=bool(secondary),
    )
    return result


def verdict(reports):
    """Met only if every pair meets T1 and T2 with the same sign, and both
    pairs were run (pair 2 runs only after pair 1 met). The reports must
    be of four different runs."""
    runs = [r["checkpoints"][arm] for r in reports for arm in ("control", "shared")]
    if len(set(runs)) != len(runs):
        raise ValueError("the pairs must be of different runs")
    signs = {r["sign"] for r in reports}
    met = len(reports) == 2 and all(r["met"] for r in reports) and len(signs) == 1
    secondary = len(reports) == 2 and all(r["secondary"] for r in reports)
    return {"pairs": len(reports), "met": bool(met), "sign": reports[0]["sign"] if met else None, "secondary": bool(secondary)}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    zero = sub.add_parser("step0")
    zero.add_argument("--true", required=True)
    zero.add_argument("--fake", required=True)
    for name in ("halfway", "final"):
        p = sub.add_parser(name)
        for key in ("--control-true", "--control-fake", "--shared-true", "--shared-fake", "--out"):
            p.add_argument(key, required=True)
    v = sub.add_parser("verdict")
    v.add_argument("reports", nargs="+")
    args = parser.parse_args()
    if args.command == "step0":
        report = step0(load(args.true), load(args.fake))
    elif args.command == "verdict":
        reports = []
        for path in args.reports:
            with open(path) as f:
                reports.append(json.load(f))
        report = verdict(reports)
    else:
        files = _plays(args)
        checkpoints = check_play_files(*files)
        report = (halfway if args.command == "halfway" else final)(*(f["per_episode"] for f in files))
        report["checkpoints"] = checkpoints
        report["inputs"] = {k: getattr(args, k) for k in ("control_true", "control_fake", "shared_true", "shared_fake")}
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
