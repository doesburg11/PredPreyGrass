"""analysis/neighbour_relatedness.py: distances, the identity measure, its null, and parent matching in a replay."""
import numpy as np

from predpreygrass.non_evolutionary.discrete_space.base_environment_discrete.analysis import neighbour_relatedness as NR


def test_cheb_dist_bounded():
    xy = np.array([[0, 0], [24, 0], [1, 1], [3, 0]])
    d = NR.cheb_dist(xy)
    assert d[0, 1] == 24 and d[0, 2] == 1 and d[0, 3] == 3          # no wrap-around


def test_step_stats_hand_case():
    # two lineages, A A next to each other, B far away: focal A's neighbour is its own lineage
    tags = np.array(["A", "A", "B"])
    xy = np.array([[0, 0], [0, 1], [10, 10]])
    num, den, nf, nn = NR.step_stats(tags, NR.cheb_dist(xy), 1)
    # each A: x = 1, p = 1/2 -> num 0.5 + 0.5, den 0.5 + 0.5; B has no neighbour
    assert nf == 2 and nn == 2 and abs(num - 1.0) < 1e-12 and abs(den - 1.0) < 1e-12


def test_random_placement_gives_about_zero():
    rng = np.random.default_rng(1)
    num = den = 0.0
    for _ in range(3000):
        n = 20
        cells = rng.choice(625, n, replace=False)
        xy = np.stack([cells // 25, cells % 25], 1)
        tags = rng.integers(0, 4, n)
        a, b, _, _ = NR.step_stats(tags, NR.cheb_dist(xy), 2)
        num += a
        den += b
    assert abs(num / den) < 0.02


def test_episode_matches_every_parent():
    import glob
    ck = sorted(glob.glob(str(NR.Path(__file__).resolve().parents[1] /
                              "runs/PPO_BASE_ENVIRONMENT_SEED43_MULTISEED/*/checkpoint_000029")))[0]
    cfg = dict(NR.run_config(ck))
    cfg["max_steps"] = 200
    env = NR.PredPreyGrass(cfg)
    e = NR.episode(env, NR.load_modules(ck), 0, 50)
    assert e["predator_births"] > 0 and e["unmatched_parents"] == 0
    assert e["steps"] >= 1 and all(w["founders"] >= 1 for w in e["windows"])


def test_episode_stops_at_the_horizon():
    import glob
    ck = sorted(glob.glob(str(NR.Path(__file__).resolve().parents[1] /
                              "runs/PPO_BASE_ENVIRONMENT_SEED43_MULTISEED/*/checkpoint_000029")))[0]
    cfg = dict(NR.run_config(ck))
    cfg["max_steps"] = 100
    e = NR.episode(NR.PredPreyGrass(cfg), NR.load_modules(ck), 1, 50)
    if e["steps"] == 100:                                              # survived to the horizon
        assert [w["start"] for w in e["windows"]] == [0, 50] and all(w["length"] == 50 for w in e["windows"])
        assert e["R1"]["steps"] <= 100
