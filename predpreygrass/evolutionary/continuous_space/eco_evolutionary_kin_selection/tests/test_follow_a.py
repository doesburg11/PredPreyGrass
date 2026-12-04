"""follow_a: the family-label screen on synthetic records."""

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection import follow_a
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.tests.test_relatedness import record


def records(clones=True, linked=True, gain=3.0, n=6):
    """Six families of four (a root and three children). Clones share a
    genome; otherwise each hunter draws its own. Unlinked: no parents."""
    out = []
    for seed in range(n):
        r = record(families=6, spread=10, seed=seed)
        rng = np.random.default_rng(100 + seed)
        if not clones:
            r["genome"] = {u: rng.normal(0, 1, 4).tolist() for u in r["genome"]}
        if not linked:
            r["parent"] = {u: [None, 0] for u in r["parent"]}
        r["catches"] = [[85, "fawn", 4 * f + 1, None, None, False, 8.0, gain, gain, None] for f in range(6)]
        out.append(r)
    return out


def test_family_classes():
    rows = follow_a.episode_events(records()[0])
    assert len(rows) == 6
    has, members, gain, excess = rows[0]
    # The catcher is a child: one parent (d 1) and two siblings (d 2).
    assert has and members == 3 and gain == 3.0
    assert excess["d1"] is not None and excess["d2"] is not None and excess["d_le_4"] is not None


def test_clone_families_pass():
    result = follow_a.screen(records(), resamples=200)
    assert result["verdict"] == "pass", result["checks"]
    assert result["family_share"] == 1.0 and result["k_star"] < 1.0


def test_unrelated_families_stop():
    result = follow_a.screen(records(clones=False), resamples=200)
    assert result["verdict"] == "stop"
    assert not result["checks"]["F1_transfer_not_food"]


def test_no_families_stop():
    result = follow_a.screen(records(linked=False), resamples=200)
    assert result["family_share"] == 0.0 and not result["checks"]["F0_act_happens"]
    assert result["relatedness"]["d_le_4"]["r_family"] is None


def test_small_gains_stop():
    result = follow_a.screen(records(gain=0.01), resamples=200)
    assert result["k_run"] > 1.0 and not result["checks"]["F2_ecology_kept"]
