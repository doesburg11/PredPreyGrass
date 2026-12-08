"""The mixed-family screen's measure and verdict (analysis/give_mixed.py)."""

import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.family_reward_continuous.analysis.give_mixed import (
    gain,
    share,
    summary,
    verdict,
)


def row(seed, alive, births=(0, 0, 0), starved=(0, 0, 0), coexist=True):
    return {
        "seed": seed,
        "marked": seed % 3,
        "physics_steps": 100,
        "coexist": coexist,
        "alive": list(alive),
        "births": list(births),
        "starved": list(starved),
        "energy_given": 0.0,
    }


def test_share():
    assert share(row(0, (2, 1, 1))) == pytest.approx(0.5)
    assert share(row(1, (2, 1, 1))) == pytest.approx(0.25)
    assert share(row(2, (2, 2, 0))) == 0.0
    # Registered: no predator left counts as one in three.
    assert share(row(0, (0, 0, 0))) == pytest.approx(1 / 3)


def test_summary():
    rows = [row(0, (4, 1, 1), births=(6, 2, 4), starved=(1, 3, 5)), row(1, (0, 0, 2), births=(1, 3, 5), coexist=False)]
    result = summary(rows)
    assert result["marked_share"] == pytest.approx((4 / 6 + 0) / 2)
    assert result["marked_extinct"] == 1 and result["coexist"] == 1 and result["predators_extinct"] == 0
    assert result["alive_marked"] == pytest.approx(2.0) and result["alive_per_other_family"] == pytest.approx(1.0)
    assert result["births_marked"] == pytest.approx(4.5) and result["births_per_other_family"] == pytest.approx(3.0)
    assert result["starved_marked"] == pytest.approx(0.5) and result["starved_per_other_family"] == pytest.approx(2.0)


def test_gain_is_paired_by_seed():
    reference = [row(seed, (1, 1, 1)) for seed in range(30)]
    # The marked family has 2 of 4 at the end in every episode: +50%.
    rows = [row(seed, [2 if f == seed % 3 else 1 for f in range(3)]) for seed in range(30)]
    result = gain(reference, rows, np.random.default_rng(0))
    assert result["gain"] == pytest.approx(0.5) and result["low"] == pytest.approx(0.5) and result["high"] == pytest.approx(0.5)
    # The same noisy shares in both arms: paired, so no difference at all.
    noisy = [row(seed, (seed % 5, 1, 2)) for seed in range(30)]
    result = gain(noisy, noisy, np.random.default_rng(0))
    assert result["gain"] == pytest.approx(0.0) and result["low"] == pytest.approx(0.0) and result["high"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        gain(reference, rows[1:] + rows[:1], np.random.default_rng(0))
    extinct = [row(seed, [0 if f == seed % 3 else 1 for f in range(3)]) for seed in range(6)]
    assert gain(extinct, rows[:6], np.random.default_rng(0)) == {"gain": None, "low": 0.0, "high": 0.0}


def test_verdict():
    def report(result, coexist):
        return {"never": {"coexist": 300, "episodes": 400}, "rule": {"coexist": coexist, "share": result}}

    met = {"gain": 0.12, "low": 0.01, "high": 0.2}
    assert verdict(report(met, 260), "rule") == {"H1_share": True, "H2_coexistence": True, "passed": True}
    assert verdict(report(met, 259), "rule")["H2_coexistence"] is False
    assert verdict(report({"gain": 0.09, "low": 0.01, "high": 0.2}, 300), "rule")["passed"] is False
    assert verdict(report({"gain": 0.12, "low": -0.01, "high": 0.2}, 300), "rule")["H1_share"] is False
    assert verdict(report({"gain": None, "low": 0.0, "high": 0.0}, 300), "rule")["H1_share"] is False
