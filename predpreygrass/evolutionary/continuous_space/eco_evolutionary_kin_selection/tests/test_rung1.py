"""rung1: the theory screen's checks on synthetic records."""

import math

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection import rung1
from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection.tests.test_relatedness import record


def records(recipient_offset, recipient_energy=5.0, gain=3.0, share=3.0, alone=0, n=6):
    out = []
    for seed in range(n):
        r = record(families=6, spread=10, seed=seed)
        r["energy_max"] = 24.0
        r["catches"] = [
            [
                85,
                "fawn",
                4 * f,
                4 * ((f + recipient_offset) % 6) + (1 if recipient_offset == 0 else 0),
                5.0,
                False,
                8.0,
                share,
                gain,
                recipient_energy,
            ]
            for f in range(6)
        ]
        r["catches"] += [[85, "fawn", 1, None, None, False, 8.0, share, gain, None]] * alone
        out.append(r)
    return out


def test_kin_recipients_pass():
    result = rung1.screen(records(0), resamples=200)
    assert result["verdict"] == "pass", result["checks"]
    assert result["k_star"] < 1.0  # clones: r about 1.2


def test_unrelated_recipients_stop():
    result = rung1.screen(records(1), resamples=200)
    assert result["verdict"] == "stop"
    assert not result["checks"]["F1_transfer_not_food"]


def test_rare_recipients_stop():
    result = rung1.screen(records(0, alone=30), resamples=200)
    assert result["recipient_share"] < 0.25 and not result["checks"]["F0_act_happens"]


def test_full_recipients_stop():
    result = rung1.screen(records(0, recipient_energy=24.0), resamples=200)
    assert not result["checks"]["F3_benefit_not_capped"]


def test_small_gains_stop():
    result = rung1.screen(records(0, gain=0.01, share=0.01), resamples=200)
    # Clones: k_run a little above 1, so the act creates a little energy,
    # more than a 0.01 gain.
    assert math.isfinite(result["k_run"]) and result["k_run"] > 1.0
    assert result["energy_created_per_act"] > 0.01
    assert not result["checks"]["F2_ecology_kept"]


def test_capped_gains_are_reported():
    result = rung1.screen(records(0, gain=1.0, share=3.0), resamples=200)
    assert result["capped_share"] == 1.0 and result["median_energy_lost_to_cap"] == 2.0
