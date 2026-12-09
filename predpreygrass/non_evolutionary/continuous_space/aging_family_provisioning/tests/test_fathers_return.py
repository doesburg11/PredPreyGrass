import math

import pytest

from predpreygrass.non_evolutionary.continuous_space.aging_family_provisioning.analysis import fathers_return as fr


def test_band_of_starts_beyond_the_hand_over_range():
    assert fr.band_of(100.0) is None
    assert fr.band_of(100.1) == "100_to_200"
    assert fr.band_of(200.0) == "100_to_200"
    assert fr.band_of(400.1) == "over_400"


def test_toward_is_one_straight_at_full_speed_and_negative_away():
    assert fr.toward((300.0, 0.0), (40.0, 0.0), 8, 5.0) == pytest.approx(1.0)
    assert fr.toward((300.0, 0.0), (-20.0, 0.0), 8, 5.0) == pytest.approx(-0.5)
    assert fr.toward((0.0, 300.0), (40.0, 0.0), 8, 5.0) == pytest.approx(0.0)
    assert fr.toward((3.0, 4.0), (3.0, 4.0), 1, 5.0) == pytest.approx(1.0)


def row(seed, cells):
    full = {f"{band}|{group}": [0, 0.0, 0.0] for band, _, _ in fr.BANDS for group in fr.GROUPS}
    full.update(cells)
    return {"seed": seed, "cells": full, "male_decisions_with_target": 10, "loaded_decisions": 4}


def test_pooled_weights_bands_by_loaded_decisions():
    rows = [
        row(0, {"100_to_200|loaded": [3, 1.5, 0.0], "100_to_200|unloaded": [10, 1.0, 0.0]}),
        row(1, {"200_to_400|loaded": [1, 0.9, 0.0], "200_to_400|unloaded": [2, 0.2, 0.0],
                "over_400|loaded": [5, 5.0, 0.0]}),  # no unloaded there: left out
    ]
    cells, difference, loaded, left_out = fr.pooled(rows)
    assert cells["100_to_200|loaded"]["father_toward"] == pytest.approx(0.5)
    assert cells["over_400|unloaded"]["father_toward"] is None
    assert difference == pytest.approx((3 * (0.5 - 0.1) + 1 * (0.9 - 0.1)) / 4)
    assert loaded == pytest.approx((1.5 + 0.9 + 5.0) / 9)  # all loaded decisions
    assert left_out == 5


def rows_for_report(loaded_sum, unloaded_sum):
    return [row(seed, {"100_to_200|loaded": [10, loaded_sum, 0.0], "100_to_200|unloaded": [10, unloaded_sum, 0.0]}) for seed in fr.SEEDS]


def test_reading_needs_approach_and_more_than_unloaded():
    away = fr.report(rows_for_report(-2.0, -8.0), rows_for_report(0.0, 0.0))
    assert away["more_than_unloaded_fathers"] and not away["loaded_fathers_approach_her"]
    assert not away["loaded_fathers_head_for_the_mother"]
    same = fr.report(rows_for_report(5.0, 5.0), rows_for_report(0.0, 0.0))
    assert same["loaded_fathers_approach_her"] and not same["loaded_fathers_head_for_the_mother"]
    both = fr.report(rows_for_report(5.0, 1.0), rows_for_report(0.0, 0.0))
    assert both["loaded_fathers_head_for_the_mother"]


def test_report_without_a_comparable_band_is_not_shown():
    rows = [row(seed, {"100_to_200|loaded": [10, 5.0, 0.0]}) for seed in fr.SEEDS]
    result = fr.report(rows, rows)
    assert result["treatment"]["loaded_minus_unloaded_ci95"] is None
    assert not result["loaded_fathers_head_for_the_mother"]


def test_report_refuses_other_seeds():
    rows = [row(seed, {}) for seed in range(3)]
    with pytest.raises(ValueError):
        fr.report(rows, rows)
    assert not math.isnan(fr.toward((1.0, 0.0), (0.0, 0.0), 8, 5.0))
