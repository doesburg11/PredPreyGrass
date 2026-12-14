import itertools

import numpy as np
import pytest

from .analysis import analyse, bootstrap_ci, holm, sign_flip_p, sign_test_p, summary
from .simulation import _job


def test_sign_flip_matches_enumeration():
    d = [0.3, -0.1, 0.2, 0.5, 0.0]
    sums = [abs(sum(s * x for s, x in zip(signs, d))) for signs in itertools.product([1, -1], repeat=5)]
    assert sign_flip_p(d) == np.mean([s >= abs(sum(d)) - 1e-9 for s in sums])
    assert sign_flip_p([1.0] * 20) == 2 / 2**20
    assert sign_flip_p([]) is None


def test_holm_and_ci():
    assert holm([0.04, 0.01]) == [0.04, 0.02]
    assert holm([0.03, 0.04]) == [0.06, 0.06]
    assert holm([None, 0.03]) == [None, 0.06]  # the family stays two tests
    assert sign_test_p([1, 2, 3, 0, 4, 5]) == 2 / 2**5
    assert sign_test_p([1, -1]) == 1.0 and sign_test_p([0]) is None
    lo, hi = bootstrap_ci([1.0, 2.0, 3.0, 4.0])
    assert 1 <= lo < 2.5 < hi <= 4


@pytest.fixture(scope="module")
def runs():
    return [_job((e, s, c, 60)) for e in ("KS-01", "KS-02") for s in (900, 901) for c in (False, True)]


def test_summary_agrees_with_the_rows(runs):
    for r in runs:
        for t in (0, 30, 60):
            x = summary(r, t)
            exposure = [sum(row["prey"] * (row["allele_frequency"] if g else 1 - row["allele_frequency"])
                            for row in r["rows"][:t]) for g in (0, 1)]
            for g in (0, 1):
                if t and exposure[g]:
                    births = r["rows"][t]["births_by_allele"][g]
                    assert x[f"births_per_100_allele{g}"] == pytest.approx(100 * births / exposure[g])
        assert summary(r, 61) is None


def test_analyse(runs):
    ks01, ks02 = ([r for r in runs if r["experiment"] == e] for e in ("KS-01", "KS-02"))
    # both experiments share one and the same control
    for a, b in zip(ks01, ks02):
        if not a["treatment"]:
            assert a["rows"] == b["rows"]
    res = analyse(ks01, 60)
    x = [r["rows"][60]["allele_frequency"] for r in ks01]
    assert res["primary"]["final_step"]["differences"] == [x[1] - x[0], x[3] - x[2]]
    assert analyse(ks02, 60)["primary"]["episode_end"]["measure"] == "local_relatedness"
    with pytest.raises(AssertionError):
        analyse(ks01[:3], 60)


def copies(runs, n, **changes):
    """n seed pairs made from the first pair."""
    return [dict(r, seed=s, **changes) for s in range(n) for r in runs[:2]]


def test_validity_rules(runs):
    ks01 = [r for r in runs if r["experiment"] == "KS-01"]

    def result(rs, readout="final_step"):
        return analyse(rs, 60)["primary"][readout]

    assert result(copies(ks01, 14))["verdict"] == "invalid"
    assert result(copies(ks01, 15))["verdict"] != "invalid"
    q = result(copies(ks01, 15, prey_ids_exhausted=True))
    assert q["verdict"] == "invalid" and q["p"] is None
    # all prey gone before the last step: undefined and invalid, no crash, and no effect on the other readout
    res = analyse([dict(r, rows=r["rows"][: r["episode_end"] + 1]) for r in copies(ks01, 15)], 1000)
    assert res["primary"]["final_step"]["n_pairs"] == 0
    assert res["primary"]["final_step"]["verdict"] == "invalid"
    assert res["primary"]["episode_end"]["verdict"] != "invalid"


def test_verdict_needs_the_predicted_sign(runs):
    pair = [r for r in runs if r["experiment"] == "KS-01"][:2]

    def fake(control, treatment):
        values = {False: control, True: treatment}
        return [dict(r, seed=s, rows=[dict(x, allele_frequency=values[r["treatment"]]) for x in r["rows"]])
                for s in range(15) for r in pair]

    assert analyse(fake(0.4, 0.6), 60)["primary"]["final_step"]["verdict"] == "met"
    assert analyse(fake(0.6, 0.4), 60)["primary"]["final_step"]["verdict"] == "not met"
