import json

import numpy as np
import pytest

from . import analysis
from .simulation import run
from .trained_ks01 import POLICIES, STEPS, analyse, chance_of_success, compact, seeds_of, sign_flip_p


def test_compact_keeps_the_episode_only():
    full, short = run(7, 150, selection=True), run(7, 150, selection=True, continue_after_end=False)
    assert compact(full) == compact(short)
    c, end = compact(full), full["episode_end"]
    assert c["final_frequency"] == full["rows"][end]["allele_frequency"]
    assert c["at_end"]["births"] == full["rows"][end]["births"]
    assert len(c["every_10"]) == end // 10 + 1
    # prey gone in the last row: the frequency before that is used
    last = dict(full["rows"][end], allele_frequency=None)
    assert compact(dict(full, rows=full["rows"][:end] + [last]))["final_frequency"] == full["rows"][end - 1]["allele_frequency"]


def test_sign_flip_close_to_the_exact_test():
    d = np.random.default_rng(1).normal(0.4, 1, 14)
    assert sign_flip_p(d) == pytest.approx(analysis.sign_flip_p(d), abs=0.005)


def fake(values, n=40):
    """values(policy index, seed index) -> (control, treatment) final frequency"""
    template = compact(run(7, 20, continue_after_end=False))
    return [dict(template, training_seed=k, seed=s, treatment=arm, steps=STEPS, final_frequency=values(i, j)[arm])
            for i, k in enumerate(POLICIES) for j, s in enumerate(seeds_of(k)[:n]) for arm in (False, True)]


def test_verdicts():
    strong = fake(lambda i, j: (j % 2, 1))  # allele 1 always wins against half of the time
    res = analyse(strong)
    assert res["verdict"] == "met" and res["difference"]["mean"] == 0.5 and res["policies_positive"] == 5
    assert res["arms"]["treatment"]["only_allele_1_left"] == 200 and res["arms"]["control"]["only_allele_0_left"] == 100
    assert analyse(fake(lambda i, j: (j % 2, 0)))["verdict"] == "not met"  # wrong direction
    assert analyse(fake(lambda i, j: (j % 2, (j // 2) % 2)))["verdict"] == "not met"  # no difference
    assert analyse(fake(lambda i, j: (j % 2, 1 if i < 3 else j % 2)))["verdict"] == "not met"  # 3 policies only
    assert analyse([dict(r, prey_ids_exhausted=True) for r in strong])["verdict"] == "invalid"
    for other in (strong[:-2], [dict(r, steps=10) for r in strong], [dict(r, seed=r["seed"] + 1) for r in strong]):
        assert analyse(other)["verdict"] == "not the registered design"
    for broken in (strong[1:], strong + strong[:2]):
        with pytest.raises(ValueError):
            analyse(broken)
    json.dumps(analyse(strong))


def test_stopped_halfway():
    half = fake(lambda i, j: (j % 2, (j // 2) % 2), n=20)
    assert analyse(half, stopped=True)["verdict"] == "not met (stopped halfway)"
    assert analyse(half)["verdict"] == "not the registered design"
    assert analyse([dict(r, prey_ids_exhausted=True) for r in half], stopped=True)["verdict"] == "invalid"


def test_seeds_are_not_shared():
    used = [s for k in POLICIES for s in seeds_of(k)]
    assert sorted(used) == list(range(100, 300))


def test_chance_of_success():
    def d(up, down, zero):
        return {k: [1] * up + [-1] * down + [0] * zero for k in POLICIES}
    assert chance_of_success(d(10, 1, 9)) > 0.99
    assert chance_of_success(d(5, 5, 10)) < 0.1
    assert chance_of_success(d(1, 10, 9)) == 0
    # few differences, but all one way: a small mean does not by itself stop the run
    assert chance_of_success(d(1, 0, 19)) > 0.5
