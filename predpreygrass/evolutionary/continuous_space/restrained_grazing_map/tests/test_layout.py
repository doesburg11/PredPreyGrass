"""Layout map: worlds, seeds, measures, candidate rule and verdict rules."""

import json

import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.restrained_grazing_map import layout as m


def test_worlds_share_grass_and_size():
    for w in m.LAYOUTS:
        own, big, even = (m.config(w[:3] + (g,)) for g in ("own", "big", "even"))
        assert own.width == big.width == even.width and own.grass_count == big.grass_count == even.grass_count == 120
        assert own.cluster_count * w[0] == 120 and big.cluster_count == 4 and not even.clustered
        assert np.isclose(own.width / np.sqrt(own.cluster_count), w[1])


def test_seeds_unique():
    a = [m.a_seed(w, k, b) for w in m.WORLDS for k in range(9) for b in range(m.A_BURNINS)]
    b = [m.b_seed(c, x, y) for c in range(3) for x in range(len(m.B_ARMS)) for y in range(60)]
    for s in (a, b, [m.stream(x) for x in a], [m.stream(x) for x in b]):
        assert min(np.diff(sorted(s))) >= 1_000 > m.T_TRIALS
    assert len(set(map(m.stream, a + b))) == len(a) + len(b)


def test_neutral_switch_changes_nothing():
    r = m.lifetime((5, 180, False, "own"), 0.55, 0.55, 900_500, 4)
    assert r["alive"] and all(t["sw_births"] == t["cf_births"] and t["sw_mates"] == t["cf_mates"] for t in r["trials"])


def test_runs_of_each_kind(monkeypatch):
    monkeypatch.setattr(m, "T_TRIALS", 2)
    monkeypatch.setattr(m, "M_STEPS", 4_000)
    w = (5, 180, False, "own")
    r = m.evolve(w, 0.6, 40_000, 900_600)
    assert not r["extinct"] and 0 < r["z"] < 1 and len(r["series"]) == 4
    r = m.introductions(w, 0.55, 0.2, 900_700)
    assert r["burnin_alive"] and all(t["outcome"] in ("fixed", "lost", "unresolved", "extinct") for t in r["trials"])
    assert m.maintain(w, 0.2, 900_800)["pop_long"] > 0


def _life(sd, rel, harm, n, alive=True, cens=0):
    t = {
        "mates": 3,
        "sw_births": 10 + sd,
        "cf_births": 10,
        "sw_mates": 10 + sd - rel,
        "sw_breeders": 10 + sd,
        "cf_breeders": 10,
        "sw_mates_breeders": 10 + sd - rel,
        "sw_cens": False,
        "cf_cens": False,
        "sw_mates_cens": 0,
        "cf_mates_cens": 0,
        "sw_kids_cens": cens,
        "cf_kids_cens": 0,
    }
    t["cf_mates"] = t["cf_mates_breeders"] = t["sw_mates"] - harm
    return [{"alive": alive, "n": 100, "trials": [t] * 3 if alive else []}] * n


def _evo(z, n, extinct=False):
    return [{"extinct": extinct, "z": None if extinct else z, "pop": 100, "time_restrained": 1.0, "low": 0.1}] * n


YES, NO = (1, 1, -1), (-1, -1, 0)


def _map(good, big=0.3, even=0.3, small=False):
    out = []
    for task in m.map_tasks():
        kind, w, i, b = task
        hit = w in good
        if kind == "evolve":
            r = _evo({"own": 0.55 if hit else 0.3, "big": big, "even": even}[w[3]], 1)[0]
        elif kind == "alone":
            r = {"pop": (100 if i == 0 or small else 40) + b % 2}
        else:
            r = _life(*(YES if hit and i == 1 else NO), 1)[0]
        out.append({"kind": kind, "world": list(w), "i": i, "b": b, "r": r})
    return m.judge_map(json.loads(json.dumps(out)))


def test_candidate_rule():
    good = [m.LAYOUTS[i] for i in (3, 7, 20, 30)]
    v = _map(good)
    assert v["n_both"] == v["n_candidates"] == 4 and [tuple(c["world"]) for c in v["candidates"]] == good[:3]
    assert {c["control"] for c in v["candidates"]} == {"big"}
    assert {c["control"] for c in _map(good, big=0.6)["candidates"]} == {"even"}
    assert _map(good, big=0.6, even=0.6)["candidates"] == []
    assert _map([])["n_kept"] == 0
    assert _map(good, small=True)["n_dilemma"] == 0  # over-grazers alone as numerous: no collective loss


def _tr(rate, oc="lost"):
    n = round(rate * 6000)
    f = [n // 60 + (b < n % 60) for b in range(60)]
    return [
        {
            "burnin_alive": True,
            "resident_n": 100,
            "trials": [{"outcome": "fixed" if i < x else oc, "steps": 5, "reached_half": False} for i in range(100)],
        }
        for x in f
    ]


def _m(d):
    return [{"extinct": False, "d_long": d, "d_end": d, "pop_long": 100, "R_end": 50, "U_end": 50}] * 20


def _confirm(**o):
    res = []
    for a in m.B_ARMS:
        h = a[0]
        r = (
            o[a]
            if a in o
            else _evo(0.3 if a == "E_control" else 0.55, 20)
            if h == "E"
            else _tr(0.01)
            if h == "N"
            else _tr(0.3 if a == "R" else 0.01)
            if h == "R"
            else [{"pop": 100 if a == "P_res" else 40}] * 40
            if h == "P"
            else _tr(0.0)
            if h == "D"
            else _tr(0.5)
            if h == "C"
            else _m(0.05)
            if h == "M"
            else _life(*(NO if a == "L_rare" else YES), 40)
        )
        res += [{"cand": 0, "arm": a, "b": b, "r": x} for b, x in enumerate(r)]
    v = m.judge_confirm([{"world": [5, 180, False, "own"], "control": "big"}], json.loads(json.dumps(res)))
    return v["layouts"]["k5_s180_near"], v


def test_confirm_verdicts():
    r, v = _confirm()
    assert r["level2"] == "MET" and v["level2_with_dilemma"] and v["level1_with_dilemma"]
    r, v = _confirm(**{f"L_{u}": _life(*NO, 40) for u in m.B_INVADERS})
    assert r["level2"] == "MET" and not v["level2_with_dilemma"]  # nothing to gain by over-grazing: easy case
    r, v = _confirm(**{"D_0.4": _tr(0.5), "M_0.4": _m(0.9)})
    assert r["invaders"]["0.4"]["reading"] == "TAKES OVER" and r["level2"] == "NOT MET"
    assert _confirm(E_high=_evo(0.55, 14) + _evo(0.3, 6))[0]["level2"] == "NOT MET"
    assert _confirm(E_control=_evo(0.55, 20))[0]["level2"] == "NOT MET"
    r, v = _confirm(L_rare=_life(*YES, 40))
    assert v["level2_with_dilemma"] and not v["level1_with_dilemma"]
    r, v = _confirm(E_low=_evo(0.3, 20))
    assert v["level2_with_dilemma"] and not v["level1_with_dilemma"]
    r, v = _confirm(R=_tr(0.01))  # a single restrainer does no better than a neutral label
    assert v["level2_with_dilemma"] and not v["level1_with_dilemma"]
    r, v = _confirm(**{f"P_{u}": [{"pop": 120}] * 40 for u in m.B_INVADERS})
    assert r["tempting"] == [] and not v["level2_with_dilemma"]
    r, v = _confirm(**{"C_0.3": _tr(0.0)})  # every tempting over-grazer must invade the control
    assert not v["level2_with_dilemma"]


@pytest.mark.parametrize(
    "bad",
    [
        {"N": _tr(0.3)},
        {"D_0.2": _tr(0.0, "unresolved")},
        {"E_high": _evo(0, 6, True) + _evo(0.55, 14)},
        {"L_0.1": _life(*YES, 40, cens=1)},
        {"D_0.1": _tr(0.0, "extinct")},
        {"C_0.1": _tr(0.0, "unresolved")},
        {"M_0.1": [{**_m(0.1)[0], "extinct": True}] * 6 + _m(0.05)[:14]},
    ],
)
def test_confirm_validity(bad):
    assert _confirm(**bad)[0]["level2"] == "INVALID"


def test_level1_needs_its_own_valid_arms():
    r, v = _confirm(L_rare=_life(*NO, 40, cens=1))
    assert r["level2"] == "MET" and not r["valid_level1"] and not v["level1_with_dilemma"]


def test_bars_shrink_with_layouts():
    assert _confirm()[0]["bar"] == 0.01 / 5
    u = [[float(x)] for x in range(40)]
    assert m.boot(u, 0.05 / 15)[1] < m.boot(u, 0.05 / 5)[1] < m.boot(u)[1]
