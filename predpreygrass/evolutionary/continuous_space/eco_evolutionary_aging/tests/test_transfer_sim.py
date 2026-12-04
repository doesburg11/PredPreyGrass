import numpy as np
import pytest

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.transfer_sim import (
    TransferConfig,
    fertility,
    is_descendant,
    post_fertility_survival,
    simulate,
)

SMALL = dict(steps=6000, burn_in=2000, futility_window=(2000, 4000), final_window=2000, newborn_genome_window=1000, n_genes=200, snapshot_every=500, block_size=1000)


def test_fertility_schedules():
    cfg = TransferConfig()
    a = np.array([0, 5, 300, 600, 601, 900, 1500])
    assert fertility(a, "STOP", cfg).tolist() == [0, 1, 1, 1, 0, 0, 0]
    assert fertility(a, "GRADUAL", cfg).tolist() == [0, 1, 1, 0.5, pytest.approx(299 / 600), 0, 0]
    assert fertility(a, "NONE", cfg).tolist() == [0, 1, 1, 1, 1, 1, 1]
    # GRADUAL matches STOP in summed fertility up to 900.
    ages = np.arange(0, 901)
    assert fertility(ages, "GRADUAL", cfg).sum() == pytest.approx(fertility(ages, "STOP", cfg).sum(), abs=1)


def test_is_descendant():
    anc = np.array([[3, 4, -1, -1, -1, -1], [5, 6, 3, 9, -1, -1], [7, 8, 1, 2, 10, 11]])
    assert is_descendant(anc, 3).tolist() == [True, True, False]


def test_post_fertility_survival_ignores_early_loci():
    act = np.array([100, 700, 2000])
    haz = np.array([0.5, 0.01, 0.5])
    g = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=bool)
    s = post_fertility_survival(g, act, haz)
    assert s[0] == 1.0 and s[2] == 1.0
    assert s[1] == pytest.approx(0.99 ** 800)


def test_replay_and_no_extinction():
    a = simulate(TransferConfig(arm="KIN", seed=3, **SMALL))
    b = simulate(TransferConfig(arm="KIN", seed=3, **SMALL))
    assert a["tl_final"] == b["tl_final"] and a["transfers"] == b["transfers"]
    assert a["extinct_at"] is None


def test_off_gives_nothing_and_kin_gives():
    off = simulate(TransferConfig(arm="OFF", seed=1, **SMALL))
    kin = simulate(TransferConfig(arm="KIN", seed=1, transfer_initial=1.0, transfer_mu=0.0, **SMALL))
    assert off["transfers"]["given"] == 0
    assert kin["transfers"]["given"] > 0
    assert kin["tl_final"] == 1.0  # fixed locus, no mutation


def test_nobody_outlives_lmax_or_breeds_after_stop():
    r = simulate(TransferConfig(arm="OFF", seed=2, **SMALL))
    assert r["parentage"][601:].sum() == 0  # STOP: no parentage after 600


def test_validation():
    with pytest.raises(ValueError):
        TransferConfig(arm="X").validate()


def test_lifespan_cap():
    cfg = TransferConfig(arm="OFF", seed=0, m=0.0, max_hazard=0.0, **SMALL)
    r = simulate(cfg)
    assert r["at_risk"][cfg.L_max + 1 :].sum() == 0
    assert r["deaths"][cfg.L_max] == r["at_risk"][cfg.L_max]  # everyone at L_max dies there


def _fake_pilot(desc=(30.0, 100.0), local=(10.0, 100.0)):
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.transfer_sim import TransferConfig

    cfg = TransferConfig()
    n = cfg.L_max + 2
    at_risk = np.full(n, 1000)
    at_risk[cfg.L_max :] = 0
    deaths = (at_risk * 0.002).astype(int)
    ages = np.arange(n)
    parentage = at_risk * 0.01 * fertility(ages, "STOP", cfg)
    giver = np.zeros(n)
    giver[600:700] = 1
    rec = np.zeros(n)
    rec[1:300] = 1
    return cfg, {
        "at_risk": at_risk, "deaths": deaths, "parentage": parentage,
        "giver_age_hist": giver, "recipient_age_hist": rec, "old_total": 100, "old_with_desc": 50,
        "relatedness": {"desc_num": desc[0], "desc_den": desc[1], "desc_pairs": 10, "local_num": local[0], "local_den": local[1], "local_pairs": 10},
    }


def test_screen_rejects_nonpositive_r_eff():
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_transfers import screen_values

    cfg, p = _fake_pilot(desc=(5.0, 100.0), local=(30.0, 100.0))
    res = screen_values([p], cfg)
    assert res["r_eff"] < 0 and not res["pass"]
    assert all(g["ratios"]["KIN"] == 0.0 for g in res["grid"])


def test_screen_stop_ratio_and_ordering():
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_transfers import screen_values

    cfg, p = _fake_pilot()
    res = screen_values([p], cfg)
    assert res["r_eff"] == pytest.approx((0.3 - 0.1) / 0.9)
    assert res["rho_parentage_per_fertile_step"] == pytest.approx(0.01)
    assert res["giver_own_remaining_parentage"]["KIN"] == 0.0
    for g in res["grid"]:
        # STOP givers have no own births left: ratio = 1 / (c * T), independent of B.
        assert g["ratios"]["KIN"] == pytest.approx(1 / (g["cost"] * res["mean_future_transfer_opportunities"]))
        assert g["ratios"]["KIN"] > g["ratios"]["NO_STOP"] > 0


def test_blocks_sum_to_aggregates_and_early_phase():
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_transfers import early_phase

    cfg = TransferConfig(arm="OFF", seed=4, **SMALL)
    r = simulate(cfg)
    b = r["blocks"]
    b0 = cfg.burn_in // cfg.block_size
    assert (b["at_risk"][b0:].sum(axis=0) == r["at_risk"]).all()
    assert b["old"][b0:, 1].sum() == r["old_total"]
    pilot = {f"block_{k}": v for k, v in b.items()}
    early, n, shares = early_phase(pilot, cfg)
    assert len(shares) == len(b["at_risk"])
    assert all(x >= 0.10 for x in shares[:n])
    assert n == len(shares) or shares[n] < 0.10


def test_compare_rules():
    from predpreygrass.evolutionary.continuous_space.eco_evolutionary_aging.run_transfers import MAIN_SEEDS, compare

    runs = {}
    for s in MAIN_SEEDS:
        runs[("KIN", s)] = {"extinct_at": None, "x": 0.6}
        runs[("OFF", s)] = {"extinct_at": None, "x": 0.4}
    runs[("KIN", 0)]["extinct_at"] = 5  # failed pair, excluded from the mean
    r = compare(runs, "KIN", "OFF", "x", 0.10)
    assert r["wins"] == 7 and r["mean_diff"] == pytest.approx(0.2) and r["met"]
    runs[("KIN", 1)]["x"] = 0.4  # tie -> failure
    assert not compare(runs, "KIN", "OFF", "x", 0.10)["met"]
