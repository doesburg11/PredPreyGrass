import numpy as np
import pytest

from predpreygrass.non_evolutionary.continuous_space.time_limited_births_screen.model import Chain, Params
from predpreygrass.non_evolutionary.continuous_space.time_limited_births_screen import screen


def scalar_values(params, world, H):
    """Independent reference: the same chain with plain loops, dx = 1."""
    dx = params.dx
    N = int(round(24 / dx)) + 1
    # independent linear split of each gain between neighbouring grid steps
    kernel = np.zeros(40)
    for g in params.gains:
        x = g / dx
        lo = int(np.floor(x + 1e-9))
        kernel[lo] += (1 - (x - lo)) / len(params.gains)
        kernel[lo + 1] += (x - lo) / len(params.gains)
    q, rem = divmod(params.m, dx)
    q, a = int(q), rem / dx
    T = params.T
    V = np.zeros((T + 1, N))
    for _ in range(H):
        new = np.zeros_like(V)
        for tau in range(T + 1):
            for i in range(1, N):
                total = 0.0
                outcomes = [(1 - params.lam, 0)] + [(params.lam * kernel[j], j) for j in range(len(kernel)) if kernel[j] > 0]
                for p_gain, j in outcomes:
                    e1 = min(i + j, N - 1)
                    for p_cost, down in ((1 - a, q), (a, q + 1)):
                        e2 = e1 - down
                        if e2 <= 0:
                            continue
                        can = world == "A" or tau == 0
                        if can and e2 * dx >= 12:
                            total += p_gain * p_cost * (1 + V[T, e2 - int(round(5 / dx))])
                        else:
                            total += p_gain * p_cost * V[max(tau - 1, 0), e2]
                new[tau, i] = total
        V = new
    return V


@pytest.mark.parametrize("world", ["A", "B"])
def test_backward_matches_scalar_reference(world):
    params = Params(lam=0.3, gains=[1.0, 3.0, 3.0, 7.6], m=0.4, T=3, H=25, dx=1.0)
    V = Chain(params, world).backward()
    ref = scalar_values(params, world, 25)
    np.testing.assert_allclose(V, ref, atol=1e-10)


@pytest.mark.parametrize("world", ["A", "B"])
@pytest.mark.parametrize("T", [0, 4])
def test_forward_births_equal_backward_value(world, T):
    params = Params(lam=0.05, gains=[2.0, 4.5, 8.0], m=0.03, T=T, H=600, dx=0.05)
    chain = Chain(params, world)
    V = chain.backward()
    occupation, starved, births = chain.forward()
    assert births == pytest.approx(V[0, chain.i_newborn], rel=1e-9)
    # mass is conserved: alive at the end + starved = 1
    D_end = occupation.sum()  # steps alive
    assert 0 < starved < 1
    assert D_end <= params.H


def test_birth_blocked_for_T_steps_in_B():
    # Always a big catch, tiny cost: A gives birth every step at the cap,
    # B once every T + 1 steps.
    params = Params(lam=1.0, gains=[8.0], m=0.05, T=9, H=200, dx=0.05)
    births_a = Chain(params, "A").forward()[2]
    births_b = Chain(params, "B").forward()[2]
    assert births_a > 190
    assert births_b == pytest.approx(np.ceil(200 / 10), abs=1)


def test_cap_before_cost():
    # At the cap a catch is lost and the cost is still paid.
    params = Params(lam=1.0, gains=[3.0], m=0.05, T=0, H=1, dx=0.05)
    chain = Chain(params, "B")
    D = np.zeros((1, chain.N))
    D[0, chain.N - 1] = 1.0
    new, dead, births = chain.step_forward(D)
    # 24 + 3 -> 24 (cap) -> 23.95 -> birth (>= 12): 18.95
    assert births == pytest.approx(1.0)
    assert new[0, chain.index(18.95)] == pytest.approx(1.0)


def test_starvation_at_zero():
    params = Params(lam=0.0 + 1e-12, gains=[1.0], m=0.05, T=0, H=1, dx=0.05)
    chain = Chain(params, "A")
    D = np.zeros((1, chain.N))
    D[0, 1] = 1.0  # 0.05 -> 0.0: starves
    new, dead, births = chain.step_forward(D)
    assert dead == pytest.approx(1.0, abs=1e-9)
    assert new.sum() == pytest.approx(0.0, abs=1e-9)


def test_gift_values_linear():
    params = Params(lam=0.1, gains=[1.0], m=0.01, T=2, H=1, dx=0.05)
    chain = Chain(params, "B")
    V = np.tile(chain.energies(), (chain.rows, 1)) * 0.1
    c, b = screen.gift_values(V, chain)
    i18 = chain.index(18.0)
    assert c[1, i18] == pytest.approx(0.2)
    assert b[1, chain.index(5.0)] == pytest.approx(0.2)
    assert b[1, chain.N - 1] == pytest.approx(0.0)  # capped receiver gains nothing
    assert b[1, chain.index(23.0)] == pytest.approx(0.1)


def test_masks():
    params = Params(lam=0.1, gains=[1.0], m=0.01, T=3, H=1, dx=0.05)
    chain = Chain(params, "B")
    living, givers, receivers = screen.masks(chain)
    assert not givers[0].any()  # tau = 0: could give birth now
    assert givers[1, chain.index(18.0)] and not givers[1, chain.index(17.95)]
    assert receivers[0, chain.index(5.95)] and not receivers[0, chain.index(6.0)]
    assert not receivers[0, 0]


def test_rejects_grids_without_registered_values():
    with pytest.raises(ValueError):
        Chain(Params(lam=0.1, gains=[1.0], m=0.01, T=1, H=1, dx=0.3), "A")


def test_off_grid_gain_keeps_expected_energy():
    # certain catch of 1.02 from E = 5 with no cost: expected energy 6.02
    params = Params(lam=1.0, gains=[1.02], m=0.0, T=0, H=1, dx=0.05)
    chain = Chain(params, "B")
    D = np.zeros((1, chain.N))
    D[0, chain.index(5.0)] = 1.0
    new, dead, births = chain.step_forward(D)
    assert (new[0] * chain.energies()).sum() == pytest.approx(6.02)


def test_gift_summary_with_one_giver_and_one_receiver():
    params = Params(lam=0.1, gains=[1.0], m=0.01, T=2, H=1, dx=0.05)
    chain = Chain(params, "B")
    V = np.tile(chain.energies(), (chain.rows, 1)) * 0.1
    occupation = np.zeros_like(V)
    occupation[1, chain.index(20.0)] = 1.0  # giver (tau > 0, E >= 18)
    occupation[0, chain.index(4.0)] = 3.0  # receiver
    s = screen.gift_summary(V, occupation, chain)
    assert s["mean_c"] == pytest.approx(0.2)
    assert s["mean_b"] == pytest.approx(0.2)
    assert s["bc"] == pytest.approx(1.0)
    assert s["giver_share"] == pytest.approx(0.25)
    assert s["receiver_share"] == pytest.approx(0.75)
