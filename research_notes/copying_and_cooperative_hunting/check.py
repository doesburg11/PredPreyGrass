"""Arithmetic for README.md: copying a hunting partner, with and without a free rider. No simulation of animals.

Groups of n form at random. One member is the demonstrator; each other member copies its behaviour with chance H
(n = 2 is the model of Borofsky, Feldman & Ram). Then the group hunts: with at least two cooperators it takes big prey
worth n (1 per head if everybody hunts). A cheater hunts small prey worth w and, if it is present at a kill, also
gets a portion phi times that of a hunter. Fitness = 1 + s x food. Prey are not depleted: that
helps cooperation once it is common (big prey stays plentiful) and hinders it while rare (so does small prey).
"""
import numpy as np
from math import comb


def pay(k, n, w, phi):
    """Food of a cooperator and of a cheater in a group with k cooperators."""
    unit = n / (k + phi * (n - k)) if k >= 2 else 0.0
    return unit, w + phi * unit


def binom(m, H):
    return [(j, comb(m, j) * H**j * (1 - H) ** (m - j)) for j in range(m + 1)]


def rare(kind, n, w, phi, H, stubborn=False):
    """Food per founder of a rare type, minus that of the common type. kind: 'C' among cheaters, 'S' among cooperators.
    Copies made or lost balance (one per founder on average), so only food decides. A stubborn cheater never copies; its
    converts are ordinary cheaters, which do not count as its offspring."""
    x = 0.0
    for j, p in binom(n - 1, H):  # the founder demonstrates: j others copy it
        k = 1 + j if kind == "C" else n - 1 - j
        x += p / n * pay(k, n, w, phi)[kind == "S"] * (1 if stubborn else 1 + j)
    k = 1 if kind == "C" else n - 1  # somebody else demonstrates: the founder keeps its behaviour with chance 1 - H
    x += (n - 1) / n * (1 if stubborn else 1 - H) * pay(k, n, w, phi)[kind == "S"]
    return x - (w if kind == "C" else 1.0)


def step(p, n, w, phi, H, s=0.1):
    """One generation in an infinite population; p = share of cooperators."""
    c = d = 0.0
    for k0, pk in binom(n, p):
        for demo, pd in ((1, k0 / n), (0, 1 - k0 / n)):
            if pk * pd == 0:
                continue
            others = n - k0 if demo else k0  # those who can change
            for j, pj in binom(others, H):
                k = k0 + j if demo else k0 - j
                fc, fd = pay(k, n, w, phi)
                c += pk * pd * pj * k * (1 + s * fc)
                d += pk * pd * pj * (n - k) * (1 + s * fd)
    return c / (c + d)


def threshold(f):
    """Lowest H on a grid of 0.001 from which f(H) > 0 holds up to H = 1."""
    ok = [f(h) > 1e-12 for h in np.linspace(0, 1, 1001)]
    bad = [i for i, o in enumerate(ok) if not o]
    i = bad[-1] + 1 if bad else 0
    return "never" if i > 1000 else f"{i / 1000:.2f}"


if __name__ == "__main__":
    # n = 2 gives the paper's conditions: arises if H > w, lasts if w < 1
    for w in (0.2, 0.5, 0.8):
        for H in (0.1, 0.3, 0.6, 0.9):
            assert (rare("C", 2, w, 0, H) > 0) == (H > w) and rare("S", 2, w, 0, H) < 0
    # the rare-type sums agree with the full recursion
    g, n_checked = np.random.default_rng(0), 0
    for _ in range(3000):
        n, w, phi, H = int(g.integers(2, 7)), g.uniform(0.05, 0.95), g.uniform(0, 1), g.uniform(0, 1)
        a, b = rare("C", n, w, phi, H), rare("S", n, w, phi, H)
        if abs(a) > 1e-3:
            assert (step(1e-6, n, w, phi, H) > 1e-6) == (a > 0); n_checked += 1
        if abs(b) > 1e-3:
            assert (1 - step(1 - 1e-6, n, w, phi, H) > 1e-6) == (b > 0); n_checked += 1
    print(f"checks passed ({n_checked} comparisons with the recursion)\n")
    print("Lowest copying chance H at which cooperation ... In brackets: likeness of two hunters in a group at that H.")
    print("n  w    phi | cheating pays* | spreads from rare | keeps cheaters out | keeps out cheaters who never copy")
    like = lambda h, n: "" if h == "never" else f" ({2 / n * float(h) + (1 - 2 / n) * float(h) ** 2:.2f})"  # noqa: E731
    for n in (2, 3, 4, 6):
        for w in (0.2, 0.5):
            for phi in (0, 0.1, 0.3, 0.5, 0.7, 1.0):
                if n == 2 and phi:
                    continue
                f = [threshold(g) for g in (lambda h: rare("C", n, w, phi, h), lambda h: -rare("S", n, w, phi, h),
                                            lambda h: -rare("S", n, w, phi, h, True))]
                print(f"{n}  {w:.1f}  {phi:.1f} | {'yes' if rare('S', n, w, phi, 0) > 0 else 'no':>14} | "
                      + " | ".join(f"{x + like(x, n):>17}" for x in f))
    print("* a lone cheater among cooperators eats more than a cooperator in a group of cooperators; nobody copies")
