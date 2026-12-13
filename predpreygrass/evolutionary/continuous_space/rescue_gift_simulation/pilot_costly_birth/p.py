# ruff: noqa: E702, E731, E402, E741
import numpy as np
from concurrent.futures import ProcessPoolExecutor
import cbworld as w

R = [w.Rule(4, 5, 17), w.Rule(4, 5, 19), w.Rule(2, 3, 19)]


def f(a):
    i, g, b = a
    r = np.random.default_rng([900300, i, g, b])
    d = lambda: int(r.integers(2**32 - 1))
    st = w.new(d())
    w.run(st, 40000, 2240, d(), R[i], bool(g))
    return (i, g, w.run(st, 500000, 2240, d(), R[i], bool(g)))


if __name__ == "__main__":
    T = [(0, 0, b) for b in range(16)] + [(i, 1, b) for i in range(3) for b in range(16)]
    with ProcessPoolExecutor(4) as p:
        o = list(p.map(f, T))

    def s(i, g):
        x = [q for a, b, q in o if a == i and b == g]
        N = np.array([q["people"] / 500000 for q in x])
        t = lambda k: sum(q[k] for q in x)
        return (
            N,
            t("people") / t("deaths"),
            t("wasted") / t("eaten"),
            t("births") / t("steps"),
            t("gifts") / t("births"),
            t("rich") / t("people"),
            t("due") / t("at_risk"),
        )

    n = s(0, 0)
    ov = w.BIRTH_COST - 5
    print(
        "birth cost",
        w.BIRTH_COST,
        "none: N %.2f life %.0f waste %.4f births/step %.5f rich %.3f; share of food lost in births %.3f"
        % (n[0].mean(), n[1], n[2], n[3], n[5], ov * n[3] / (w.FOOD * w.GAINS.mean())),
    )
    for i in range(3):
        a = s(i, 1)
        g = a[0].mean() / n[0].mean() - 1
        se = (a[0].var(ddof=1) / 16 + n[0].var(ddof=1) / 16) ** 0.5 / n[0].mean()
        print(
            "  ",
            tuple(R[i]),
            "N %+.2f%% (se %.2f)" % (100 * g, 100 * se),
            "life %+.1f%%" % (100 * (a[1] / n[1] - 1)),
            "waste %.4f" % a[2],
            "gifts/birth %.2f" % a[4],
        )
