"""Unregistered, after the verdict: when do the dips come? No giving, new seeds."""

from concurrent.futures import ProcessPoolExecutor
import numpy as np
from predpreygrass.evolutionary.discrete_space.direct_reciprocity_two_foods import world as w

S = [(0.95, 1.0, 800), (0.95, 2.0, 1200), (0.95, 4.0, 1200)]


def f(a):
    g, near, s = a
    p = w.Par(alert=g[0], arrive=g[1], fruits=g[2], local=near)
    st = w.new(900000 + s, p)
    o = w.run(st, 40000, 910000 + s, p, blocks=80)["out"]
    return a, o[:, 12], o[:, 0] / 500, o[:, 6] / 500


if __name__ == "__main__":
    with ProcessPoolExecutor(20) as e:
        R = list(e.map(f, [(g, n, s) for g in S for n in (True, False) for s in range(10)]))
    for g in S:
        for n in (True, False):
            v = [x for x in R if x[0][0] == g and x[0][1] == n]
            m = np.array([x[1] for x in v])
            N = np.array([x[2] for x in v])
            print(
                g,
                "near" if n else "random",
                "lowest per 4000 steps, median of 10 runs:",
                np.median(m.reshape(10, 10, 8).min(2), 0).astype(int),
                "runs<50:",
                (m.reshape(10, 10, 8).min(2) < 50).sum(0),
                "block mean range %d-%d" % (N[:, 8:].min(), N[:, 8:].max()),
            )
            print("   run 0 mean per 500 steps:", N[0, 8:40].astype(int))
