"""Partial decay of carried food: is a gift of meat worth clearly more than it costs, in births? (README.md, section 9)

    .conda/bin/python research_notes/forager_nonlinear_food_value/partial_decay.py

A calculation on one forager's energy, not a simulation of a population and not a registered test.
Unit of energy: one day of upkeep. PPG's birth rule in these units: a birth at 12, the newborn gets 5, death at 0, body holds 24.
Each day: catch a carcass of P with chance q -> (gift) -> eat at most A of the carried food -> pay 1 -> death or birth
-> carried food keeps a share rho = 0.5 ** (1 / half-life). q is set so that a newborn has exactly one birth in its life
(a population that neither grows nor shrinks); expected own births is then also the long-run (reproductive) value.

Gift rule: whoever carries at least A + keep + G gives G = 2 to somebody who carries nothing. One meeting per day.
b, c: extra / lost expected births of receiver / giver, averaged over who meets whom.

BARS, fixed before the first run (2026-12-16):
  1 worth:   b/c >= 3, nobody else giving and everybody giving
  2 costly:  b/c <= 20 and c >= 0.01 births, in both
  3 common:  eligible givers and receivers each >= 5% of forager-days, in both
  4 repaid:  between two lasting partners who both give, R*b >= 1.5*(1+F)*c, with R later gifts received and F later gifts
             given, counted from the moment of a gift until one of the two dies
  5 more food: the same number of carcasses feeds >= 5% more foragers when everybody gives
PASS: one value of keep meets all five at two neighbouring half-lives, for two neighbouring values of P or of A, both without
other deaths and with a 1% daily chance of death. Births as today decide; a wait of 10 days between births is reported beside it.

ADDED AFTER THE FIRST RESULT, reported, not part of the bars: lifetime births of a cheater among givers (never gives; or gives
only when it keeps 10 more than the rule asks) and of a lone giver among non-givers (1 = no advantage); the share of gifts that
cost the giver next to nothing; repayment when partners separate with a daily chance of 2, 5, 10 or 20%.
ADDED AFTER A CODEX REVIEW: bar 4 counts gifts, not births, and is drawn at random (20,000 pairs), so also "net": the giver's births if
both go on giving as long as they live, minus its births if it refuses now and neither gives again; and the map with finer units of
food and with a higher cap on carried food. Everything except partners() is exact for the model.
"""
import gzip
import itertools
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

BIRTH, NEW, BODY, G = 12, 5, 24, 2
PS, AS, HALF, KEEP = (5, 10, 20, 40), (2, 4, 8), (0.25, 0.5, 1, 2, 4, 8, 16, 32, np.inf), (0, 2, 5, 10)


class Forager:
    """States (x body 1..24, y carried 0..Y, t days until the next birth is allowed), in u units per day of upkeep.

    Carried food is capped at cap * P + G and rounded at random to whole units (right on average); both are varied."""

    def __init__(s, P, A, half, wait=0, mu=0.0, keep=0, u=1, cap=2):
        s.P, s.A, s.wait, s.mu, s.keep, s.u = P * u, A * u, wait, mu, keep * u, u
        s.birth_at, s.newborn, s.body, s.G = BIRTH * u, NEW * u, BODY * u, G * u
        P, A, keep = s.P, s.A, s.keep
        s.rho = 1.0 if np.isinf(half) else 0.5 ** (1 / half)
        s.Y = cap * P + s.G
        s.shape = (s.body, s.Y + 1, wait + 1)
        s.n = int(np.prod(s.shape))
        x, y, t = np.indices(s.shape)
        s.x, s.y, s.t = x.ravel() + 1, y.ravel(), t.ravel()
        s.new = s.idx(s.newborn, 0, 0)
        # the day after catch and gift: eat, pay, die or breed, decay
        e = np.minimum(np.minimum(A, s.y), s.body - s.x)
        x1, y1 = s.x + e - u, (s.y - e) * s.rho
        s.birth = ((x1 >= s.birth_at) & (s.t == 0)).astype(float)
        x1 = x1 - s.newborn * s.birth.astype(int)
        t1 = np.where(s.birth > 0, wait, np.maximum(s.t - 1, 0))
        lo = np.floor(y1 + 1e-12).astype(int)
        w = np.clip(y1 - lo, 0, 1)
        live = (x1 > 0) * (1 - mu)
        r = np.arange(s.n)
        xc = np.maximum(x1, 1)
        s.D = (sp.csr_matrix((live * (1 - w), (r, s.idx(xc, lo, t1))), (s.n, s.n))
               + sp.csr_matrix((live * w, (r, s.idx(xc, np.minimum(lo + 1, s.Y), t1))), (s.n, s.n)))
        s.C = sp.csr_matrix((np.ones(s.n), (r, s.idx(s.x, np.minimum(s.y + P, s.Y), s.t))), (s.n, s.n))
        s.I = sp.identity(s.n, format="csr")
        s.giver, s.taker = s.y >= A + keep + s.G, s.y < u               # empty hands: less than a day's food
        s.less = np.where(s.giver, s.idx(s.x, np.maximum(s.y - s.G, 0), s.t), r)
        s.more = np.where(s.taker, s.idx(s.x, np.minimum(s.y + s.G, s.Y), s.t), r)
        s.S = sp.csr_matrix((np.ones(s.n), (r, np.where(s.giver, s.less, s.more))), (s.n, s.n))

    def idx(s, x, y, t):
        return ((np.asarray(x) - 1) * s.shape[1] + y) * s.shape[2] + t

    def solve(s, q, p=0.0, r=0.0):
        """p: chance a giver meets a taker; r: chance a taker meets a giver. Births from each state; days spent there."""
        K = (1 - q) * s.I + q * s.C                                     # morning -> after the catch
        m = np.where(s.giver, p, np.where(s.taker, r, 0.0))
        M = sp.diags(m) @ s.S + sp.diags(1 - m) @ s.I                   # -> after the gift
        T = (K @ M @ s.D).tocsc()
        lu = splu(sp.csc_matrix(sp.identity(s.n)) - T)
        v = lu.solve(np.asarray(K @ (M @ s.birth)))                     # births still to come, morning
        e0 = np.zeros(s.n); e0[s.new] = 1
        d = lu.solve(e0, trans="T")                                     # expected mornings spent in each state
        return v, d, K, M

    def balance(s, p=0.0, r=0.0):
        lo, hi = 0.0, 0.3 / s.P                                         # upward from scarcity: at plenty nobody dies (singular)
        while s.solve(hi, p, r)[0][s.new] < 1:
            lo, hi = hi, hi * 1.3
            if hi > 0.95:
                return None
        for _ in range(40):
            mid = (lo + hi) / 2
            with np.errstate(all="ignore"):
                R0 = s.solve(mid, p, r)[0][s.new]
            lo, hi = (mid, hi) if R0 < 1 else (lo, mid)
        return (lo + hi) / 2

    def gift(s, everybody):
        p = r = 0.0
        for _ in range(60 if everybody else 1):
            q = s.balance(p, r)
            if q is None:
                return None
            v, d, K, M = s.solve(q, p, r)
            D = K.T @ d; D = D / D.sum()                                # where foragers are after the catch
            assert D.min() > -1e-9, D.min()                             # rounding only
            D = np.maximum(D, 0)
            g, k = D[s.giver].sum(), D[s.taker].sum()
            if not everybody or (abs(k - p) < 1e-5 and abs(g - r) < 1e-5):
                break
            p, r = (p + k) / 2, (r + g) / 2
        after = s.birth + s.D @ v                                       # value after catch and gift
        out = dict(q=q, givers=g, takers=k, life=d.sum(), settled=bool(not everybody or (abs(k - p) < 1e-3 and abs(g - r) < 1e-3)))
        if g > 0 and k > 0:
            out["c"] = float((D * (after - after[s.less]))[s.giver].sum() / g)
            out["b"] = float((D * (after[s.more] - after))[s.taker].sum() / k)
            cost = (after - after[s.less])[s.giver]; w = D[s.giver] / g; gain = out["b"]
            out["classes"] = [float(w[cost < gain / 20].sum()), float(w[(cost >= gain / 20) & (cost <= gain / 3)].sum()),
                              float(w[cost > gain / 3].sum())]          # next to free / costly and worth >= 3x / worth less than 3x
        out["eaten"] = float((D @ (M @ np.minimum(np.minimum(s.A, s.y), s.body - s.x))) / (q * s.P))
        s.D0, s.after = D, after
        return out

    def partners(s, q, rng, n=20000, days=20000, sep=0.0):
        """Two lasting partners who both follow the gift rule: later gifts received and given after a gift; first return."""
        def draw(mask):
            w = np.where(mask, s.D0, 0); i = rng.choice(s.n, n, p=w / w.sum()); return s.x[i].copy(), s.y[i].copy(), s.t[i].copy()
        X, Y, T = (np.stack(z) for z in zip(draw(s.giver), draw(s.taker)))
        stop = s.after[s.idx(X[0], Y[0], T[0])]                         # births if it refuses now and nobody gives ever after
        Y[0] -= s.G; Y[1] += s.G
        births, a_lives = np.zeros(n), np.ones(n, bool)
        R, F, done = np.zeros(n), np.zeros(n), np.zeros(n, bool)
        alive = np.ones(n, bool)
        for day in range(days):
            if day:
                Y = np.minimum(Y + s.P * (rng.random(Y.shape) < q), s.Y)
                can, need = Y >= s.A + s.keep + s.G, Y < s.u
                ab, ba = can[0] & need[1] & alive, can[1] & need[0] & alive
                F += ab; R += ba
                Y = Y + np.stack([ba.astype(int) - ab, ab.astype(int) - ba]) * s.G
            e = np.minimum(np.minimum(s.A, Y), s.body - X)
            X = X + e - s.u; z = (Y - e) * s.rho
            B = (X >= s.birth_at) & (T == 0)
            births += B[0] & a_lives
            X = np.maximum(X - s.newborn * B, -s.body); T = np.where(B, s.wait, np.maximum(T - 1, 0))
            Y = np.floor(z + rng.random(z.shape)).astype(int)
            lives = (X > 0) & (rng.random(X.shape) >= s.mu)
            a_lives &= lives[0]
            alive &= lives.all(0) & (rng.random(n) >= sep)
            if not a_lives.any():
                break
        net = births - stop                                             # giving on as long as both live, against stopping now
        return dict(R=R.mean(), F=F.mean(), w=(R > 0).mean(), cut=a_lives.mean(), net=net.mean(), net_se=net.std() / n ** 0.5)


def cell(a):
    P, A, half, wait, mu, keep, u, cap = a
    s = Forager(P, A, half, wait, mu, keep, u, cap)
    row = dict(P=P, A=A, half=half if np.isfinite(half) else "inf", wait=wait, mu=mu, keep=keep, u=u, cap=cap)
    none = s.gift(False)
    if none is None or "c" not in none:
        return dict(row, note="no giver or not viable")
    D_none, after_none = s.D0, s.after
    row["pair"] = s.partners(none["q"], np.random.default_rng(1))
    every = s.gift(True)
    if every is None or "c" not in every:
        return dict(row, none=none, note="no giver or not viable when all give")
    row.update(none=none, every=every, feeds=none["q"] / every["q"] - 1)
    life = lambda f, q, p, r: float(f.solve(q, p, r)[0][f.new])
    mild = Forager(P, A, half, wait, mu, keep + 10, u, cap)
    row["never"] = life(s, every["q"], 0.0, every["givers"])
    row["mild"] = life(mild, every["q"], every["takers"], every["givers"])
    row["lone"] = life(s, none["q"], none["takers"], 0.0)
    b, c, pr = none["b"], none["c"], row["pair"]
    ratio = [e["b"] / max(e["c"], 1e-12) for e in (none, every)]
    row["ratio"], row["repay"] = ratio, pr["R"] * b / max((1 + pr["F"]) * c, 1e-12)
    row["sep"] = {}
    for h in (0.02, 0.05, 0.1, 0.2):
        s.D0, s.after = D_none, after_none
        z = s.partners(none["q"], np.random.default_rng(2), sep=h)
        row["sep"][h] = dict(repay=z["R"] * b / max((1 + z["F"]) * c, 1e-12), net=z["net"], net_se=z["net_se"])
    row["bars"] = [min(ratio) >= 3, max(ratio) <= 20 and min(none["c"], every["c"]) >= 0.01,
                   min(none["givers"], none["takers"], every["givers"], every["takers"]) >= 0.05,
                   row["repay"] >= 1.5, row["feeds"] >= 0.05]
    row["ok"] = all(row["bars"])
    return row


def check():
    """Nothing spoils and no limit on eating that binds: a unit of energy must be worth the same to everybody (b/c = 1)."""
    s = Forager(5, 24, np.inf); s.giver = s.y >= G; s.less = np.where(s.giver, s.idx(s.x, np.maximum(s.y - G, 0), 0), np.arange(s.n))
    g = s.gift(False)
    print(f"check, nothing spoils: b/c = {g['b'] / g['c']:.3f} (1 expected); a unit is worth {g['b'] / G:.3f} births (1/5 expected)")


if __name__ == "__main__":
    check()
    out = Path(__file__).with_name("partial_decay_results.json.gz")
    tidy = lambda o: ({k: tidy(v) for k, v in o.items()} if isinstance(o, dict) else [tidy(v) for v in o] if isinstance(o, list)
                      else bool(o) if isinstance(o, np.bool_) else round(float(o), 5) if isinstance(o, (float, np.floating)) else o)
    H = [str(h) if np.isfinite(h) else "inf" for h in HALF]
    versions = {"main": (0, 1, 2), "finer units (half a day)": (0, 2, 2), "carries up to 4 carcasses": (0, 1, 4)}
    if "--wait" in sys.argv:
        versions["wait of 10 days"] = (10, 1, 2)
    rows = []
    for name, (wait, u, cap) in versions.items():
        todo = list(itertools.product(PS, AS, HALF, (wait,), (0.0, 0.01), KEEP, (u,), (cap,)))
        with Pool(28) as pool:
            got = pool.map(cell, todo, chunksize=1)
        rows += [dict(tidy(r), version=name) for r in got]
        out.write_bytes(gzip.compress(json.dumps(rows, separators=(",", ":")).encode(), mtime=0))
        good = [r for r in got if r.get("ok")]
        ok = {(r["P"], r["A"], str(r["half"]), r["mu"], r["keep"]) for r in good}
        both = {(P, A, i, k) for P in PS for A in AS for k in KEEP for i, h in enumerate(H) if all((P, A, h, m, k) in ok for m in (0.0, 0.01))}
        pair = {z for z in both if (*z[:2], z[2] + 1, z[3]) in both}
        win = [z for z in pair if any(n in pair for n in [(b, *z[1:]) for a, b in zip(PS, PS[1:]) if a == z[0]]
                                      + [(z[0], b, *z[2:]) for a, b in zip(AS, AS[1:]) if a == z[1]])]
        pays = lambda f: sum(f(r)["net"] > 2 * f(r)["net_se"] for r in good)
        print(f"{name}: {len(good)} of {len(todo)} cells meet all bars (without / with other deaths: "
              f"{sum(k[3] == 0 for k in ok)} / {sum(k[3] > 0 for k in ok)}); {'PASS' if win else 'NOT PASSED'}; "
              f"keeping up the exchange beats stopping, in births: {pays(lambda r: r['pair'])}, separating 2/5/10/20% a day: "
              + "/".join(str(pays(lambda r: r["sep"][h])) for h in (0.02, 0.05, 0.1, 0.2)), flush=True)
