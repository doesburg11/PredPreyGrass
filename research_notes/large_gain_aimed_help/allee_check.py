"""Paper check of the Allee effect in the team hunt (section 10 of README.md). No simulation.

Hunt: m predators present at a large prey. Without choice, a team of n is drawn at random from them. With choice by
standing (perfect information, the best case), workers form a team of the workers present (up to n) and turn shirkers
away; shirkers' teams catch nothing (P(0) = 0). Success depends on the number of workers k in the team:
P(k) = k^a / (k^a + h^a). The catch V (in units of the cost of effort, c = 1) is divided equally among the team.
Payoffs are per hunt; small food caught alone is the same for both types and cancels.

A rare worker (population share -> 0) meets other workers only through relatives: each other predator present is a
worker with probability r. A rare worker's competitor is a shirker of the same background, whose relatives are shirkers.

Criteria (fixed before computing, README.md section 10):
  D  dilemma with the protection off: in a full team of workers, one more shirker does better than one more worker,
     V/n * (P(n) - P(n-1)) < 1.
  G  gain: a team of workers earns each member at least the cost of effort net, P(n) V / n - 1 >= 1.
  A  arises with choice: a rare worker earns more from the hunt than a rare shirker, at relatedness r.
  C  the control loses: without choice, at the same r, a rare worker does not earn more than a rare shirker.
A setting "allows arising" at r if D, G, A and C all hold.
"""
import itertools
import json
import math
import sys
from pathlib import Path


def P(k, a, h):
    return 0.0 if k <= 0 else k**a / (k**a + h**a)


def binom(nn, p):
    return [math.comb(nn, j) * p**j * (1 - p) ** (nn - j) for j in range(nn + 1)]


def worker_choice(n, m, a, h, V, p):
    """Worker, choice on: one team per hunt, of at most n of the workers present (itself + K of the m-1 others).
    If more than n workers are present, the team is drawn at random among them; a worker left out pays no cost and
    gets nothing (inclusion probability n / (1 + K))."""
    tot = 0.0
    for K, w in enumerate(binom(m - 1, p)):
        k = min(1 + K, n)
        tot += w * min(1.0, n / (1 + K)) * (P(k, a, h) * V / k - 1.0)
    return tot


def worker_random(n, a, h, V, p):
    """Rare worker, no choice: team of n, the n-1 others are workers with probability p."""
    return sum(w * P(1 + K, a, h) * V / n for K, w in enumerate(binom(n - 1, p))) - 1.0


def shirker_payoff():
    # The comparison is between two rare mutants in an all-shirker background: a worker, whose relatives are workers
    # with probability r, and a shirker, whose relatives are shirkers and whose unrelated companions are shirkers
    # (worker share -> 0). The shirker's team therefore has no workers: P(0) = 0, with or without choice.
    return 0.0


XGRID = [i / 1000 for i in range(1001)]


def allee_threshold(n, m, a, h, V):
    """Scan of worker share x (r = 0, choice on; shirkers are turned away and get 0 from large prey). Returns the
    smallest x at which a worker gains, and whether it gains at every x above it (no second crossing)."""
    pos = [worker_choice(n, m, a, h, V, x) > 0 for x in XGRID]
    if not any(pos):
        return None, None
    i = pos.index(True)
    return XGRID[i], all(pos[i:])


NS = [2, 3, 4, 5, 6, 8]
HS = [0.5, 1, 2, 3, 4]
AS = [1, 2, 4]
VS = [3, 5, 10, 20, 40]
MS = ["n", "2n"]
RS = [0.0, 0.1, 0.2, 0.3]


def run():
    rows = []
    for n, h, a, V, mm in itertools.product(NS, HS, AS, VS, MS):
        m = n if mm == "n" else 2 * n
        D = V / n * (P(n, a, h) - P(n - 1, a, h)) < 1.0
        G = P(n, a, h) * V / n - 1.0 >= 1.0
        row = dict(n=n, h=h, a=a, V=V, m=m, P1=P(1, a, h), D=D, G=G,
                   by_r={})
        row["allee_x"], row["allee_stays"] = allee_threshold(n, m, a, h, V)
        for r in RS:
            A = worker_choice(n, m, a, h, V, r) - shirker_payoff() > 0
            C = worker_random(n, a, h, V, r) - shirker_payoff() <= 0
            row["by_r"][str(r)] = dict(A=A, C=C, ok=D and G and A and C)
        rows.append(row)
    return rows


def selfcheck():
    # Hand cases: n = 1 team share equals the whole catch; binomial weights sum to 1.
    assert abs(sum(binom(5, 0.3)) - 1) < 1e-12
    assert abs(worker_choice(4, 8, 1, 1, 10, 0.0) - (P(1, 1, 1) * 10 - 1)) < 1e-12  # alone: P(1) V - 1
    assert abs(worker_random(4, 1, 1, 10, 0.0) - (P(1, 1, 1) * 10 / 4 - 1)) < 1e-12  # shares with 3 shirkers
    assert abs(worker_choice(4, 8, 2, 2, 10, 1.0) - 0.5 * (P(4, 2, 2) * 10 / 4 - 1)) < 1e-12  # 8 workers, team of 4
    assert abs(worker_choice(4, 4, 2, 2, 10, 1.0) - (P(4, 2, 2) * 10 / 4 - 1)) < 1e-12  # 4 workers, all in the team


if __name__ == "__main__":
    selfcheck()
    rows = run()
    out = Path(__file__).with_name("allee_check.json")
    out.write_text(json.dumps(rows, indent=0))
    tot = len(rows)
    dg = [x for x in rows if x["D"] and x["G"]]
    print(f"settings {tot}; dilemma and gain (D and G) {len(dg)}")
    for r in RS:
        k = str(r)
        A = sum(x["by_r"][k]["A"] for x in dg)
        AC = sum(x["by_r"][k]["ok"] for x in dg)
        Cn = sum(x["by_r"][k]["C"] for x in dg)
        print(f"r={r}: of D&G, arises with choice {A}, control loses {Cn}, all four {AC}")
    # Among D&G settings at r = 0, what lone success P(1) V do the passing ones need?
    ok0 = [x for x in dg if x["by_r"]["0.0"]["ok"]]
    if ok0:
        print("r=0 passing: P(1)*V range", min(x["P1"] * x["V"] for x in ok0), max(x["P1"] * x["V"] for x in ok0),
              "P(1) range", round(min(x["P1"] for x in ok0), 3), round(max(x["P1"] for x in ok0), 3))
    # Settings where a lone predator is nearly hopeless (P(1) < 0.1): the 'only a team can catch' case
    team_only = [x for x in dg if x["P1"] < 0.1]
    print(f"D&G with P(1) < 0.1 ('only teams'): {len(team_only)}")
    for r in RS:
        k = str(r)
        print(f"  r={r}: all four {sum(x['by_r'][k]['ok'] for x in team_only)}, "
              f"arises with choice {sum(x['by_r'][k]['A'] for x in team_only)}, "
              f"control also arises {sum(not x['by_r'][k]['C'] for x in team_only)}")
    xs = sorted(x["allee_x"] for x in team_only if x["allee_x"] is not None)
    if xs:
        print(f"  Allee threshold x* (r=0, choice on): median {xs[len(xs)//2]:.3f}, min {xs[0]:.3f}, max {xs[-1]:.3f}")
    lose = [x for x in dg if x["P1"] * x["V"] <= 1]
    print(f"D&G where a lone worker loses (P(1) V <= 1): {len(lose)}")
    for r in RS:
        k = str(r)
        print(f"  r={r}: all four {sum(x['by_r'][k]['ok'] for x in lose)}, "
              f"control also arises {sum(not x['by_r'][k]['C'] for x in lose)}")
    xl = sorted(x["allee_x"] for x in lose if x["allee_x"] is not None)
    print(f"  x* there: {len(xl)} with a threshold, min {xl[0]:.3f}, median {xl[len(xl)//2]:.3f}, max {xl[-1]:.3f}; "
          f"second crossing in {sum(1 for x in lose if x['allee_stays'] is False)}")
    print(f"window 1 < P(1) V <= n matches 'all four' at r=0 in "
          f"{sum(x['by_r']['0.0']['ok'] == (1 < x['P1'] * x['V'] <= x['n']) for x in dg)} of {len(dg)}")
    sys.exit(0)
