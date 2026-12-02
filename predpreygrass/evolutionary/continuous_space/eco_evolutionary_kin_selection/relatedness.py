"""Relatedness in kin_tracking records (DESIGN.md, rung 0).

Two measures, for pairs of living predators:

- pedigree distance d: births on the path from one to the other through
  their most recent common ancestor (parent and child 1, siblings 2, first
  cousins 4); founder links count 0 births. None when no common ancestor is
  found within max_links links of either one ("unrelated" as far as the
  record shows).
- genetic relatedness r on a gene (Hamilton's r as a regression, Queller
  and Goodnight; the measure ir_sharing used): over pairs, the mean of
  (g_i - mean) (g_j - mean) / var, mean and var taken over the living
  predators of the same snapshot. Its expected value is about 0 for random
  pairs (exactly -1 / (n - 1) for all pairs of one snapshot) and 1 for
  clones. The primary gene is `neutral`: it is never expressed, so selection
  does not move it and similarity on it comes from shared descent alone.
  Snapshots whose variance is below VAR_FLOOR are left out.

Pairs are binned by torus distance (DISTANCE_EDGES) and by physics steps
since the episode started (TIME_EDGES), because founders are scattered at
random at every reset. Catch rows pair each catcher with the nearest other
predator within the help radius, as a rung-2 helping act would.
"""

import math

import numpy as np

GENES = ("a_hunter", "a_young", "a_adult", "neutral")
NEUTRAL = GENES.index("neutral")
DISTANCE_EDGES = (0.0, 64.0, 128.0, 200.0, 400.0, math.inf)
TIME_EDGES = (0, 1000, 2000, 4000, math.inf)
NEAR = 128.0  # rung-0 "near": within the rung-2 help radius
FAR = 400.0  # rung-0 "far": at least this far apart
VAR_FLOOR = 1e-12
MAX_LINKS = 256


def torus_distance(ax, ay, bx, by, width, height):
    dx = abs(ax - bx)
    dy = abs(ay - by)
    return math.hypot(min(dx, width - dx), min(dy, height - dy))


def ancestry(uid, parent, max_links=MAX_LINKS):
    """{ancestor uid: births from uid to it}, uid itself included (0)."""
    found = {uid: 0}
    births, current = 0, uid
    for _ in range(max_links):
        link = parent.get(current)
        if link is None or link[0] is None:
            break
        current, births = link[0], births + link[1]
        if current in found:
            break
        found[current] = births
    return found


def pedigree_distance(a, b, parent, max_links=MAX_LINKS, cache=None):
    """Births from a to b through their most recent common ancestor, or
    None (module docstring)."""
    if a == b:
        return 0
    cache = {} if cache is None else cache
    if a not in cache:
        cache[a] = ancestry(a, parent, max_links)
    if b not in cache:
        cache[b] = ancestry(b, parent, max_links)
    up_a, up_b = cache[a], cache[b]
    shared = up_a.keys() & up_b.keys()
    if not shared:
        return None
    return min(up_a[c] + up_b[c] for c in shared)


def _record_tables(record):
    parent = {int(u): [None if p[0] is None else int(p[0]), int(p[1])] for u, p in record["parent"].items()}
    genome = {int(u): np.asarray(g, dtype=float) for u, g in record["genome"].items()}
    return parent, genome


def pair_rows(record, max_links=MAX_LINKS):
    """One row per pair of living predators per snapshot: (physics step,
    distance, pedigree distance or None, z_i * z_j per gene (len(GENES),
    nan where the snapshot's variance is below VAR_FLOOR))."""
    parent, genome = _record_tables(record)
    cache = {}
    rows = []
    for step, alive in record["samples"]:
        if len(alive) < 2:
            continue
        uids = [int(u) for u, _, _ in alive]
        g = np.stack([genome[u] for u in uids])
        z = _standardised(g)
        for i in range(len(alive)):
            for j in range(i + 1, len(alive)):
                distance = torus_distance(alive[i][1], alive[i][2], alive[j][1], alive[j][2], record["width"], record["height"])
                rows.append((step, distance, pedigree_distance(uids[i], uids[j], parent, max_links, cache), z[i] * z[j]))
    return rows


def _standardised(g):
    mean, var = g.mean(axis=0), g.var(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (g - mean) / np.sqrt(var)
    z[:, var < VAR_FLOOR] = np.nan
    return z


def catch_rows(record, max_links=MAX_LINKS):
    """One row per catch event with a recipient: (physics step, kind,
    distance, co-catcher, n, pedigree distance or None, z_c * z_r per gene),
    z taken over the n predators of the snapshot at or just before the catch
    plus the catcher and recipient (their genomes against that population;
    all pairs of those n average exactly -1 / (n - 1)); and the number of
    catch events without a recipient. Events may carry energy fields after
    the first six (kin_tracking); they are not used here."""
    parent, genome = _record_tables(record)
    cache = {}
    samples = record["samples"]
    steps = [s for s, _ in samples]
    rows, alone = [], 0
    for step, kind, catcher, recipient, distance, co, *_ in record["catches"]:
        if recipient is None:
            alone += 1
            continue
        k = int(np.searchsorted(steps, step, side="right")) - 1
        population = [int(u) for u, _, _ in samples[max(k, 0)][1]] if samples else []
        uids = sorted(set(population) | {int(catcher), int(recipient)})
        g = np.stack([genome[u] for u in uids])
        z = dict(zip(uids, _standardised(g)))
        rows.append(
            (
                step,
                kind,
                distance,
                bool(co),
                len(uids),
                pedigree_distance(int(catcher), int(recipient), parent, max_links, cache),
                z[int(catcher)] * z[int(recipient)],
            )
        )
    return rows, alone


def _bin(value, edges):
    for k in range(len(edges) - 1):
        if edges[k] <= value < edges[k + 1]:
            return k
    return None


def _label(edges, k):
    hi = edges[k + 1]
    return f"{edges[k]:g}-{'inf' if math.isinf(hi) else f'{hi:g}'}"


def _summary(group):
    """Counts and fractions of a list of pair rows (distance at [1] or [2]
    is not used here; pedigree distance at index -2, products at -1)."""
    n = len(group)
    if not n:
        return {"pairs": 0}
    d = [row[-2] for row in group]
    products = np.stack([row[-1] for row in group])
    out = {
        "pairs": n,
        "share_parent_child": sum(x == 1 for x in d) / n,
        "share_d_le_2": sum(x is not None and x <= 2 for x in d) / n,
        "share_d_le_4": sum(x is not None and x <= 4 for x in d) / n,
        "share_any_pedigree": sum(x is not None for x in d) / n,
    }
    for k, name in enumerate(GENES):
        column = products[:, k]
        column = column[np.isfinite(column)]
        out[f"r_{name}"] = float(column.mean()) if len(column) else None
    return out


def summarise_records(records, max_links=MAX_LINKS):
    """Pair and catch summaries over episodes: by distance bin, by time bin
    for near pairs, near vs far, and catch recipients."""
    pairs = []
    catches = []
    alone = 0
    for record in records:
        pairs += pair_rows(record, max_links)
        rows, n = catch_rows(record, max_links)
        catches += rows
        alone += n
    by_distance = {}
    for k in range(len(DISTANCE_EDGES) - 1):
        by_distance[_label(DISTANCE_EDGES, k)] = _summary([r for r in pairs if _bin(r[1], DISTANCE_EDGES) == k])
    by_time_near = {}
    for k in range(len(TIME_EDGES) - 1):
        by_time_near[_label(TIME_EDGES, k)] = _summary([r for r in pairs if r[1] < NEAR and _bin(r[0], TIME_EDGES) == k])
    return {
        "episodes": len(records),
        "by_distance": by_distance,
        "near_by_time": by_time_near,
        "near": _summary([r for r in pairs if r[1] < NEAR]),
        "far": _summary([r for r in pairs if r[1] >= FAR]),
        "all": _summary(pairs),
        "catch_recipients": _summary(catches),
        "catch_recipients_cocatcher": _summary([r for r in catches if r[3]]),
        "catch_recipients_bystander": _summary([r for r in catches if not r[3]]),
        "catches_without_recipient": alone,
    }


def episode_contrasts(records, gene=NEUTRAL, max_links=MAX_LINKS):
    """Per episode: (r near, r far, near pairs, far pairs) on one gene;
    None for an r without pairs (or with a degenerate variance)."""
    out = []
    for record in records:
        near, far = [], []
        for _, distance, _, product in pair_rows(record, max_links):
            value = product[gene]
            if not np.isfinite(value):
                continue
            if distance < NEAR:
                near.append(value)
            elif distance >= FAR:
                far.append(value)
        out.append((float(np.mean(near)) if near else None, float(np.mean(far)) if far else None, len(near), len(far)))
    return out


def bootstrap_gate(records, gene=NEUTRAL, resamples=2000, seed=0, max_links=MAX_LINKS):
    """The rung-0 gate statistics (DESIGN.md) on one gene: pooled r over
    near pairs, far pairs and all pairs of the same snapshots, the excess
    r near - r all (the gate) and r near - r far, with 95% bootstrap
    intervals over episodes (episodes resampled with replacement, pairs
    pooled within a resample). r all is about -1 / (n - 1) in a snapshot of
    n predators, so the excess removes that small-population offset."""
    per = []
    for record in records:
        sums = np.zeros(6)  # near sum, n; far sum, n; all sum, n
        for _, distance, _, product in pair_rows(record, max_links):
            value = product[gene]
            if not np.isfinite(value):
                continue
            sums[4:] += (value, 1)
            if distance < NEAR:
                sums[0:2] += (value, 1)
            elif distance >= FAR:
                sums[2:4] += (value, 1)
        per.append(sums)
    per = np.array(per, dtype=float).reshape(-1, 6)

    def stats(rows):
        t = rows.sum(axis=0)
        near = t[0] / t[1] if t[1] else np.nan
        far = t[2] / t[3] if t[3] else np.nan
        every = t[4] / t[5] if t[5] else np.nan
        return near, far, every, near - every, near - far

    point = stats(per)
    rng = np.random.default_rng(seed)
    draws = np.array([stats(per[rng.integers(0, len(per), len(per))]) for _ in range(resamples)]) if len(per) else np.empty((0, 5))

    def value(x):
        return float(x) if np.isfinite(x) else None

    def interval(column):
        values = draws[:, column]
        values = values[np.isfinite(values)]
        return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))] if len(values) else None

    names = ("r_near", "r_far", "r_all", "r_near_minus_all", "r_near_minus_far")
    out = {
        "gene": GENES[gene],
        "episodes": len(per),
        "near_pairs": int(per[:, 1].sum()),
        "far_pairs": int(per[:, 3].sum()),
        "all_pairs": int(per[:, 5].sum()),
    }
    for k, name in enumerate(names):
        out[name] = value(point[k])
        out[name + "_ci"] = interval(k)
    return out


def gate_verdict(gate, min_excess=0.1):
    """go when the 95% interval of the excess r near - r all lies at or above
    min_excess: then Hamilton's rule, r b > c, can hold among near pairs for
    a helping act with b / c at most 1 / min_excess (10) (DESIGN.md, rung 0
    gate). r far and r near - r far are reported only: with few families,
    far pairs come out negative, which inflates that difference."""
    ci = gate["r_near_minus_all_ci"]
    excess = gate["r_near_minus_all"]
    if ci is None or excess is None:
        return {"verdict": "no data", "needed_benefit_cost_ratio": None, "min_excess": min_excess}
    return {
        "verdict": "go" if ci[0] >= min_excess else "stop",
        "needed_benefit_cost_ratio": 1.0 / excess if excess > 0 else math.inf,
        "min_excess": min_excess,
    }


def catch_gate(records, gene=NEUTRAL, resamples=2000, seed=0, max_links=MAX_LINKS):
    """Rung 1's relatedness (DESIGN.md): the excess r of actual catch
    recipients to their catchers, z_c z_r + 1 / (n - 1) per event (the
    product against the all-pairs mean of the same n predators), pooled over
    events, with a 95% bootstrap interval over episodes (as bootstrap_gate)."""
    per = []
    for record in records:
        total, count = 0.0, 0
        for row in catch_rows(record, max_links)[0]:
            n, value = row[4], row[-1][gene]
            if n >= 2 and np.isfinite(value):
                total += value + 1.0 / (n - 1)
                count += 1
        per.append((total, count))
    per = np.array(per, dtype=float).reshape(-1, 2)

    def stat(rows):
        t = rows.sum(axis=0)
        return t[0] / t[1] if t[1] else np.nan

    point = stat(per)
    rng = np.random.default_rng(seed)
    draws = np.array([stat(per[rng.integers(0, len(per), len(per))]) for _ in range(resamples)]) if len(per) else np.empty(0)
    draws = draws[np.isfinite(draws)]
    return {
        "gene": GENES[gene],
        "episodes": len(per),
        "events": int(per[:, 1].sum()) if len(per) else 0,
        "r_catch_excess": float(point) if np.isfinite(point) else None,
        "r_catch_excess_ci": [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))] if len(draws) else None,
    }
