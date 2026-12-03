"""relatedness: pedigree distances, r on synthetic records, the gate."""

import math

import numpy as np

from predpreygrass.evolutionary.continuous_space.eco_evolutionary_kin_selection import relatedness as rel


def tree():
    # 0 and 1 founders; 2, 3 children of 0; 4 child of 2; 5 child of 3;
    # 6 a next-episode founder copying 4.
    return {0: [None, 0], 1: [None, 0], 2: [0, 1], 3: [0, 1], 4: [2, 1], 5: [3, 1], 6: [4, 0]}


def test_pedigree_distances():
    p = tree()
    assert rel.pedigree_distance(2, 2, p) == 0
    assert rel.pedigree_distance(0, 2, p) == 1
    assert rel.pedigree_distance(2, 3, p) == 2
    assert rel.pedigree_distance(4, 5, p) == 4
    assert rel.pedigree_distance(4, 6, p) == 0  # a founder copy
    assert rel.pedigree_distance(6, 5, p) == 4
    assert rel.pedigree_distance(1, 4, p) is None
    assert rel.pedigree_distance(4, 5, p, max_links=1) is None


def test_torus_distance_wraps():
    assert rel.torus_distance(5, 5, 795, 5, 800, 800) == 10
    assert math.isclose(rel.torus_distance(0, 0, 3, 4, 800, 800), 5)


def record(families, spread, n_steps=5, seed=0, width=800):
    """Families of clones (same genome) placed within `spread` of a family
    centre; centres far apart."""
    rng = np.random.default_rng(seed)
    parent, genome, samples = {}, {}, []
    uid = 0
    members = []
    for f in range(families):
        g = rng.normal(0, 1, 4)
        root = uid
        for k in range(4):
            parent[str(uid)] = [None if k == 0 else root, 0 if k == 0 else 1]
            genome[str(uid)] = g.tolist()
            members.append((uid, f))
            uid += 1
    for t in range(n_steps):
        alive = []
        for u, f in members:
            cx, cy = (f * 200) % width, (f * 200 // width) * 200
            alive.append([u, (cx + rng.uniform(-spread, spread)) % width, (cy + rng.uniform(-spread, spread)) % width])
        samples.append([t * 80, alive])
    return {"width": width, "height": width, "parent": parent, "genome": genome, "samples": samples, "catches": []}


def test_clustered_clone_families_are_related_near_only():
    r = record(families=10, spread=20)
    s = rel.summarise_records([r])
    assert s["near"]["r_neutral"] > 0.9
    assert s["near"]["share_d_le_2"] == 1.0
    assert s["far"]["r_neutral"] < 0.1  # cross-family pairs: negative with few families
    gate = rel.bootstrap_gate([r, record(10, 20, seed=1)], resamples=200)
    assert gate["r_near"] > 0.9 and gate["r_near_minus_all_ci"][0] > 0.5
    assert gate["r_all"] < 0.2
    assert rel.gate_verdict(gate)["verdict"] == "go"


def test_mixed_population_gives_stop():
    # Everyone at random positions: near pairs no more related than far.
    records = []
    for seed in range(6):
        r = record(families=10, spread=0, seed=seed)
        rng = np.random.default_rng(seed + 100)
        for _, alive in r["samples"]:
            for row in alive:
                row[1], row[2] = rng.uniform(0, 800), rng.uniform(0, 800)
        records.append(r)
    gate = rel.bootstrap_gate(records, resamples=200)
    assert abs(gate["r_near_minus_all"]) < 0.3 and gate["r_near_minus_all_ci"][0] < 0.1
    assert rel.gate_verdict(gate)["verdict"] == "stop"


def test_catch_rows():
    r = record(families=3, spread=10)
    r["catches"] = [[85, "adult", 0, 1, 12.0, True], [90, "fawn", 0, 4, 100.0, False], [95, "fawn", 5, None, None, False]]
    rows, alone = rel.catch_rows(r)
    assert alone == 1 and len(rows) == 2
    assert rows[0][5] == 1 and rows[1][5] is None
    assert rows[0][6][rel.NEUTRAL] > 0  # clones: positive product
    assert rows[0][4] == 12  # the snapshot's 12 predators


def test_catch_gate_excess():
    # Recipients always the catcher's clone: excess about 1 + 1 / (n - 1);
    # recipients from other families: excess about 0 on average.
    kin, other = [], []
    for seed in range(5):
        a = record(families=6, spread=10, seed=seed)
        a["catches"] = [[85, "fawn", 4 * f, 4 * f + 1, 5.0, False] for f in range(6)]
        kin.append(a)
        b = record(families=6, spread=10, seed=seed)
        b["catches"] = [[85, "fawn", 4 * f, 4 * ((f + 1) % 6), 5.0, False] for f in range(6)]
        other.append(b)
    g = rel.catch_gate(kin, resamples=200)
    assert g["events"] == 30 and g["r_catch_excess"] > 1.0
    assert abs(rel.catch_gate(other, resamples=200)["r_catch_excess"]) < 0.4


def reference_pairs(r):
    """A plain loop over pairs, the way relatedness computed them before it
    was vectorised."""
    parent = {int(u): [None if p[0] is None else int(p[0]), int(p[1])] for u, p in r["parent"].items()}
    genome = {int(u): np.asarray(g, dtype=float) for u, g in r["genome"].items()}
    rows = []
    for step, alive in r["samples"]:
        if len(alive) < 2:
            continue
        uids = [int(u) for u, _, _ in alive]
        g = np.stack([genome[u] for u in uids])
        z = (g - g.mean(axis=0)) / np.sqrt(g.var(axis=0))
        for i in range(len(alive)):
            for j in range(i + 1, len(alive)):
                distance = rel.torus_distance(alive[i][1], alive[i][2], alive[j][1], alive[j][2], r["width"], r["height"])
                rows.append((step, distance, rel.pedigree_distance(uids[i], uids[j], parent), z[i] * z[j]))
    return rows


def test_vectorised_pairs_match_the_reference_loop():
    r = record(families=7, spread=150, seed=3)
    # Some samples wrap the torus edge, and one snapshot has a single hunter.
    r["samples"][1][1][0][1] = 799.0
    r["samples"][1][1][1][1] = 1.0
    r["samples"].append([480, r["samples"][0][1][:1]])
    fast = rel.pair_rows(r)
    slow = reference_pairs(r)
    assert len(fast) == len(slow)
    for (t1, x1, d1, z1), (t2, x2, d2, z2) in zip(fast, slow):
        assert t1 == t2 and d1 == d2
        assert abs(x1 - x2) < 1e-9
        assert np.allclose(z1, z2, rtol=0, atol=1e-12)


def test_analyse_with_workers_equals_one_process():
    records = [record(families=5, spread=40, seed=s) for s in range(4)]
    one = rel.analyse(records, workers=1, resamples=100)
    two = rel.analyse(records, workers=2, resamples=100)
    assert one == two
