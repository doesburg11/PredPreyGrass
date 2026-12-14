import json

import numpy as np
import pytest
import torch

from . import fast_world as f
from . import predator_runs as q
from . import predators as p
from .test_fast_world import RUNS

need = pytest.mark.skipif(not RUNS.exists(), reason="trained policies are not in git")


def test_relatedness():
    w = f.FastWorld(1, scale=2)
    n = w.counts()[0]
    w.a[2, :n], w.a[3, :n] = np.arange(n) * 2 % 48, np.arange(n) * 2 // 48 * 10  # a row, 2 apart
    w.a[5, :n] = np.arange(n) // 2
    r, pairs = p.relatedness(w)
    lin, xy = w.get("lineage"), np.stack([w.get("x"), w.get("y")], 1)
    i, j = np.triu_indices(n, 1)
    near, eq = np.abs(xy[i] - xy[j]).max(1) <= 2, lin[i] == lin[j]
    assert pairs == near.sum() > 10 and r == pytest.approx((eq[near].mean() - eq.mean()) / (1 - eq.mean()))


def tiny(value):
    return [torch.full((2, 3), value), torch.full((1,), value)]


def test_genomes_come_from_the_mother_and_rows_are_reused():
    w = f.FastWorld(1, scale=1)
    n = w.counts()[0]
    w.a[7, :n] = np.arange(n)
    rows = [torch.arange(n).float().view(-1, 1, 1).expand(n, 2, 3), torch.arange(n).float().view(-1, 1)]
    bank = p.Genomes(tiny(1.0), rows, 0.0, 40, torch.Generator().manual_seed(0))
    r = np.random.default_rng(0)
    truth, births = dict(zip(w.get("num").tolist(), range(n), strict=True)), 0
    for _ in range(300):
        w.e[: w.n] += 0.25 * (w.a[0, : w.n] == f.PRED)  # enough births; many still die when food is short
        if w.counts()[0] > 25:
            w.e[: w.n][w.a[0, : w.n] == f.PRED] -= 2.0
        w.step(r.integers(0, 9, w.n))
        bank.births(w)
        for num, mum in zip(w.get("num").tolist(), w.get("mother").tolist(), strict=True):
            if num not in truth:
                truth[num], births = truth[mum], births + 1
        got = bank.w[1][torch.as_tensor(w.get("genome"))][:, 0].tolist()
        assert got == [truth[k] for k in w.get("num").tolist()] and len(set(w.get("genome").tolist())) == w.counts()[0]
        if 0 in w.counts():
            break
    assert births + n > 40  # more genomes than rows: rows were reused


@need
def test_bank_without_mutation_is_the_shared_network():
    a = p.run(RUNS, 43, 1, 60, 2, every=10, device="cpu")
    b = p.run(RUNS, 43, 1, 60, 2, every=10, device="cpu", founders=p.same)
    assert a["rows"] == b["rows"] and a["events"] == b["events"]


@need
def test_drifting_genomes_change_but_do_nothing():
    a = p.run(RUNS, 43, 1, 200, 2, device="cpu")
    b = p.run(RUNS, 43, 1, 200, 2, device="cpu", founders=p.same, sigma=0.1, act_as_ancestor=True, keep_genomes=True)
    assert a["events"] == b["events"] and b["genomes"][0].std(0).max() > 0


@need
def test_mutants_and_contest_founders():
    gen, anc = torch.Generator().manual_seed(0), p.load_weights(RUNS, 43, "predator")
    allele = np.array([0, 1, 0, 1])
    for make in (p.mutants(0.1), p.against_ancestor([torch.stack([x + 1, x + 1]) for x in anc])):
        for x, w in zip(make(allele, anc, gen), anc, strict=True):
            assert torch.equal(x[0], w) and torch.equal(x[2], w) and not torch.equal(x[1], w)


def fake(save2=0.6, save10=0.9, scatter=0.0, evolving=0.5, drifting=0.1):
    out = []
    for which in ("short", "long"):
        for w, k, i, arm in q.jobs(which):
            j = (i % 2) * 0.02
            row = {"step": q.STEPS if w == "short" else q.LONG_STEPS, "predators": 9, "prey": 9, "lineages": 3, "allele": {"save2": save2, "save10": save10}.get(arm, 0.5) + j * (arm != "control"),
                   "relatedness": scatter + j if arm == "scatter" else 0.35}
            out.append(dict(kind=w, i=i, arm=arm, policy=k, seed=1, end="step limit", rows=[row],
                            contest={"end": "step limit", "rows": [{"step": q.CONTEST, "predators": 5, "prey": 5, "allele":
                                                                    {"evolving": evolving, "drifting": drifting}.get(arm, 0) + j * (arm == "evolving")}]}))
    return out


def test_judge():
    v = q.judge(fake())
    json.dumps(v)
    assert [v[k]["verdict"] for k in (*q.TESTS, "KS-01b")] == ["met"] * 4
    for change, name in (({"save2": 0.4}, "KS-01a, 2% saving"), ({"scatter": 0.4}, "KS-02"), ({"evolving": 0.1, "drifting": 0.2}, "KS-01b")):
        v = q.judge(fake(**change))
        assert v[name]["verdict"] == "not met" and sum(v[k]["verdict"] == "met" for k in (*q.TESTS, "KS-01b")) == 3
    x = fake()
    next(r for r in x if r["arm"] == "save10")["end"] = "extinct"
    assert q.judge(x)["KS-01a, 10% saving"]["verdict"] == "invalid"
    with pytest.raises(ValueError):
        q.judge(fake()[:-1])


def test_unfinished_or_extinct_runs_make_a_test_invalid():
    for kind, arm, where, change, name in (
            ("short", "save2", "run", {"step": 1999}, "KS-01a, 2% saving"), ("short", "scatter", "run", {"prey": 0}, "KS-02"),
            ("long", "evolving", "run", {"step": 9000}, "KS-01b"), ("long", "evolving", "contest", {"prey": 0}, "KS-01b"),
            ("long", "drifting", "contest", {"step": 500}, "KS-01b")):
        x = fake()
        r = next(r for r in x if r["kind"] == kind and r["arm"] == arm)
        (r if where == "run" else r["contest"])["rows"][-1].update(change)
        v = q.judge(x)
        assert v[name]["verdict"] == "invalid" and sum(v[k]["verdict"] == "met" for k in (*q.TESTS, "KS-01b")) == 3


def test_stop_rule_still_judges_the_other_tests(monkeypatch, tmp_path):
    rows = {(r["kind"], r["policy"], r["i"], r["arm"]): r for r in fake(evolving=0.1, drifting=0.5)}
    asked = []
    monkeypatch.setattr(q, "run_jobs", lambda fn, jobs, workers: [asked.append(j) or rows[j] for _, j in jobs])
    monkeypatch.setattr("sys.argv", ["x", "--runs-dir", "r", "--out", str(tmp_path / "o")])
    q.main()
    with pytest.raises(FileExistsError):
        q.main()
    (tmp_path / "o" / "verdict.json").unlink()
    q.main()  # resumes: nothing is run again
    v = json.loads((tmp_path / "o" / "verdict.json").read_text())
    assert len(asked) == 160 + 20 and v["KS-01b"]["stopped_halfway"] and v["KS-01b"]["verdict"] == "not met"
    assert [v[k]["verdict"] for k in q.TESTS] == ["met"] * 3 and v["KS-02"]["p_holm"] >= 2 * v["KS-02"]["p"]


def test_one_policy_against_the_rest_is_not_enough():
    x = fake(save2=0.5)
    for r in x:
        if r["arm"] == "save2":
            r["rows"][0]["allele"] = 0.9 if r["policy"] in (43, 44, 45) else 0.49
    assert q.judge(x)["KS-01a, 2% saving"]["verdict"] == "not met"


def test_futile_and_seeds():
    half = [r for r in fake() if r["kind"] == "long"]
    assert not q.futile(half) and q.futile([r for r in fake(evolving=0.05, drifting=0.5) if r["kind"] == "long"])
    half[0]["contest"]["rows"][-1]["prey"] = 0
    assert q.futile(half)
    s = [q.seed_of(k, i) + o for k in q.POLICIES for n, o in ((q.SEEDS, 0), (q.LONG_SEEDS, 50), (q.LONG_SEEDS, 70)) for i in range(n)]
    assert len(set(s)) == len(s)
