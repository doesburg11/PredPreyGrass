"""Runs of the fast world in which predators inherit (PREREG_PREDATORS.md). Prey keep one frozen trained policy."""
import copy

import numpy as np
import torch

from . import fast_world as f
from .networks import load_weights, logits, logits_each, sample


class Genomes:
    """One network per predator. A child gets its mother's weights plus noise: sigma times the spread of that layer's trained
    weights. Nothing learned in life exists, so nothing learned is inherited."""

    def __init__(self, ancestor, founders, sigma, capacity, generator, keyed=False):
        """founders: list of weight tensors with one row per founder. keyed: each child's noise comes from its own key
        (fast_world, order="keyed"), not from the shared generator."""
        self.sigma, self.gen, self.keyed = sigma, generator, keyed
        self.scale = [p.std() if p.numel() > 1 else p.abs() for p in ancestor]
        self.w = [torch.empty((capacity, *p.shape), device=p.device) for p in ancestor]
        k = len(founders[0])
        for w, x in zip(self.w, founders, strict=True):
            w[:k] = x
        self.free = list(range(capacity - 1, k - 1, -1))
        self.owner = dict.fromkeys(range(k))

    def births(self, world):
        """Rows for this step's newborns; rows of the dead become free afterwards."""
        a = world.a[:, : world.n]
        pred = a[0] == f.PRED
        new = np.flatnonzero(pred & (a[8] == world.t))
        if len(new):
            mums = torch.as_tensor(a[7, new], device=self.w[0].device)
            rows = [self.free.pop() for _ in new]
            idx = torch.as_tensor(rows, device=self.w[0].device)
            if self.keyed and self.sigma > 0:
                # each child's noise from its own key, drawn on the CPU, sent in one copy per layer (since 2026-12-15, after KS-03; KS-03 ran with
                # one torch generator per child on the graphics card, commit 29e3ccce: same design, other numbers)
                noise = [np.empty((len(new), *w.shape[1:]), np.float32) for w in self.w]
                for j, child in enumerate(new):
                    g = np.random.default_rng(int(a[f.KEY, child]))
                    for z, w in zip(noise, self.w, strict=True):
                        z[j] = g.standard_normal(w.shape[1:], dtype=np.float32)
                for w, s, z in zip(self.w, self.scale, noise, strict=True):
                    w[idx] = w[mums] + self.sigma * s * torch.from_numpy(z).to(w.device)
            else:
                for w, s in zip(self.w, self.scale, strict=True):
                    x = w[mums]
                    if self.sigma > 0:
                        x = x + self.sigma * s * torch.randn(x.shape, generator=self.gen, device=x.device)
                    w[idx] = x
            a[7, new] = rows
        living = set(a[7, pred].tolist())
        for r in set(self.owner) - living:
            self.free.append(r)
        self.owner = dict.fromkeys(living)

    def copy(self):
        new = copy.copy(self)
        new.w, new.free, new.owner = [w.clone() for w in self.w], list(self.free), dict(self.owner)
        return new


def relatedness(world, radius=2):
    """Among pairs of predators within `radius`: share with the same founder, against all pairs; and the number of near pairs."""
    x, y, lin = world.get("x"), world.get("y"), world.get("lineage")
    n, G = len(x), world.g.shape[1]
    if n < 2:
        return None, 0
    _, c = np.unique(lin, return_counts=True)
    overall = float((c * (c - 1)).sum() / (n * (n - 1)))
    at = np.full((G + 2 * radius, G + 2 * radius), -1, np.int64)
    at[x + radius, y + radius] = lin
    same = pairs = 0
    for dx in range(-radius, radius + 1):
        for dy in range(-radius, radius + 1):
            if dx or dy:
                o = at[x + radius + dx, y + radius + dy]
                pairs += int((o >= 0).sum())
                same += int((o == lin).sum())
    if not pairs or overall == 1:
        return None, pairs // 2
    return (same / pairs - overall) / (1 - overall), pairs // 2


def run(runs_dir, policy, seed, steps, scale, every=50, device="cuda", order="random", founders=None, sigma=0.0, rival=None, act_as_ancestor=False,
        keep_genomes=False, **world):
    """founders: None (all predators share the trained network) or a function (number, generator) -> weights per founder.
    rival: weights used by carriers of allele 1 instead (no bank). act_as_ancestor: genomes drift without any effect."""
    w = f.FastWorld(seed, scale=scale, order=order, **world)
    gen = torch.Generator(device).manual_seed(seed)  # actions
    gene_gen = torch.Generator(device).manual_seed(seed + 2**32)  # founders' genomes and mutations
    net = {s: load_weights(runs_dir, policy, n, device) for s, n in ((f.PRED, "predator"), (f.PREY, "prey"))}
    bank = None
    if founders is not None:
        bank = Genomes(net[f.PRED], founders(w.get("allele"), net[f.PRED], gene_gen), sigma, 60 + 45 * scale * scale, gene_gen)  # about twice the predators at a time
        w.a[7, : w.counts()[0]] = np.arange(w.counts()[0])
    rows, end = [], "step limit"
    for t in range(steps + 1):
        if t % every == 0 or 0 in w.counts():
            r, pairs = relatedness(w)
            p = w.get("allele")
            rows.append({"step": t, "predators": w.counts()[0], "prey": w.counts()[1], "allele": float(p.mean()) if len(p) else None,
                         "lineages": len(set(w.get("lineage").tolist())), "relatedness": r, "near_pairs": pairs})
        if t == steps or 0 in w.counts():
            if 0 in w.counts():
                end = "extinct"
            break
        act = np.empty(w.n, np.int64)
        for s in (f.PRED, f.PREY):
            obs, who = w.observe(s)
            x = torch.from_numpy(obs).to(device)
            if s == f.PREY or (bank is None and rival is None) or act_as_ancestor:
                out = logits(net[s], x)
            elif bank is not None:
                idx = torch.as_tensor(w.a[7, who], device=device)
                out = logits_each([p[idx] for p in bank.w], x)
            else:
                carrier = torch.as_tensor(w.a[4, who] == 1, device=device)
                out = torch.where(carrier[:, None], logits(rival, x), logits(net[s], x))
            act[who] = sample(out, gen)
        w.step(act)
        if bank is not None:
            bank.births(w)
    res = {"policy": policy, "seed": seed, "end": end, "rows": rows, "events": w.events.tolist(), "births": int(w.next[0])}
    if keep_genomes:
        idx = torch.as_tensor(w.get("genome"), device=device)
        res["genomes"] = [p[idx].cpu() for p in bank.w]
    return res


def same(allele, ancestor, gen):
    """Every founder has the trained network."""
    return [p.expand(len(allele), *p.shape) for p in ancestor]


def mutants(sigma):
    """Carriers of allele 1 have the trained network plus one mutation of size sigma; the others have the trained one."""
    def make(allele, ancestor, gen):
        c = torch.as_tensor(allele, device=ancestor[0].device).float()
        return [p + sigma * (p.std() if p.numel() > 1 else p.abs()) * c.view(-1, *[1] * p.dim())
                * torch.randn((len(allele), *p.shape), generator=gen, device=p.device) for p in ancestor]
    return make


def against_ancestor(evolved):
    """Carriers of allele 1 get a random genome from an evolved population; the others have the trained network."""
    def make(allele, ancestor, gen):
        dev = ancestor[0].device
        pick = torch.randint(len(evolved[0]), (len(allele),), generator=gen, device=dev)
        c = torch.as_tensor(allele == 1, device=dev)
        return [torch.where(c.view(-1, *[1] * p.dim()), e.to(dev)[pick], p) for p, e in zip(ancestor, evolved, strict=True)]
    return make
