"""§12 gate (pass or stop): the neutral prey markers and the prey log must not
change the world.

Smoke test: run the §12 configuration twice per seed -- once with markers and
logging on, once with both off -- and compare a fingerprint of the full
ecological state AND the main generator's state after initialisation and after
every step. Any difference fails the gate. The marker run must include prey
births both with and without a mate, and the prey log must pass its integrity
check (exactly one record per selected birth, survivors included).

Usage:
    python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.prey_marker_gate \\
        --seeds 1,2 --steps 3000 --out-dir ~/simulation_results/erl_results/coevo_step2c_prey/gate
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.analyze_prey_open_endedness import load_prey
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.config import PRESETS
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.study import PreyLog, prey_logged
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.world import ErlWorld

# The step2wide_8e28093 configuration (§4/§11) plus the §12 switches.
BASE_OVERRIDES = {"carnivore_obs": "rich_memory", "carnivore_founder_prev_std": 3}
S12_OVERRIDES = {"prey_markers": 3, "prey_log_mod": 20}


def make_world(seed: int, markers_on: bool, strategy: str = "ERL") -> ErlWorld:
    cfg = {**PRESETS["step2"], **BASE_OVERRIDES, "strategy": strategy, "seed": seed}
    if markers_on:
        cfg.update(S12_OVERRIDES)
    return ErlWorld(cfg, np.random.default_rng(seed))


def _arr(*values) -> bytes:
    return np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64).tobytes()


def fingerprint(world: ErlWorld) -> str:
    """Hash of everything the main dynamics depend on (markers excluded on purpose)."""
    h = hashlib.sha256()
    h.update(repr(world.rng.bit_generator.state).encode())
    h.update(_arr(world.current_step, world._next_agent_id, world._next_carnivore_id, world.carnivore_births,
                  world.carnivore_immigrants, world.carnivore_kills, world.carnivore_steps))
    for a in world.agents:
        h.update(_arr(a.agent_id, a.row, a.col, a.energy, a.health, a.in_tree, a.alive, a.generation,
                      a.born_step, a.offspring_count, a.prev_action, a.prev_eval))
        h.update(a.genome.flatten().tobytes())
        h.update(a.action_weights.tobytes())
        h.update(a.action_bias.tobytes())
        if a.prev_obs is not None:
            h.update(a.prev_obs.tobytes())
    for c in world.carnivores:
        h.update(_arr(c.carnivore_id, c.row, c.col, c.energy, c.health, c.alive, c.generation, c.born_step,
                      c.offspring_count, c.kills, c.last_action, c.ctype))
        for net in (c.genome, c.phenotype):
            if net is not None:
                h.update(net.flatten().tobytes())
        for arr in (c.live_weights, c.live_bias):
            if arr is not None:
                h.update(arr.tobytes())
    for cell in sorted(world.occupant):
        who = world.occupant[cell]
        kind = "a" if hasattr(who, "agent_id") else "c"
        h.update(repr((cell, kind, who.agent_id if kind == "a" else who.carnivore_id)).encode())
    for key in sorted(world.corpses):
        corpse = world.corpses[key]
        h.update(repr((key, corpse.kind, corpse.energy)).encode())
    h.update(world.plant.tobytes())
    h.update(world.terrain.tobytes())
    h.update(repr(sorted((k, sorted(v.items())) for k, v in world.deaths.items())).encode())
    return h.hexdigest()


def smoke(seed: int, steps: int, log_path: Path, strategy: str = "ERL") -> dict:
    on, off = make_world(seed, True, strategy), make_world(seed, False, strategy)
    log = PreyLog(on, on.cfg["prey_log_mod"])
    births = {"with_mate": 0, "without_mate": 0}
    inner = on._child_markers

    def counting(parent, mate, mutate_markers):
        births["with_mate" if mate is not None else "without_mate"] += 1
        return inner(parent, mate, mutate_markers)

    on._child_markers = counting
    if fingerprint(on) != fingerprint(off):
        return {"seed": seed, "passed": False, "first_mismatch_step": 0}
    for _ in range(steps):
        on.step()
        off.step()
        if fingerprint(on) != fingerprint(off):
            return {"seed": seed, "passed": False, "first_mismatch_step": on.current_step}
        if not on.agents:
            break
    n_logged = log.finish(log_path)  # raises on an integrity failure
    load_prey(log_path, expected_n=n_logged, mod=on.cfg["prey_log_mod"])  # written format, re-read
    expected = sum(1 for i in range(off._next_agent_id) if prey_logged(i, on.cfg["prey_log_mod"]))
    both_paths = births["with_mate"] > 0 and births["without_mate"] > 0
    return {"seed": seed, "passed": bool(both_paths and n_logged == expected), "steps": on.current_step,
            "births": births, "n_logged": n_logged, "n_selected_births": expected,
            "both_mate_paths": both_paths}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seeds", default="1,2")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--out-dir", type=Path, required=True)
    args = p.parse_args()
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        r = smoke(seed, args.steps, out_dir / f"smoke_seed{seed}.npz")
        print(json.dumps(r), flush=True)
        results.append(r)
    verdict = "PASS" if all(r["passed"] for r in results) else "FAIL"
    (out_dir / "gate.json").write_text(json.dumps({"verdict": verdict, "runs": results}, indent=1))
    print("GATE", verdict)
    raise SystemExit(0 if verdict == "PASS" else 1)


if __name__ == "__main__":
    main()
