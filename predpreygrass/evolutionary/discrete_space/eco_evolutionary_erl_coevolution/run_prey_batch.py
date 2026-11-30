"""§12 batch controller: runs the registered batch and enforces its stop rules.

1. Refuses to start if the module's source has uncommitted changes (so the
   recorded revision is the code that ran), or if a saved interim decision for
   this output directory says stop/pause or belongs to another tag.
2. Writes a new `manifest_<time>.json` (earlier ones are kept): source revision,
   full `git status`, resolved configuration, package versions, the command.
3. Starts `study run` for seeds 1-100 (queued in seed order, so seeds 1-50 are
   dispatched first) in its own process group.
4. Every `--poll` seconds:
   - identity alarm: every finished run must match its step2wide_8e28093 record
     on the six registered fields; one mismatch stops the batch;
   - interim (once): when all of seeds 1-50 have ended, the registered futility
     check runs on exactly those seeds; STOP_NOT_SHOWN or
     INSUFFICIENT_DATA_PAUSE stops the batch. Later results never change it.
   Any error in a check also stops the batch: it never keeps running blind.
5. Whenever the controller exits other than after a normal finish -- a stop, an
   error, SIGTERM, Ctrl-C -- the study's process group is terminated (SIGTERM,
   then SIGKILL after a grace period).
6. `controller_status.json` records the outcome. The final verdict is a
   separate step: `analyze_prey_open_endedness final` once seeds 1-100 ended.

Usage (long-running: start under systemd-run):
    python -m predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.run_prey_batch \\
        --out-dir ~/simulation_results/erl_results/coevo_step2c_prey --workers 28
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution import analyze_prey_open_endedness as po
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.analyze_open_endedness import run_records
from predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution.config import PRESETS

MODULE = "predpreygrass.evolutionary.discrete_space.eco_evolutionary_erl_coevolution"
MODULE_DIR = Path(__file__).resolve().parent
PRESET = "step2"
OVERRIDES = {"carnivore_obs": "rich_memory", "carnivore_founder_prev_std": 3, "prey_markers": 3, "prey_log_mod": 20}
BUDGET = 60_000
REPO = MODULE_DIR.parents[3]
INTERIM_FILE = "prey_open_endedness_interim.json"
KILL_GRACE_SECONDS = 30


def _git(*cmd) -> str:
    return subprocess.run(["git", *cmd], cwd=REPO, capture_output=True, text=True, check=True).stdout


def module_is_clean() -> bool:
    return not _git("status", "--porcelain", "--", str(MODULE_DIR)).strip()


def existing_interim_allows_start(out_dir: Path, tag: str) -> tuple[bool, str]:
    """A saved interim decision binds: only a CONTINUE for this same tag lets a
    restarted controller go on (and then the interim is not redone)."""
    path = out_dir / INTERIM_FILE
    if not path.exists():
        return True, "no interim yet"
    saved = json.loads(path.read_text())
    if saved.get("tag") != tag:
        return False, f"interim file belongs to tag {saved.get('tag')!r}, not {tag!r}"
    decision = saved.get("summary", {}).get("decision")
    if decision != "CONTINUE":
        return False, f"saved interim decision is {decision!r}"
    return True, "interim already done: CONTINUE"


def write_manifest(out_dir: Path, command: list[str]) -> Path:
    stamp = f"{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 10**9:09d}"
    manifest = {
        "created": stamp,
        "git_head": _git("rev-parse", "HEAD").strip(),
        "git_status_repo": _git("status", "--porcelain"),
        "module_clean": module_is_clean(),
        "preset": PRESET,
        "overrides": OVERRIDES,
        "resolved_config": {**PRESETS[PRESET], **OVERRIDES},
        "budget": BUDGET,
        "versions": po.versions(),
        "command": command,
    }
    path = out_dir / f"manifest_{stamp}.json"
    path.write_text(json.dumps(manifest, indent=1, default=str))
    return path


def analysis_args() -> SimpleNamespace:
    return SimpleNamespace(strategy="ERL", start=20_000, end=60_000, window=2_000, late=40_000, final=50_000,
                           n_sub=300, n_perm=20, seed=12345)


def terminate_group(proc: subprocess.Popen | None):
    """SIGTERM the whole process group, then SIGKILL whatever is left of the
    GROUP (not just the leader: workers can outlive it)."""
    if proc is None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return  # group already gone
    try:
        proc.wait(timeout=KILL_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass
    time.sleep(1)
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    proc.wait()


class Stop(Exception):
    def __init__(self, outcome: str, **extra):
        super().__init__(outcome)
        self.outcome, self.extra = outcome, extra


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--tag", default=None, help="default: prey_<short git head>")
    p.add_argument("--workers", type=int, default=28)
    p.add_argument("--poll", type=int, default=120)
    p.add_argument("--ref-jsonl", type=Path,
                   default=Path.home() / "simulation_results/erl_results/coevo_step2c/results.jsonl")
    p.add_argument("--ref-tag", default="step2wide_8e28093")
    args = p.parse_args()
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"prey_{_git('rev-parse', '--short=7', 'HEAD').strip()}"

    def status(outcome: str, **extra):
        (out_dir / "controller_status.json").write_text(json.dumps(
            {"tag": tag, "outcome": outcome, "time": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}, indent=1,
            default=str))
        print(f"[{time.strftime('%H:%M:%S')}] {outcome} {extra}", flush=True)

    if not module_is_clean():
        status("REFUSED_DIRTY_SOURCE")
        sys.exit(1)
    ok, why = existing_interim_allows_start(out_dir, tag)
    if not ok:
        status("REFUSED_INTERIM", reason=why)
        sys.exit(1)
    interim_done = (out_dir / INTERIM_FILE).exists()

    command = [sys.executable, "-m", f"{MODULE}.study", "run", "--preset", PRESET, "--strategies", "ERL",
               "--seeds", "1-100", "--steps", str(BUDGET), "--workers", str(args.workers), "--tag", tag,
               "--out-dir", str(out_dir)]
    for k, v in OVERRIDES.items():
        command += ["--set", f"{k}={v if isinstance(v, str) else json.dumps(v)}"]
    manifest = write_manifest(out_dir, command)

    def on_sigterm(signum, frame):
        raise Stop("STOP_SIGNAL", signal=signum)

    results = out_dir / "results.jsonl"
    proc = None
    finished_normally = False
    try:
        signal.signal(signal.SIGTERM, on_sigterm)
        with open(out_dir / "study_run.log", "a") as log:
            proc = subprocess.Popen(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        status("RUNNING", pid=proc.pid, manifest=manifest.name)
        while True:
            exited = proc.poll() is not None
            if results.exists():
                mismatches = po.identity_check(out_dir, tag, args.ref_jsonl, args.ref_tag, "ERL")
                if mismatches:
                    raise Stop("STOP_IDENTITY_MISMATCH", mismatches=mismatches)
                ended = set(run_records(results, tag, "ERL"))
                if not interim_done and set(po.INTERIM_SEEDS) <= ended:
                    res = po.analyze_batch(out_dir, tag, analysis_args(), po.INTERIM_SEEDS)
                    res["summary"] = po.interim(res)
                    res["tag"] = tag
                    res["versions"] = po.versions()
                    (out_dir / INTERIM_FILE).write_text(json.dumps(res, indent=1))
                    interim_done = True
                    decision = res["summary"]["decision"]
                    if decision != "CONTINUE":
                        raise Stop(f"STOP_INTERIM_{decision}", summary=res["summary"])
                    status("RUNNING_AFTER_INTERIM_CONTINUE", summary=res["summary"])
            if exited:
                ended = set(run_records(results, tag, "ERL")) if results.exists() else set()
                if proc.returncode == 0 and set(po.FINAL_SEEDS) <= ended:
                    finished_normally = True
                    status("DONE", n_ended=len(ended))
                    return
                raise Stop("STUDY_EXITED_EARLY", returncode=proc.returncode, n_ended=len(ended))
            time.sleep(args.poll)
    except Stop as stop:
        terminate_group(proc)
        status(stop.outcome, **stop.extra)
        sys.exit(2)
    except BaseException as exc:  # check errors, Ctrl-C: never leave workers running blind
        terminate_group(proc)
        status("STOP_ERROR", error=repr(exc))
        sys.exit(2)
    finally:
        if not finished_normally:
            terminate_group(proc)


if __name__ == "__main__":
    main()
