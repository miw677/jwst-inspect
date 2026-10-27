"""Qualify one checkout against the team baseline: tests, the shared CLI and explicitly compared gate flights.

Run on the workstation from any clone, under your own account; GPU work goes through Slurm. Examples:

  python -m launchers.run_qualify --level 1                       # the test suite on the CPU lane
  python -m launchers.run_qualify --level 3                       # + CLI checks + nine flights + capability smokes
  python -m launchers.run_qualify --level 3 --full                # + the 100-seed gate on both scenes
  python -m launchers.run_qualify --level 3 --dry-run             # print every command, submit nothing
  python -m launchers.run_qualify --level 3 --tree ~/jwst_inspect_mr --branch jcirone/topic
  python -m launchers.run_qualify --u2-export jwst                # the 100-seed gate with the Group 2 handoff export on,
                                                                 #   then the trajectory dataset for Group 2 (~1 h)

Outputs: /data/scratch/<you>/jwst_output/test/<time>_qualify_<head>_<id>/ (reports/, runs/, logs/, tmp/);
small files are copied to /data/groups/autonomous/runs/qualify/<head>/ unless --no-publish. Exit code 0 GREEN,
1 RED, 2 INCOMPLETE. The baseline is qualify/baseline.json; change it only through a merge request.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(PROJECT_ROOT))

from qualify import capture, perception_gate_smoke, recipe, report, runs, u2_dataset  # noqa: E402
from qualify.baseline import load_baseline, reference_runs  # noqa: E402
from qualify.cli_check import run_cli_checks  # noqa: E402
from interface.test_output import TestOutput  # noqa: E402
from qualify.slurm import (  # noqa: E402
    TERMINAL_STATES,
    BATCH_PARTITION, BATCH_TIME, DEFAULT_ACTIVATE, MEASURE_PARTITION, MEASURE_TIME, Slurm, cpu_step_argv,
    flight_job, read_measure, run_command, startup_abort, tests_job_argv, write_flight_wrapper, write_plan,
)

PYTEST_TAIL = re.compile(r"(?:(?P<failed>\d+) failed, )?(?P<passed>\d+) passed")
DEFAULT_WINDOW = 16          # QOS `normal`: MaxSubmitJobsPU 24 per member, minus the driver and the smokes; a submission
                             # over the cap waits on the submit-limit retry
FALLBACK_VRAM_MIB = 666      # the lane campaigns' measured peak when the sampler reads nothing (documented in the plan)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tree", default=str(PROJECT_ROOT.parents[2]), help="Repository checkout to qualify (default: this one).")
    parser.add_argument("--level", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--full", action="store_true", help="Level 3 also flies the 100-seed gate on both scenes.")
    parser.add_argument("--scratch", default=None,
                        help="Test-session parent (default <shared output root>/test; honors JWST_OUTPUT_ROOT).")
    parser.add_argument("--branch", default=None, help="Branch name to record (default: the tree's current branch).")
    parser.add_argument("--publish", action=argparse.BooleanOptionalAction, default=True,
                        help="Copy the small files to the team folder when done.")
    parser.add_argument("--cli-flight", action="store_true", help="Level 2 also lets the CLI submit a real flight.")
    parser.add_argument("--allow-dirty", action="store_true", help="Qualify a tree with uncommitted changes.")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands; submit nothing.")
    parser.add_argument("--poll", type=float, default=30.0, help="Seconds between job polls.")
    parser.add_argument("--activate", default=DEFAULT_ACTIVATE, help="Isaac Lab environment activate script.")
    parser.add_argument("--campaign", choices=sorted(recipe.CAMPAIGNS), default=None,
                        help="Measure one capability at the gate's scale (100 seeds per scene) instead of qualifying: "
                             "flights are judged for information and compared with the reference runs, never byte for byte.")
    parser.add_argument("--reference", default=None,
                        help="Folder of reference runs (<scene>-<seed>/episodes.csv ...) for a campaign; default from baseline.json.")
    parser.add_argument("--u2-export", choices=sorted(recipe.SCENES), default=None, metavar="SCENE",
                        help="Fly the 100-seed gate on one scene with the Group 2 handoff export on and assemble the trajectory "
                             "dataset for Group 2 under <output>/dataset; gate scenes are compared byte for byte, so the dataset "
                             "is the gate's own flights.")
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW,
                        help="Most unfinished flight submissions held at once (the member QOS allows 24 submitted jobs; "
                             "the driver, the smokes and the drift check need the rest).")
    parser.add_argument("--gate-spec", default=None, metavar="SPEC_JSON",
                        help="Level 3: the perception-gate smoke flies this harness-written shadow spec instead of the "
                             "qualified tree's qualify/perception_gate_spec.json.")
    return parser


def tree_identity(tree: Path, *, execute=None) -> dict:
    def git(*args):
        result = run_command(["git", "-C", str(tree), *args], execute=execute)
        return result.stdout.strip() if result.returncode == 0 else ""
    return {"tree": str(tree), "head": git("rev-parse", "--short", "HEAD"), "head_full": git("rev-parse", "HEAD"),
            "branch": git("branch", "--show-current") or "detached",
            "modified": len([l for l in git("status", "--short").splitlines() if l.strip()])}


def parse_pytest_tail(text: str) -> tuple[int | None, int | None]:
    for line in reversed(text.splitlines()):
        match = PYTEST_TAIL.search(line)
        if match:
            return int(match.group("passed")), int(match.group("failed") or 0)
    return None, None


class Qualifier:
    """One qualification run; every external call goes through ``execute`` so the whole flow is testable."""

    def __init__(self, args, *, execute=None, sleep=time.sleep, log=print):
        self.args = args
        self.execute = execute
        self.log = log
        self.slurm = Slurm(execute=execute, sleep=sleep)
        self.tree = Path(args.tree).expanduser().resolve()
        self.identity = tree_identity(self.tree, execute=execute)
        purpose = f"qualify_{self.identity['head'] or 'unknown'}"
        if args.campaign:
            purpose += f"_{args.campaign}"
        self.output = TestOutput.named(purpose, parent=args.scratch)
        self.root = self.output.root
        self.level = recipe.level(args.level, full=args.full)
        self.baseline = load_baseline()
        reference = args.reference or reference_runs(self.baseline)
        self.reference = Path(reference) if reference else None
        self.status = {
            "schema": report.STATUS_SCHEMA, "branch": args.branch or self.identity["branch"], "level": args.level,
            "full": args.full, "identity": self.identity, "baseline": self.baseline["baseline"],
            "started_at": report.utc_now(), "output_root": str(self.root), "levels": {}, "verdict": "INCOMPLETE",
            "retries": {},
        }
        self.retries: dict[str, dict] = self.status["retries"]
        self.gate: dict | None = None   # the perception-gate smoke's preflight record (gate_preflight)

    # -- helpers --------------------------------------------------------------------------------------------
    def say(self, message: str) -> None:
        self.log(f"[qualify {datetime.now().strftime('%H:%M:%S')}] {message}")
        if self.log is print:
            sys.stdout.flush()   # a batch job's log must show progress while the flights run

    def checkpoint(self) -> None:
        if not self.args.dry_run:
            report.write_status(self.output.reports, self.status)

    def submit(self, argv, *, env=None) -> str:
        if self.args.dry_run:
            shown = " ".join(f"{k}={shlex.quote(v)}" for k, v in (env or {}).items()
                             if recipe.FLIGHT_ENVIRONMENT.get(k) != v)
            self.say(f"would run: {shown + ' ' if shown else ''}{' '.join(shlex.quote(a) for a in argv)}")
            return "dry"
        return self.slurm.submit(argv, env=env)

    def wait(self, job_ids, *, timeout_s, until_any=False):
        if self.args.dry_run or not job_ids:
            return {}
        def progress(states):
            done = sum(1 for j in job_ids if states.get(j, {}).get("state") in ("COMPLETED", "FAILED", "CANCELLED", "TIMEOUT"))
            self.say(f"{done}/{len(job_ids)} jobs finished")
        return self.slurm.wait(job_ids, poll_s=self.args.poll, timeout_s=timeout_s, progress=progress, until_any=until_any)

    # -- level 1 --------------------------------------------------------------------------------------------
    def run_tests(self) -> None:
        log_path = self.output.logs / "tests.log"
        job = self.submit(tests_job_argv(self.tree, log_path, activate=self.args.activate, test_root=self.root))
        self.say(f"tests submitted: job {job}")
        self.status["levels"]["tests"] = {"state": "incomplete", "job_id": job, "log": str(log_path)}
        self.checkpoint()
        states = self.wait([job], timeout_s=3600)
        passed = failed = None
        if log_path.is_file():
            passed, failed = parse_pytest_tail(log_path.read_text(encoding="utf-8", errors="replace"))
        state = "green" if failed == 0 and passed else ("red" if failed else "incomplete")
        self.status["levels"]["tests"].update({"state": state, "passed": passed, "failed": failed,
                                               "job_state": states.get(job, {}).get("state")})
        self.say(f"tests: {state} ({passed} passed, {failed} failed)")
        self.checkpoint()

    # -- level 2 --------------------------------------------------------------------------------------------
    def run_cli(self) -> None:
        cli_root = self.output.runs / "cli"
        if self.args.dry_run:
            from qualify.cli_check import cli_checks
            for check in cli_checks(self.tree, cli_root, flight=self.args.cli_flight):
                self.say(f"would run (cpu step): {check['script']}")
            return
        result = run_cli_checks(self.tree, cli_root, execute=self.execute, flight=self.args.cli_flight,
                                activate=self.args.activate, log_root=self.output.logs / "cli")
        self.status["levels"]["cli"] = result
        self.say(f"cli: {result['state']} ({len(result['checks'])} checks)")
        self.checkpoint()

    # -- level 3 --------------------------------------------------------------------------------------------
    def fly(self, flights, *, partition, time_limit, comments=None, window=None, timeout_s=4 * 3600) -> dict[str, str]:
        """Submit flights, holding at most ``window`` unfinished submissions at once.

        The member QOS caps submitted jobs (24 on this box), so a 100-seed set cannot be queued up front; when the
        window is full the driver waits for any flight to finish before submitting the next. Slurm's slice cap
        already limits how many run at once, so no dependency chains are needed. Dry runs submit nothing to wait on.
        """
        if not self.args.dry_run:
            self.output.prepare()
        wrapper = write_flight_wrapper(self.output.tmp / "flight.sbatch") if not self.args.dry_run else self.output.tmp / "flight.sbatch"
        jobs: dict[str, str] = {}
        active: dict[str, str] = {}
        queue = list(flights)
        limit = None if self.args.dry_run or not window else max(1, window)
        while queue:
            while queue and (limit is None or len(active) < limit):
                flight = queue.pop(0)
                out_dir = self.output.runs / flight.directory
                argv, env = flight_job(wrapper, self.tree, flight, out_dir, log_path=self.output.logs / f"{flight.directory}.log",
                                       partition=partition, time_limit=time_limit,
                                       comment=(comments or {}).get(flight.scene))
                jobs[flight.name] = self.submit(argv, env=env)
                active[jobs[flight.name]] = flight.name
            if queue:
                states = self.wait(list(active), timeout_s=timeout_s, until_any=True)
                finished = [j for j in active if states.get(j, {}).get("state") in TERMINAL_STATES]
                if not finished:
                    raise RuntimeError(f"no flight finished within {timeout_s} s while {len(queue)} were still to submit")
                for job_id in finished:
                    del active[job_id]
                self.say(f"{len(jobs)}/{len(flights)} flights submitted, {len(queue)} to go")
        return jobs

    def refly_startup_aborts(self, flights, jobs, *, partition, time_limit, comments=None, timeout_s=4 * 3600) -> dict[str, str]:
        """Re-fly, once, each flight whose attempt died in the Isaac startup abort (launcher exit 134 within a minute, no
        status.json): a known runtime fault, about one flight in 700, that says nothing about the code under test. The
        first attempt's job and measure stay in ``status["retries"]``; a flight is never re-flown twice."""
        if self.args.dry_run:
            return {}
        retry = []
        for flight in flights:
            measure = read_measure(self.output.runs / flight.directory)
            if flight.name in self.retries or not startup_abort(measure):
                continue
            self.retries[flight.name] = {"first_job": jobs.get(flight.name), "first_measure": measure,
                                         "reason": "Isaac startup abort (launcher exit 134 before the first step)"}
            shutil.rmtree(self.output.runs / flight.directory, ignore_errors=True)
            retry.append(flight)
        if not retry:
            return {}
        self.say("re-flying once after an Isaac startup abort: " + ", ".join(f.name for f in retry))
        new_jobs = self.fly(retry, partition=partition, time_limit=time_limit, comments=comments, timeout_s=timeout_s)
        jobs.update(new_jobs)
        self.checkpoint()
        self.wait(list(new_jobs.values()), timeout_s=timeout_s)
        return new_jobs

    def read_flights(self, flights, jobs, *, smoke=False) -> dict:
        if self.args.dry_run:
            return {"state": "skipped", "runs": {f.name: {"job_id": jobs.get(f.name), "judgement": {"green": True, "reasons": [], "byte_identical": None}, "summary": {}, "measure": None} for f in flights}}
        records = {}
        for flight in flights:
            reading = runs.read_run(self.output.runs / flight.directory)
            judgement = (runs.judge_smoke(reading, flight, tree=self.tree, gate=self.gate, runs_root=self.output.runs)
                         if smoke else runs.judge_flight(reading, flight, self.baseline))
            summary, measure = runs.summary_row(reading), read_measure(self.output.runs / flight.directory)
            refusal = (perception_gate_smoke.launcher_exit_refusal(measure, self.output.logs / f"{flight.directory}.log")
                       if smoke and perception_gate_smoke.gated(flight) and not reading.completed else None)
            if refusal:
                # a deterministic settings refusal is RED, not the INCOMPLETE of a flight that never wrote status.json
                summary["state"], judgement = "refused", {"green": False, "reasons": [refusal]}
            records[flight.name] = {"job_id": jobs.get(flight.name), "summary": summary,
                                    "judgement": judgement, "measure": measure,
                                    "metrics": runs.campaign_metrics(reading), "retry": self.retries.get(flight.name)}
        state = "green" if all(r["judgement"]["green"] for r in records.values()) else "red"
        return {"state": state, "runs": records}

    def plans_from(self, reach, block, jobs) -> dict[str, str]:
        """Write one plan per scene from the measured walls and VRAM; return the --comment values the plan gate accepts."""
        comments: dict[str, str] = {}
        for flight in reach:
            measure = block["runs"][flight.name]["measure"] or {}
            wall, vram = int(measure.get("wall_s") or 0), int(measure.get("vram_mib") or 0)
            if self.args.dry_run:
                wall, vram = wall or 120, vram or FALLBACK_VRAM_MIB
            if wall <= 0:
                self.say(f"no measured wall for {flight.scene}; skipping its batch flights")
                continue
            if vram < 100:
                vram = FALLBACK_VRAM_MIB
            plan_path = self.output.reports / f"plan_{flight.scene}.json"
            if self.args.dry_run:
                self.say(f"would write {plan_path} from the measured wall and VRAM and validate it with jwst-gpu-plan")
                comments[flight.scene] = "dry-plan"
                continue
            write_plan(plan_path, scene=flight.scene, wall_s=wall, vram_mib=vram, source_job=str(jobs[flight.name]))
            comments[flight.scene] = self.slurm.plan_comment(plan_path)
        return comments

    def fly_gate_set(self, flights, *, timeout_h: int, label: str) -> dict[str, str]:
        """Fly a 100-seed set: the measurement flight(s) first on the exempt partition, whose walls write the plans, then
        the rest on batch through the window. Leaves the judged flights in ``status["levels"]["flights"]``; returns the jobs."""
        reach = [f for f in flights if f.seed == recipe.REACHABILITY_SEED]
        rest = [f for f in flights if f.seed != recipe.REACHABILITY_SEED]
        jobs = self.fly(reach, partition=MEASURE_PARTITION, time_limit=MEASURE_TIME)
        self.say("measurement flights submitted: " + ", ".join(f"{k} job {v}" for k, v in jobs.items()))
        self.status["levels"]["flights"] = {"state": "incomplete", "runs": {k: {"job_id": v} for k, v in jobs.items()}}
        self.checkpoint()
        self.wait(list(jobs.values()), timeout_s=2 * 3600)
        self.refly_startup_aborts(reach, jobs, partition=MEASURE_PARTITION, time_limit=MEASURE_TIME, timeout_s=2 * 3600)
        block = self.read_flights(reach, jobs)
        comments = self.plans_from(reach, block, jobs)
        rest = [f for f in rest if f.scene in comments]
        rest_jobs = self.fly(rest, partition=BATCH_PARTITION, time_limit=BATCH_TIME, comments=comments,
                             window=self.args.window, timeout_s=timeout_h * 3600)
        self.say(f"submitted {len(rest_jobs)} {label} flights (window {self.args.window})")
        self.status["levels"]["flights"]["runs"].update({k: {"job_id": v} for k, v in rest_jobs.items()})
        self.checkpoint()
        self.wait(list(rest_jobs.values()), timeout_s=timeout_h * 3600)
        self.refly_startup_aborts(rest, rest_jobs, partition=BATCH_PARTITION, time_limit=BATCH_TIME, comments=comments,
                                  timeout_s=timeout_h * 3600)
        all_jobs = {**jobs, **rest_jobs}
        self.status["levels"]["flights"] = self.read_flights(reach + rest, all_jobs)
        return all_jobs

    def run_campaign(self) -> None:
        """Fly one capability at the gate's seeds and compare its metrics with the reference runs."""
        campaign = recipe.CAMPAIGNS[self.args.campaign]
        flights = campaign.flights()
        reference = Path(self.args.reference) if self.args.reference else (Path(campaign.reference) if campaign.reference else self.reference)
        self.reference = reference
        self.status["campaign"] = {"name": campaign.name, "scenes": list(campaign.scenes), "extra_args": list(campaign.extra_args),
                                   "survey_mode": campaign.survey_mode, "note": campaign.note,
                                   "reference": str(reference) if reference else None}
        self.fly_gate_set(flights, timeout_h=12, label="campaign")
        if self.args.dry_run:
            return
        flown = [f for f in flights if f.name in self.status["levels"]["flights"]["runs"]]
        campaign_rows = {name: record["metrics"] for name, record in self.status["levels"]["flights"]["runs"].items()}
        reference_rows: dict[str, dict] = {}
        if self.reference and self.reference.is_dir():
            reference_root = self.reference / "runs" if (self.reference / "runs").is_dir() else self.reference
            for flight in flown:
                run_dir = reference_root / flight.directory
                if (run_dir / "episodes.csv").is_file():
                    reference_rows[flight.name] = runs.campaign_metrics(runs.read_run(run_dir))
        self.status["campaign"]["reference_count"] = len(reference_rows)
        self.status["campaign"]["comparison"] = report.campaign_comparison(campaign_rows, reference_rows) if reference_rows else []
        at_bar = [n for n, r in self.status["levels"]["flights"]["runs"].items() if r["judgement"]["green"]]
        self.say(f"campaign flights complete: {len(at_bar)}/{len(flights)} at the gate's bar; reference runs read: {len(reference_rows)}")
        self.checkpoint()

    def run_u2_export(self) -> None:
        """Fly the gate's seeds on one scene with the Group 2 handoff export on, then assemble the trajectory dataset."""
        scene = self.args.u2_export
        flights = recipe.u2_export_flights(scene)
        dataset = self.root / "dataset"
        self.status["u2_export"] = {"scene": scene, "dataset": str(dataset), "flights": len(flights)}
        jobs = self.fly_gate_set(flights, timeout_h=12, label="export")
        if self.args.dry_run:
            self.say(f"would assemble the Group 2 dataset at {dataset}")
            return
        # The publisher wants the Slurm job that produced the deliverable: this driver's own job when it runs under
        # Slurm (the overnight chains do), else the measurement flight's.
        run_record = f"slurm:{os.environ.get('SLURM_JOB_ID') or next(iter(jobs.values()), '0')}"
        record = u2_dataset.assemble(self.output.runs, dataset, flights, self.status["levels"]["flights"], tree=self.tree,
                                     identity=self.identity, baseline=self.baseline, scene=scene,
                                     activate=self.args.activate, run_record=run_record)
        self.status["u2_export"].update(record)
        self.say(f"dataset {dataset}: {record['flights_included']} flights ({record['nominal']} nominal, {record['abort']} abort), "
                 f"{record['bytes'] / 1e6:.0f} MB, {len(record['excluded'])} excluded, {len(record['problems'])} problem(s)")
        self.checkpoint()

    def gate_preflight(self) -> None:
        """Check the perception-gate smoke's spec on the CPU before anything is submitted; a refusal is RED, never a job."""
        flight = next((f for f in self.level.smokes if perception_gate_smoke.gated(f)), None)
        if flight is None:
            return
        self.gate = perception_gate_smoke.prepare(flight, self.tree, override=self.args.gate_spec)
        if not self.gate["refusal"]:
            # the launcher's own settings checks on the arguments the job would get, in this process before any job
            self.gate["refusal"] = perception_gate_smoke.launcher_refusal(
                perception_gate_smoke.with_spec(flight, self.gate["token"]), self.tree, self.gate,
                self.output.runs / flight.directory)
        self.status["perception_gate_spec"] = {key: self.gate[key] for key in (
            "path", "sha256", "theta", "enforce", "calibration_sha256", "checkpoint_sha256", "refusal")}
        if self.gate["refusal"]:
            self.say(f"perception gate smoke refused before submission: {self.gate['refusal']}")
        else:
            self.say(f"perception gate smoke: spec {self.gate['path']} sha256={self.gate['sha256'][:16]} "
                     f"theta={self.gate['theta']} enforce={self.gate['enforce']} "
                     f"calibration={self.gate['calibration_sha256'][:16]} checkpoint verified, launcher settings accepted")

    def smokes_to_fly(self) -> tuple[list, dict]:
        """The level's smokes as flown (the gate smoke with its --gate-spec), and the records of those refused unflown."""
        if self.gate is None:
            self.gate_preflight()
        smokes, refused = [], {}
        for flight in self.level.smokes:
            if perception_gate_smoke.gated(flight):
                if self.gate["refusal"]:
                    refused[flight.name] = perception_gate_smoke.refused_record(self.gate)
                    continue
                if self.args.gate_spec:
                    flight = perception_gate_smoke.with_spec(flight, self.gate["token"])
            elif "ungated_twin_of" in recipe.SMOKE_EXPECTATIONS.get(flight.name, {}) and self.gate["refusal"]:
                refused[flight.name] = perception_gate_smoke.unflown_twin_record(self.gate)   # nothing to compare with
                continue
            smokes.append(flight)
        return smokes, refused

    def run_flights(self) -> None:
        reach, rest = recipe.reachability_flights(), [f for f in self.level.flights if f.seed != recipe.REACHABILITY_SEED]
        smokes, refused = self.smokes_to_fly()
        # (a) the measurement flights, on the partition exempt from the plan gate
        jobs = self.fly(reach, partition=MEASURE_PARTITION, time_limit=MEASURE_TIME)
        self.say("measurement flights submitted: " + ", ".join(f"{k} job {v}" for k, v in jobs.items()))
        self.status["levels"]["flights"] = {"state": "incomplete", "runs": {k: {"job_id": v} for k, v in jobs.items()}}
        self.checkpoint()
        self.wait(list(jobs.values()), timeout_s=2 * 3600)
        self.refly_startup_aborts(reach, jobs, partition=MEASURE_PARTITION, time_limit=MEASURE_TIME, timeout_s=2 * 3600)
        block = self.read_flights(reach, jobs)
        self.status["levels"]["flights"] = {"state": "incomplete", "runs": block["runs"]}
        self.checkpoint()
        for name, record in block["runs"].items():
            if not self.args.dry_run:
                self.say(f"{name}: {'green' if record['judgement']['green'] else 'NOT green'} "
                         f"byte-identical={record['judgement']['byte_identical']} {record['judgement']['reasons']}")
        # (b) plans from the measured walls, then the rest on batch, and the smokes on interactive
        comments = self.plans_from(reach, block, jobs)
        rest = [f for f in rest if f.scene in comments]
        rest_jobs = self.fly(rest, partition=BATCH_PARTITION, time_limit=BATCH_TIME, comments=comments,
                             window=self.args.window, timeout_s=(12 if self.args.full else 3) * 3600)
        smoke_jobs = self.fly(smokes, partition=MEASURE_PARTITION, time_limit=MEASURE_TIME)
        self.say(f"submitted {len(rest_jobs)} batch flights (window {self.args.window}) and {len(smoke_jobs)} smokes")
        self.status["levels"]["flights"]["runs"].update({k: {"job_id": v} for k, v in rest_jobs.items()})
        self.status["levels"]["smokes"] = {"state": "incomplete", "runs": {k: {"job_id": v} for k, v in smoke_jobs.items()}}
        self.checkpoint()
        self.wait(list(rest_jobs.values()) + list(smoke_jobs.values()), timeout_s=(12 if self.args.full else 3) * 3600)
        self.refly_startup_aborts(rest, rest_jobs, partition=BATCH_PARTITION, time_limit=BATCH_TIME, comments=comments,
                                  timeout_s=(12 if self.args.full else 3) * 3600)
        self.refly_startup_aborts(smokes, smoke_jobs, partition=MEASURE_PARTITION, time_limit=MEASURE_TIME,
                                  timeout_s=3 * 3600)
        # (c) the drift check on the smoke that asks for it, then judge everything
        for flight in smokes:
            if flight.drift_check and not self.args.dry_run:
                run_dir = self.output.runs / flight.directory
                script = (f"cd {shlex.quote(str(self.tree / 'autonomous/src/jwst_code'))} && python -m launchers.run_drift_check "
                          f"--run {shlex.quote(str(run_dir))} --out {shlex.quote(str(run_dir / 'drift.json'))}")
                result = run_command(cpu_step_argv(script, run_dir / "drift_check.log", activate=self.args.activate,
                                                   job_name="qualify-drift"), execute=self.execute)
                self.say(f"drift check on {flight.name}: exit {result.returncode}")
        all_jobs = {**jobs, **rest_jobs}
        self.status["levels"]["flights"] = self.read_flights(reach + rest, all_jobs)
        self.status["levels"]["smokes"] = self.read_flights(smokes, smoke_jobs, smoke=True)
        if refused:
            self.status["levels"]["smokes"]["runs"].update(refused)
            self.status["levels"]["smokes"]["state"] = "red"
        for section in ("flights", "smokes"):
            block = self.status["levels"][section]
            bad = [k for k, r in block["runs"].items() if not r["judgement"]["green"]]
            if not self.args.dry_run:
                self.say(f"{section}: {block['state']}" + (f", not green: {bad}" if bad else ""))
        self.checkpoint()

    # -- the capture smoke ------------------------------------------------------------------------------------
    def run_capture_smoke(self) -> None:
        """One streamed capture flight judged through Group 2's deliveries; images exist only on streamed flights."""
        smoke = self.level.capture
        root = self.output.runs / smoke.directory
        if self.args.dry_run:
            self.say("would run (inline, in this environment): " + " ".join(shlex.quote(a) for a in capture.cli_argv(smoke, root)))
            self.say(f"would export Option A (with the U2 package) and Option B from the archive, run each delivery's shipped "
                     f"validator and the U2 validator, and expect {smoke.pairs} pairs per option over {smoke.steps} steps")
            return
        self.status["levels"]["capture"] = {"state": "incomplete", "name": smoke.name}
        self.checkpoint()
        self.say(f"capture smoke: {smoke.steps} steps at cadence {smoke.cadence} on {smoke.gpu_slices} slices "
                 f"({smoke.gpu_minutes} min budget), {smoke.pairs} pairs per option")
        record = capture.run(smoke, root, self.tree, execute=self.execute, log_dir=self.output.logs)
        record["judgement"] = capture.judge(record, smoke)
        record["state"] = "green" if record["judgement"]["green"] else ("incomplete" if record["judgement"].get("incomplete") else "red")
        (root / "capture.json").write_text(json.dumps(record, indent=1, allow_nan=False), encoding="utf-8")
        self.status["levels"]["capture"] = record
        self.say(f"capture smoke: {record['state']}" + ("; ".join([""] + record["judgement"]["reasons"]) if record["judgement"]["reasons"] else ""))
        self.checkpoint()

    # -- all ------------------------------------------------------------------------------------------------
    def run(self) -> int:
        self.say(f"tree {self.tree} head {self.identity['head']} branch {self.status['branch']} "
                 f"modified {self.identity['modified']} " + (f"campaign {self.args.campaign}" if self.args.campaign else
                 f"u2 export {self.args.u2_export}" if self.args.u2_export else
                 f"level {self.args.level}{' full' if self.args.full else ''}"))
        if self.args.campaign and self.args.u2_export:
            self.say("--campaign and --u2-export are separate runs; pass one of them")
            return 2
        if self.identity["modified"] and not self.args.allow_dirty:
            self.say("the tree has uncommitted changes; commit them or pass --allow-dirty")
            return 2
        if not self.args.dry_run:
            self.output.prepare(fresh=True)
        self.checkpoint()
        if not (self.args.campaign or self.args.u2_export):
            self.gate_preflight()
            self.checkpoint()
        if self.args.campaign:
            self.run_campaign()
        elif self.args.u2_export:
            self.run_u2_export()
        else:
            if self.level.tests:
                self.run_tests()
            if self.level.cli:
                self.run_cli()
            if self.level.flights:
                self.run_flights()
            if self.level.capture:
                self.run_capture_smoke()
        if self.args.dry_run:
            self.say("dry run complete; nothing was submitted")
            return 0
        report.finalize(self.status)
        report.write_status(self.output.reports, self.status)   # the verdict is on disk before any copy to the team folder
        if self.args.publish:
            suffix = (f"_campaign-{self.args.campaign}" if self.args.campaign
                      else f"_u2-export-{self.args.u2_export}" if self.args.u2_export else "")
            destination = report.TEAM_ROOT / f"{self.identity['head']}{suffix}"
            try:
                report.publish(self.root, destination, execute=self.execute)
                self.status["published"] = str(destination)
                report.write_status(self.output.reports, self.status)
                report.publish(self.root, destination, execute=self.execute)   # the final status with the publish path
            except (OSError, RuntimeError) as error:   # a full team folder must not cost the result
                self.status["publish_error"] = str(error)
                report.write_status(self.output.reports, self.status)
                self.say(f"publish failed; the results stay in scratch: {error}")
        self.say(f"verdict {self.status['verdict']}" + (": " + "; ".join(self.status["reasons"]) if self.status["reasons"] else ""))
        self.say(f"status {self.output.reports / 'latest.json'}")
        return {"GREEN": 0, "MEASURED": 0, "RED": 1, "INCOMPLETE": 2}[self.status["verdict"]]


def main(argv=None, *, execute=None, sleep=time.sleep, log=print) -> int:
    args = build_parser().parse_args(argv)
    try:
        return Qualifier(args, execute=execute, sleep=sleep, log=log).run()
    except (OSError, RuntimeError, ValueError) as error:
        log(f"[qualify] error: {error}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
