"""Supervise a segmentation training campaign inside one GPU allocation: each run of the campaign file trains as its own
Slurm step on its share of the card, up to its decision epoch (the next doubling of its schedule), where it is stopped
the way train.py expects (SIGTERM: it saves at an optimizer step and exits 75) and its EMA snapshot is scored at fp32
on every renderer of the score set beside the snapshot of the previous doubling (eval.score, one call). The campaign's
rule decides from those scores: continue only when path-traced mIoU gains more than rule.pt_gain_pts or Raster or
real-time mIoU more than rule.other_gain_pts. A run continues to the next doubling while the rule says so and the
run's max_epoch allows; a first decision point (no earlier doubling) is scored and continues. A run's share of the
allocation (slices, cpus, workers, mem_gb in its entry, else the CAMPAIGN_RUN_* knobs) follows its randomization's
CPU cost; workers never change what a run learns (training.data draws every crop from the seed, epoch and view).
When a run finishes, its CPUs go one at a time to the CPU-starved runs (loader stall above
CAMPAIGN_REBALANCE_MIN_STALL) with the longest projected remaining time, each stopped with a save and resumed with the
larger share (CAMPAIGN_REBALANCE=0 keeps the shares fixed).

Hard stops (every running step is stopped, saving first, and the job exits 3): a training or scoring step that exits
with an error; more non-finite (skipped) optimizer steps in one epoch than CAMPAIGN_MAX_SKIPPED_PER_EPOCH; a run that
writes no epoch row and no checkpoint for its stall window (CAMPAIGN_STALL_FACTOR x its median epoch time, at least
CAMPAIGN_STALL_MIN_S), after a liveness probe; a rise of the card's uncorrected ECC count or a pending row remap.
Acceptance (that run stops alone, the others go on): its screen mIoU of the first trained renderer falls more than
CAMPAIGN_COLLAPSE_PTS below its value when the campaign started it, CAMPAIGN_COLLAPSE_SCREENS screens in a row.
Warnings (logged, nothing stops): a loader stall fraction above CAMPAIGN_MAX_LOADER_STALL for
CAMPAIGN_LOADER_STALL_EPOCHS epochs, and a median GPU utilization below CAMPAIGN_MIN_GPU_UTIL after warm-up.

Evidence under <root>: monitor/heartbeat.csv (one row per run and poll), monitor/gates.jsonl (every gate decision with
detected and configured values), monitor/ecc_start.json and ecc_end.json, monitor/summary.json, verdicts/<run>_e<epoch>
.json, eval/<run>_e<epoch>/ (eval.score's outputs) and logs/<run>_<kind>_<job>.log per step.

Usage inside the allocation, from the package root (sbatch/train_campaign_aws.sbatch runs it):
    python -m G2_benchmark.training.campaign <campaign.json>
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import time

CAMPAIGN_SCHEMA = "g3-seg-campaign-v1"
VERDICT_SCHEMA = "g3-seg-campaign-verdict-v1"
RULE_RENDERERS = ("pt", "raster", "rt")          # what a doubling rule judges unless its "renderers" name fewer
EXIT_HARD_STOP = 3
EXIT_INTERRUPTED = 75
TRAIN_SAVED = 75                                         # train.py's exit after a SIGTERM save
KILLED_EXITS = (137, 143, -9, -15)                       # srun after SIGKILL or SIGTERM of the step
ECC_FIELDS = ("uuid", "name", "utilization.gpu", "memory.used", "memory.total", "ecc.mode.current",
              "ecc.errors.corrected.volatile.total", "ecc.errors.uncorrected.volatile.total",
              "remapped_rows.uncorrectable", "remapped_rows.pending", "remapped_rows.failure")
HEARTBEAT_FIELDS = ("utc", "elapsed_s", "run", "state", "epoch", "target", "crops_per_s", "loader_stall_frac",
                    "skipped_steps", "screen_miou", "gpu_util_pct", "gpu_mem_used_mib", "ecc_corrected",
                    "ecc_uncorrected", "remap_pending", "load1", "mem_available_gib")


def knob(name: str, default, cast=float):
    return cast(os.environ.get(name, default))


POLL_S = knob("CAMPAIGN_POLL_S", 30)
START_STAGGER_S = knob("CAMPAIGN_START_STAGGER_S", 20)
STALL_FACTOR = knob("CAMPAIGN_STALL_FACTOR", 4)
STALL_MIN_S = knob("CAMPAIGN_STALL_MIN_S", 2400)
STOP_WAIT_S = knob("CAMPAIGN_STOP_WAIT_S", 1200)
STEP_START_S = knob("CAMPAIGN_STEP_START_S", 600)
MAX_SKIPPED_PER_EPOCH = knob("CAMPAIGN_MAX_SKIPPED_PER_EPOCH", 2, int)
COLLAPSE_PTS = knob("CAMPAIGN_COLLAPSE_PTS", 5.0)
COLLAPSE_SCREENS = knob("CAMPAIGN_COLLAPSE_SCREENS", 3, int)
MAX_LOADER_STALL = knob("CAMPAIGN_MAX_LOADER_STALL", 0.10)
LOADER_STALL_EPOCHS = knob("CAMPAIGN_LOADER_STALL_EPOCHS", 3, int)
MIN_GPU_UTIL = knob("CAMPAIGN_MIN_GPU_UTIL", 80.0)
GPU_WARMUP_S = knob("CAMPAIGN_GPU_WARMUP_S", 900)
GPU_WINDOW = knob("CAMPAIGN_GPU_WINDOW", 20, int)
WARN_REPEAT_S = knob("CAMPAIGN_WARN_REPEAT_S", 1800)
RUN_SLICES = knob("CAMPAIGN_RUN_SLICES", 3, int)
RUN_CPUS = knob("CAMPAIGN_RUN_CPUS", 6, int)
RUN_WORKERS = knob("CAMPAIGN_RUN_WORKERS", 6, int)
RUN_MEM_GB = knob("CAMPAIGN_RUN_MEM_GB", 16, int)
SCORE_CPUS = knob("CAMPAIGN_SCORE_CPUS", 4, int)
SCORE_WORKERS = knob("CAMPAIGN_SCORE_WORKERS", 4, int)
SCORE_MEM_GB = knob("CAMPAIGN_SCORE_MEM_GB", 8, int)
REBALANCE = knob("CAMPAIGN_REBALANCE", 1, int)
REBALANCE_MIN_STALL = knob("CAMPAIGN_REBALANCE_MIN_STALL", 0.10)
STEP_GRES = os.environ.get("CAMPAIGN_STEP_GRES", "shard:{slices}")
PYTHON = os.environ.get("TRAIN_PYTHON", sys.executable)
# The package root the campaign runs from, kept as a path. On the AWS lane a later job of the same pull request staged
# on the node re-creates the checkout, deleting the directory a running campaign sits in (39641's scoring step,
# 2026-11-06: "srun: error: getcwd failed"), so every step starts from this path again: in the copy now at it.
PACKAGE_ROOT = os.getcwd()


# ========================================================================================================
# PURE PARTS: THE DECISION RULE, SCORE READING AND GATES (tested on the CPU)
# ========================================================================================================
def rule_renderers(rule: dict) -> tuple[str, ...]:
    """The renderers a doubling rule judges: rule["renderers"] when it names them (a score set without path-traced
    views, such as one built on Christian's scene, is judged on Raster and real time), else all three."""
    names = tuple(rule.get("renderers", RULE_RENDERERS))
    if not names or set(names) - set(RULE_RENDERERS):
        raise ValueError(f"rule renderers must be among {RULE_RENDERERS}, not {list(names)}")
    return names


def decide(current: dict, previous: dict | None, rule: dict) -> dict:
    """The doubling rule on {renderer: mIoU fraction}: continue when PT gains more than pt_gain_pts or Raster or RT
    more than other_gain_pts (points of mIoU), over the renderers the rule judges (rule_renderers); a first decision
    point has no previous and continues."""
    if previous is None:
        return {"decision": "continue", "reason": "first decision point: scored, nothing earlier to compare",
                "gains_pts": {}, "passed": []}
    names = rule_renderers(rule)
    missing = (set(names) - set(current)) | (set(names) - set(previous))
    if missing:
        raise ValueError(f"scores lack renderers {sorted(missing)}")
    gains = {name: round(100.0 * (current[name] - previous[name]), 3) for name in names}
    pt_passed = "pt" in gains and gains["pt"] > rule["pt_gain_pts"]
    passed = [f"pt +{gains['pt']} > {rule['pt_gain_pts']}"] if pt_passed else []
    passed += [f"{name} +{gains[name]} > {rule['other_gain_pts']}" for name in ("raster", "rt")
               if name in gains and gains[name] > rule["other_gain_pts"]]
    if passed:
        return {"decision": "continue", "reason": "; ".join(passed), "gains_pts": gains, "passed": passed}
    if names == RULE_RENDERERS:
        reason = (f"no gain past the rule (pt {gains['pt']} <= {rule['pt_gain_pts']}, raster {gains['raster']} and rt "
                  f"{gains['rt']} <= {rule['other_gain_pts']})")
    else:
        reason = "no gain past the rule (" + ", ".join(
            f"{name} {gains[name]} <= {rule['pt_gain_pts'] if name == 'pt' else rule['other_gain_pts']}"
            for name in names) + ")"
    return {"decision": "stop", "reason": reason, "gains_pts": gains, "passed": []}


def read_scores(eval_root: Path, model_id: str, rule: dict) -> dict:
    """{renderer: value} of rule.metric (mask scope rule.mask_scope, subset rule.subset) for model_id from every
    summary.csv eval.score wrote under eval_root."""
    scores = {}
    for path in sorted(Path(eval_root).glob("**/summary.csv")):
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if (row["model_id"] == model_id and row["mask_scope"] == rule["mask_scope"]
                        and row["subset"] == rule["subset"] and row["metric_row"] == rule["metric"]
                        and row["renderer"] in ("pt", "raster", "rt") and row["iou"] not in ("", None)):
                    scores[row["renderer"]] = float(row["iou"])
    return scores


def collapsed(screens: list[float], start: float | None, drop_pts: float, count: int) -> bool:
    """True when the last count screens all lie more than drop_pts points below start."""
    if start is None or len(screens) < count:
        return False
    return all(value < start - drop_pts / 100.0 for value in screens[-count:])


def allocate(freed: int, runs: list[dict], min_stall: float) -> dict:
    """{run: extra CPUs} for freed CPUs: one at a time to the CPU-starved run (loader stall above min_stall) whose
    projected remaining time, remaining_s x cpus / (cpus + extra), is longest. runs: name, cpus, remaining_s, stall."""
    starved = [run for run in runs if run["stall"] is not None and run["stall"] > min_stall and run["remaining_s"] > 0]
    extra = {run["name"]: 0 for run in starved}
    for _ in range(max(0, int(freed)) if starved else 0):
        pick = max(starved, key=lambda run: run["remaining_s"] * run["cpus"] / (run["cpus"] + extra[run["name"]]))
        extra[pick["name"]] += 1
    return {name: count for name, count in extra.items() if count}


def stall_window(epoch_walls: list[float], factor: float, minimum: float) -> float:
    return max(minimum, factor * statistics.median(epoch_walls)) if epoch_walls else minimum


def next_target(epoch: int, doublings: list[int]) -> int | None:
    later = [value for value in sorted(doublings) if value > epoch]
    return later[0] if later else None


def previous_doubling(target: int, doublings: list[int]) -> int | None:
    earlier = [value for value in sorted(doublings) if value < target]
    return earlier[-1] if earlier else None


def step_wrote(log: Path, offset: int) -> bool:
    """True when the step's log holds a line past offset that srun itself did not write (its 'step creation
    temporarily disabled' lines while it waits for resources)."""
    if not log.exists():
        return False
    with log.open("rb") as stream:
        stream.seek(offset)
        tail = stream.read().decode("utf-8", "replace")
    return any(line.strip() and not line.startswith("srun:") for line in tail.splitlines())


def _float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


# ========================================================================================================
# THE CARD, THE HOST AND THE EVIDENCE FILES
# ========================================================================================================
def query_gpu() -> dict:
    """The granted card's identity, utilization, memory and ECC state (nvidia-smi); {} when it cannot be read."""
    out = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(ECC_FIELDS)}", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=False)
    lines = [line for line in out.stdout.splitlines() if line.strip()]
    if out.returncode != 0 or not lines:
        return {}
    return dict(zip(ECC_FIELDS, (value.strip() for value in lines[0].split(","))))


def host_state() -> tuple[float | None, float | None]:
    load = _float(Path("/proc/loadavg").read_text().split()[0]) if Path("/proc/loadavg").exists() else None
    available = None
    for line in Path("/proc/meminfo").read_text().splitlines() if Path("/proc/meminfo").exists() else []:
        if line.startswith("MemAvailable:"):
            available = round(int(line.split()[1]) / 2**20, 2)
    return load, available


def utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


class Evidence:
    """Append-only gates.jsonl and heartbeat.csv, flushed on every write."""

    def __init__(self, root: Path):
        self.dir = root / "monitor"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.heartbeat = self.dir / "heartbeat.csv"
        if not self.heartbeat.exists():
            with self.heartbeat.open("w", newline="", encoding="utf-8") as stream:
                csv.writer(stream).writerow(HEARTBEAT_FIELDS)
        self.warned: dict[str, float] = {}

    def gate(self, gate: str, decision: str, run: str | None = None, detected=None, configured=None,
             detail: str = "") -> None:
        record = {"utc": utc(), "gate": gate, "run": run, "decision": decision, "detected": detected,
                  "configured": configured, "detail": detail}
        with (self.dir / "gates.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(f"[campaign gate] {gate} run={run} decision={decision} detected={detected} configured={configured} "
              f"{detail}", flush=True)

    def warn_once(self, key: str, *args, **kwargs) -> None:
        if time.time() - self.warned.get(key, 0.0) >= WARN_REPEAT_S:
            self.warned[key] = time.time()
            self.gate(*args, **kwargs)

    def beat(self, rows: list[dict]) -> None:
        with self.heartbeat.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=HEARTBEAT_FIELDS, extrasaction="ignore")
            for row in rows:
                writer.writerow(row)

    def write(self, name: str, value) -> None:
        path = self.dir / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)


# ========================================================================================================
# ONE RUN
# ========================================================================================================
class Run:
    """One training run of the campaign: its step, its epochs.csv and its gates."""

    def __init__(self, campaign: dict, spec: dict, evidence: Evidence):
        self.campaign, self.spec, self.evidence = campaign, spec, evidence
        self.name = spec["name"]
        self.root = Path(campaign["root"])
        self.out = self.root / "models" / self.name
        self.target = int(spec["target"])
        self.max_epoch = int(spec.get("max_epoch", spec["target"]))
        # A run's own share of the allocation (its randomization's CPU cost differs), else the CAMPAIGN_RUN_* knobs.
        self.slices = int(spec.get("slices", RUN_SLICES))
        self.cpus = int(spec.get("cpus", RUN_CPUS))
        self.workers = int(spec.get("workers", RUN_WORKERS))
        self.mem_gb = int(spec.get("mem_gb", RUN_MEM_GB))
        self.restart_pending = False                     # stopped to resume with a larger CPU share
        self.state = "pending"
        self.proc: subprocess.Popen | None = None
        self.stop_sent_at: float | None = None
        self.started_at = time.time()
        self.log_bytes_at_launch, self.step_confirmed = 0, False
        self.rows = self._rows()
        self.seen = len(self.rows)
        screen = self.screen_key()
        prior = [_float(row.get(screen)) for row in self.rows if _float(row.get(screen)) is not None]
        self.screen_start = prior[-1] if prior else None
        self.screens: list[float] = []
        self.walls: list[float] = []
        self.stalled_epochs = 0
        self.verdicts: list[dict] = []

    def screen_key(self) -> str:
        return f"val_mIoU_8class_{self.campaign['train_renderers'][0]}"

    def _rows(self) -> list[dict]:
        path = self.out / "epochs.csv"
        if not path.is_file():
            return []
        with path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def epoch(self) -> int:
        return int(self.rows[-1]["epoch"]) if self.rows else 0

    def remaining_s(self) -> float:
        """Projected training time to the target at the recent epoch times (this campaign's, else the last row's)."""
        walls = self.walls[-5:] or [w for w in [_float(self.rows[-1].get("wall_s")) if self.rows else None] if w]
        return max(0, self.target - self.epoch()) * (statistics.median(walls) if walls else 0.0)

    def stall(self) -> float | None:
        return _float(self.rows[-1].get("loader_stall_frac")) if self.rows else None

    def last_progress(self) -> float:
        paths = [self.out / "epochs.csv", self.out / "ckpt_last.pt"]
        return max([self.started_at] + [path.stat().st_mtime for path in paths if path.exists()])

    def log(self, kind: str) -> Path:
        path = self.root / "logs" / f"{self.name}_{kind}_{os.environ.get('SLURM_JOB_ID', 'local')}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _launch(self, kind: str, slices: int, cpus: int, mem_gb: int, argv: list[str]) -> None:
        command = ["srun", "--exact", "--ntasks=1", f"--cpus-per-task={cpus}", f"--mem={mem_gb}G",
                   f"--gres={STEP_GRES.format(slices=slices)}", f"--job-name={kind}:{self.name}",
                   f"--chdir={PACKAGE_ROOT}", "--kill-on-bad-exit=1", *argv]
        stream = self.log(kind).open("a", encoding="utf-8")
        stream.write(f"[campaign] {utc()} {' '.join(command)}\n")
        stream.flush()
        self.log_bytes_at_launch, self.step_confirmed = self.log(kind).stat().st_size, False
        self.proc = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, cwd=PACKAGE_ROOT)
        self.started_at = time.time()
        print(f"[campaign] {self.name}: {kind} step pid={self.proc.pid} slices={slices} cpus={cpus} mem={mem_gb}G "
              f"epoch={self.epoch()} target={self.target} log={self.log(kind)}", flush=True)

    def start_training(self) -> None:
        argv = [PYTHON, "-u", "-B", "-m", "G2_benchmark.training.train", "--model", self.campaign["model"],
                "--dataset", self.campaign["dataset"], "--out", str(self.out), "--resume", "auto",
                "--workers", str(self.workers), *self.campaign.get("base_args", []), *self.spec.get("args", [])]
        for key, flag in (("cache_root", "--cache-root"), ("g2_root", "--g2-root")):
            if self.campaign.get(key):
                argv += [flag, str(self.campaign[key])]
        self.state, self.stop_sent_at = "training", None
        self._launch("train", self.slices, self.cpus, self.mem_gb, argv)

    def snapshot(self, epoch: int) -> Path:
        return self.out / "snapshots" / f"epoch_{epoch:03d}_ema.pt"

    def tag(self, epoch: int) -> str:
        return f"{self.name}_e{epoch:03d}"

    def eval_root(self) -> Path:
        return self.root / "eval" / self.tag(self.target)

    def start_scoring(self) -> None:
        previous = previous_doubling(self.target, self.campaign["doublings"])
        models = [f"{self.campaign['model']}:{self.tag(self.target)}={self.snapshot(self.target)}"]
        if previous is not None:
            models.append(f"{self.campaign['model']}:{self.tag(previous)}={self.snapshot(previous)}")
        missing = [spec.split("=", 1)[1] for spec in models if not Path(spec.split("=", 1)[1]).is_file()]
        if missing:
            raise FileNotFoundError(f"{self.name}: snapshots to score are missing: {missing}")
        argv = [PYTHON, "-u", "-B", "-m", "G2_benchmark.eval.score", "--dataset", self.campaign["dataset"],
                "--eval-set", self.campaign["score_set"], "--models", *models, "--eval-root", str(self.eval_root()),
                "--workers", str(SCORE_WORKERS)]
        self.state = "scoring"
        self._launch("score", self.slices, min(SCORE_CPUS, self.cpus), SCORE_MEM_GB, argv)

    def signal_stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None and self.stop_sent_at is None:
            self.proc.send_signal(signal.SIGTERM)
            self.stop_sent_at = time.time()
            print(f"[campaign] {self.name}: SIGTERM to its {self.state} step at epoch {self.epoch()}", flush=True)

    def finish_verdict(self) -> dict:
        rule = self.campaign["rule"]
        current = read_scores(self.eval_root(), f"{self.campaign['model']}/{self.tag(self.target)}", rule)
        previous_epoch = previous_doubling(self.target, self.campaign["doublings"])
        previous = (read_scores(self.eval_root(), f"{self.campaign['model']}/{self.tag(previous_epoch)}", rule)
                    if previous_epoch is not None else None)
        judged = set(rule_renderers(rule))
        if not judged <= set(current) or (previous is not None and not judged <= set(previous)):
            raise ValueError(f"{self.name}: scores incomplete (current {current}, previous {previous})")
        result = decide(current, previous, rule)
        verdict = {"schema": VERDICT_SCHEMA, "utc": utc(), "run": self.name, "epoch": self.target,
                   "previous_epoch": previous_epoch, "rule": rule, "current": current, "previous": previous,
                   **result, "eval_root": str(self.eval_root()), "job": os.environ.get("SLURM_JOB_ID")}
        path = self.root / "verdicts" / f"{self.tag(self.target)}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
        self.verdicts.append(verdict)
        self.evidence.gate("doubling_rule", result["decision"], self.name, detected=result["gains_pts"] or current,
                           configured={key: rule[key] for key in ("pt_gain_pts", "other_gain_pts")},
                           detail=result["reason"])
        return verdict

    # ----------------------------------------------------------------------------------------------------
    def new_rows(self) -> list[dict]:
        self.rows = self._rows()
        fresh = self.rows[self.seen:]
        self.seen = len(self.rows)
        return fresh

    def check_rows(self, fresh: list[dict], previous_skipped: int) -> str | None:
        """Gates on newly written epoch rows; returns 'error', 'acceptance' or None."""
        skipped = previous_skipped
        for row in fresh:
            wall = _float(row.get("wall_s"))
            if wall:
                self.walls.append(wall)
            now_skipped = int(_float(row.get("skipped_steps")) or 0)
            if now_skipped - skipped > MAX_SKIPPED_PER_EPOCH:
                self.evidence.gate("nonfinite_steps", "stop_all", self.name, detected=now_skipped - skipped,
                                   configured=MAX_SKIPPED_PER_EPOCH, detail=f"epoch {row['epoch']}")
                return "error"
            skipped = now_skipped
            stall = _float(row.get("loader_stall_frac"))
            self.stalled_epochs = self.stalled_epochs + 1 if stall is not None and stall > MAX_LOADER_STALL else 0
            if self.stalled_epochs >= LOADER_STALL_EPOCHS:
                self.evidence.warn_once(f"stall:{self.name}", "loader_stall", "warn", self.name, detected=stall,
                                        configured=MAX_LOADER_STALL,
                                        detail=f"{self.stalled_epochs} epochs; raise CAMPAIGN_RUN_WORKERS/CPUS")
            screen = _float(row.get(self.screen_key()))
            if screen is not None:
                self.screens.append(screen)
                if self.screen_start is None:
                    self.screen_start = screen
                if collapsed(self.screens, self.screen_start, COLLAPSE_PTS, COLLAPSE_SCREENS):
                    self.evidence.gate("screen_collapse", "stop_run", self.name, detected=self.screens[-COLLAPSE_SCREENS:],
                                       configured={"start": self.screen_start, "drop_pts": COLLAPSE_PTS,
                                                   "screens": COLLAPSE_SCREENS}, detail=f"epoch {row['epoch']}")
                    return "acceptance"
        return None

    def heartbeat(self, base: dict) -> dict:
        last = self.rows[-1] if self.rows else {}
        return {**base, "run": self.name, "state": self.state, "epoch": self.epoch(), "target": self.target,
                "crops_per_s": last.get("crops_per_s"), "loader_stall_frac": last.get("loader_stall_frac"),
                "skipped_steps": last.get("skipped_steps"), "screen_miou": self.screens[-1] if self.screens else None}


# ========================================================================================================
# THE CAMPAIGN LOOP
# ========================================================================================================
class Campaign:
    def __init__(self, path: Path):
        self.path = path
        self.spec = json.loads(path.read_text(encoding="utf-8"))
        if self.spec.get("schema") != CAMPAIGN_SCHEMA:
            raise ValueError(f"{path} is not a {CAMPAIGN_SCHEMA} campaign")
        self.root = Path(self.spec["root"])
        self.evidence = Evidence(self.root)
        self.runs = [Run(self.spec, run, self.evidence) for run in self.spec["runs"]]
        self.started = time.time()
        self.interrupted = False
        self.error: str | None = None
        self.gpu_utils: list[float] = []
        self.free_cpus = 0                              # CPUs of finished runs not yet given to running ones
        self.ecc_start = query_gpu()
        signal.signal(signal.SIGTERM, self._on_term)

    def _on_term(self, signum, frame) -> None:
        print(f"[campaign] signal {signum}: stopping every step (each saves first)", flush=True)
        self.interrupted = True

    def resume_state(self, run: Run) -> None:
        """Where a (re)started campaign picks a run up: its verdict if one exists, else scoring or training."""
        while True:
            verdict = self.root / "verdicts" / f"{run.tag(run.target)}.json"
            if verdict.is_file():
                record = json.loads(verdict.read_text(encoding="utf-8"))
                run.verdicts.append(record)
                following = next_target(run.target, self.spec["doublings"])
                if record["decision"] == "continue" and following is not None and following <= run.max_epoch:
                    run.target = following
                    continue
                run.state = "done"
                return
            if run.epoch() >= run.target and run.snapshot(run.target).is_file():
                run.start_scoring()
            else:
                run.start_training()
            return

    def check_ecc(self) -> dict:
        now = query_gpu()
        if not now:
            self.evidence.warn_once("ecc:unread", "ecc", "warn", detail="nvidia-smi gave no reading")
            return now
        for key in ("ecc.errors.uncorrected.volatile.total", "remapped_rows.uncorrectable"):
            before, after = _float(self.ecc_start.get(key)), _float(now.get(key))
            if before is not None and after is not None and after > before:
                self.evidence.gate("ecc", "stop_all", detected={key: after}, configured={key: before},
                                   detail=f"card {now.get('uuid')}: outputs after the last clean checkpoint are suspect")
                self.error = "ecc"
        if str(now.get("remapped_rows.pending", "")).strip().lower() in ("yes", "1", "true"):
            self.evidence.gate("ecc", "stop_all", detected={"remapped_rows.pending": now["remapped_rows.pending"]},
                               configured={"remapped_rows.pending": "No"}, detail="a pending remap needs a GPU reset")
            self.error = "ecc"
        util = _float(now.get("utilization.gpu"))
        if util is not None:
            self.gpu_utils.append(util)
            window = self.gpu_utils[-GPU_WINDOW:]
            if (time.time() - self.started > GPU_WARMUP_S and len(window) == GPU_WINDOW
                    and statistics.median(window) < MIN_GPU_UTIL):
                self.evidence.warn_once("gpu:util", "gpu_utilization", "warn", detected=statistics.median(window),
                                        configured=MIN_GPU_UTIL, detail=f"median of the last {GPU_WINDOW} polls")
        return now

    def release(self, run: Run) -> None:
        """A finished run's CPUs go to the running ones (allocate): each run given more is stopped with a save and
        resumed with the larger share and as many more loader workers."""
        self.free_cpus += run.cpus
        if not REBALANCE:
            return
        running = [r for r in self.runs if r.state == "training" and r.stop_sent_at is None]
        extra = allocate(self.free_cpus, [{"name": r.name, "cpus": r.cpus, "remaining_s": r.remaining_s(),
                                           "stall": r.stall()} for r in running], REBALANCE_MIN_STALL)
        for r in running:
            if extra.get(r.name):
                before = (r.cpus, r.workers)
                r.cpus += extra[r.name]
                r.workers += extra[r.name]
                self.free_cpus -= extra[r.name]
                r.restart_pending = True
                r.signal_stop()
                self.evidence.gate("rebalance", "pass", r.name, detected={"cpus": r.cpus, "workers": r.workers},
                                   configured={"cpus": before[0], "workers": before[1]},
                                   detail=f"{run.name} finished; stall {r.stall()}, about {round(r.remaining_s())} s left")
        self.evidence.write("shares.json", {"runs": {r.name: {"slices": r.slices, "cpus": r.cpus, "workers": r.workers,
                                                              "mem_gb": r.mem_gb, "state": r.state} for r in self.runs},
                                            "free_cpus": self.free_cpus, "utc": utc()})

    def step(self, run: Run) -> None:
        """Advance one run by one poll: gates on its new rows, its stop at target, its step's end, its liveness."""
        if run.state in ("done", "failed", "error"):
            return
        before = run.state
        self._step(run)
        if before not in ("done", "failed") and run.state in ("done", "failed"):
            self.release(run)

    def _step(self, run: Run) -> None:
        previous_skipped = int(_float(run.rows[-1].get("skipped_steps")) or 0) if run.rows else 0
        fresh = run.new_rows() if run.state == "training" else []
        outcome = run.check_rows(fresh, previous_skipped)
        if outcome == "error":
            self.error = f"{run.name}: gate"
            return
        if outcome == "acceptance":
            run.signal_stop()
            run.state = "failing"
        if run.state == "training" and run.epoch() >= run.target:
            print(f"[campaign] {run.name}: epoch {run.epoch()} reached target {run.target}", flush=True)
            run.signal_stop()
        code = run.proc.poll() if run.proc is not None else None
        if code is None:
            self.liveness(run)
            return
        if run.state == "failing":
            run.state = "failed"
            print(f"[campaign] {run.name}: stopped on its acceptance gate (exit {code}) at epoch {run.epoch()}",
                  flush=True)
            return
        if run.state == "training":
            # srun ends the step when it gets our SIGTERM: the trainer gets SIGTERM and, unless it saves and exits
            # within the cluster's KillWait (about 30 s, longer while it finishes an epoch), SIGKILL (srun exits 137).
            # After our own stop request that costs at most the steps since its last ckpt_last.pt (written every
            # epoch), and nothing at a target whose snapshot is on disk.
            stopped = run.stop_sent_at is not None
            killed = stopped and code in KILLED_EXITS
            if stopped and (code in (0, TRAIN_SAVED) or killed) and run.restart_pending and run.epoch() < run.target:
                run.restart_pending = False
                how = f"killed (exit {code}) after the stop, resuming from its last checkpoint" if killed else "saved"
                print(f"[campaign] {run.name}: {how} at epoch {run.epoch()}; resuming with {run.cpus} CPUs and "
                      f"{run.workers} workers", flush=True)
                run.start_training()
                return
            if stopped and (code in (0, TRAIN_SAVED) or (killed and run.snapshot(run.target).is_file())):
                run.restart_pending = False
                self.evidence.gate("target", "pass", run.name, detected=run.epoch(), configured=run.target,
                                   detail=(f"training killed (exit {code}) after the stop request; its epoch "
                                           f"{run.target} snapshot is on disk") if killed
                                   else f"training saved and exited {code}")
                run.start_scoring()
                return
            self.evidence.gate("training_step", "stop_all", run.name, detected=code, configured=[0, TRAIN_SAVED],
                               detail=(f"exited at epoch {run.epoch()} after the stop request without its epoch "
                                       f"{run.target} snapshot" if stopped
                                       else f"exited at epoch {run.epoch()} without a stop request")
                               + f"; see {run.log('train')}")
            self.error = f"{run.name}: training exit {code}"
            run.state = "error"
            return
        if run.state == "scoring":
            if code != 0:
                self.evidence.gate("scoring_step", "stop_all", run.name, detected=code, configured=0,
                                   detail=f"see {run.log('score')}")
                self.error = f"{run.name}: scoring exit {code}"
                run.state = "error"
                return
            verdict = run.finish_verdict()
            following = next_target(run.target, self.spec["doublings"])
            if verdict["decision"] == "continue" and following is not None and following <= run.max_epoch:
                run.target = following
                run.start_training()
            else:
                run.state = "done"
                why = "rule says stop" if verdict["decision"] == "stop" else f"max_epoch {run.max_epoch} reached"
                print(f"[campaign] {run.name}: done at epoch {verdict['epoch']} ({why})", flush=True)

    def liveness(self, run: Run) -> None:
        window = stall_window(run.walls, STALL_FACTOR, STALL_MIN_S)
        if run.stop_sent_at is not None:
            age = time.time() - run.stop_sent_at
            if age > STOP_WAIT_S:
                self.evidence.gate("stop_wait", "stop_all", run.name, detected=round(age), configured=STOP_WAIT_S,
                                   detail=f"step pid {run.proc.pid} still alive after SIGTERM")
                self.error = f"{run.name}: no exit after SIGTERM"
            return
        if run.state not in ("training", "scoring"):
            return
        log = run.log("train" if run.state == "training" else "score")
        since = time.time() - run.started_at
        if not run.step_confirmed:
            run.step_confirmed = step_wrote(log, run.log_bytes_at_launch)
        if since > STEP_START_S and not run.step_confirmed:
            self.evidence.gate("step_start", "stop_all", run.name, detected=round(since), configured=STEP_START_S,
                               detail=f"its {run.state} step wrote nothing; srun may be waiting for resources")
            self.error = f"{run.name}: step did not start"
            return
        if run.state == "training":
            idle = time.time() - run.last_progress()
        else:
            window = STALL_MIN_S
            idle = time.time() - max(run.started_at, log.stat().st_mtime if log.exists() else 0.0)
        if idle <= window:
            return
        gpu = query_gpu()
        probe = {"step_alive": run.proc.poll() is None, "gpu_util": gpu.get("utilization.gpu"),
                 "log_age_s": round(time.time() - log.stat().st_mtime) if log.exists() else None,
                 "epoch": run.epoch()}
        self.evidence.gate("stall", "stop_all", run.name, detected=round(idle), configured=round(window),
                           detail=f"liveness probe {json.dumps(probe)}")
        self.error = f"{run.name}: stalled"

    def stop_all(self) -> None:
        for run in self.runs:
            run.signal_stop()
        deadline = time.time() + STOP_WAIT_S
        while time.time() < deadline and any(r.proc is not None and r.proc.poll() is None for r in self.runs):
            time.sleep(min(POLL_S, 10))
        alive = [r.name for r in self.runs if r.proc is not None and r.proc.poll() is None]
        if alive:
            print(f"[campaign] steps still alive after {STOP_WAIT_S:.0f}s: {alive}; the job's end stops them", flush=True)

    def summary(self, code: int) -> dict:
        ecc_end = query_gpu()
        self.evidence.write("ecc_end.json", ecc_end)
        return {"schema": "g3-seg-campaign-summary-v1", "utc": utc(), "job": os.environ.get("SLURM_JOB_ID"),
                "exit": code, "error": self.error, "interrupted": self.interrupted,
                "elapsed_s": round(time.time() - self.started), "ecc_start": self.ecc_start, "ecc_end": ecc_end,
                "runs": [{"name": r.name, "state": r.state, "epoch": r.epoch(), "target": r.target,
                          "max_epoch": r.max_epoch, "verdicts": [{k: v.get(k) for k in ("epoch", "decision",
                                                                                         "gains_pts", "current")}
                                                                 for v in r.verdicts]} for r in self.runs]}

    def run(self) -> int:
        shares = {r.name: {"slices": r.slices, "cpus": r.cpus, "workers": r.workers, "mem_gb": r.mem_gb}
                  for r in self.runs}
        print(f"[campaign] {self.path} root={self.root} shares={json.dumps(shares)} score_cpus<={SCORE_CPUS} "
              f"poll={POLL_S}s card={self.ecc_start.get('name')} {self.ecc_start.get('uuid')}", flush=True)
        self.evidence.write("shares.json", {"runs": shares, "score_cpus": SCORE_CPUS, "score_workers": SCORE_WORKERS,
                                            "job_cpus": os.environ.get("SLURM_CPUS_ON_NODE"),
                                            "job_gres": os.environ.get("SLURM_JOB_GRES")})
        self.evidence.write("ecc_start.json", self.ecc_start)
        for index, run in enumerate(self.runs):
            if index:
                time.sleep(START_STAGGER_S)
            self.resume_state(run)
        for run in self.runs:
            if run.state in ("done", "failed"):
                self.release(run)
        while not self.interrupted and self.error is None:
            if all(run.state in ("done", "failed", "error") for run in self.runs):
                break
            gpu = self.check_ecc()
            for run in self.runs:
                if self.error is None:
                    self.step(run)
            load, available = host_state()
            base = {"utc": utc(), "elapsed_s": round(time.time() - self.started),
                    "gpu_util_pct": gpu.get("utilization.gpu"), "gpu_mem_used_mib": gpu.get("memory.used"),
                    "ecc_corrected": gpu.get("ecc.errors.corrected.volatile.total"),
                    "ecc_uncorrected": gpu.get("ecc.errors.uncorrected.volatile.total"),
                    "remap_pending": gpu.get("remapped_rows.pending"), "load1": load,
                    "mem_available_gib": available}
            self.evidence.beat([run.heartbeat(base) for run in self.runs])
            if self.error is None and not self.interrupted:
                time.sleep(POLL_S)
        code = 0
        if self.error is not None or self.interrupted:
            self.stop_all()
            code = EXIT_HARD_STOP if self.error is not None else EXIT_INTERRUPTED
        summary = self.summary(code)
        self.evidence.write("summary.json", summary)
        print(f"[campaign] end exit={code} error={self.error} runs="
              f"{[(r['name'], r['state'], r['epoch']) for r in summary['runs']]}", flush=True)
        return code


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 1:
        print("usage: python -m G2_benchmark.training.campaign <campaign.json>", file=sys.stderr)
        return 64
    return Campaign(Path(argv[0])).run()


if __name__ == "__main__":
    sys.exit(main())
