"""Log Factory performance or a completed split-registry evidence summary to MLflow.

Post-hoc: run this after a sbatch Factory job finishes, in the jwst-base conda env,
which has mlflow installed (the Isaac Sim container does not). Reads the run's own
manifest and log rather than re-deriving anything, per the anti-hallucination rule
that every number traces to a stored artifact.

Credentials (MLFLOW_TRACKING_USERNAME/PASSWORD, the same as your JupyterHub login)
must already be exported in this shell. Absent credentials are reported plainly,
never faked, matching digital_twin/src/dtlib/mlflow_run.py's Tracker pattern
(copied and adapted here, not imported, since digital_twin/ is a frozen tree).
"""
import hashlib
from collections import Counter

import argparse  # CLI for run dir, slurm job id, optional byte-identity report
import json  # read manifests and the byte-identity report
import os  # credential and tracking-URI env vars
import re  # pull the GPU device string out of the run's own log
import subprocess  # sacct for authoritative wall-clock elapsed
from pathlib import Path  # filesystem paths

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://jwst-ws:5000")
GPU_LINE_PATTERN = re.compile(r'"cuda:0"\s*:\s*"([^"]+)"')


class Tracker:
    """A tracking session that reports plainly when tracking is off rather than pretending it is on."""

    def __init__(self, experiment, enabled, reason, run_id="", client=None):
        self.experiment = experiment
        self.enabled = enabled
        self.reason = reason
        self.run_id = run_id
        self._client = client

    @classmethod
    def open(cls, experiment_name, tags=None):
        experiment = f"benchmark/{experiment_name}"
        if not os.environ.get("MLFLOW_TRACKING_USERNAME"):
            return cls(experiment=experiment, enabled=False, reason="credentials_absent")
        try:
            import mlflow  # noqa: PLC0415

            mlflow.set_tracking_uri(TRACKING_URI)
            mlflow.set_experiment(experiment)
            active = mlflow.start_run(tags=tags or {})
        except Exception as exc:  # noqa: BLE001 - unreachable server must not crash the caller
            return cls(experiment=experiment, enabled=False, reason=f"server_unreachable:{type(exc).__name__}")
        return cls(experiment=experiment, enabled=True, reason="tracking_on", run_id=active.info.run_id, client=mlflow)

    def params(self, values):
        if self.enabled:
            self._client.log_params({k: str(v)[:500] for k, v in values.items()})

    def metrics(self, values):
        if self.enabled:
            self._client.log_metrics({k: float(v) for k, v in values.items()})

    def artifact(self, path):
        if self.enabled and path.exists():
            self._client.log_artifact(str(path))

    def close(self, status="FINISHED"):
        if self.enabled:
            self._client.end_run(status=status)


def sacct_elapsed_seconds(job_id):
    """Return a Slurm job's Elapsed as seconds, read from sacct, the authoritative wall-clock source."""
    result = subprocess.run(
        ["sacct", "-j", str(job_id), "--format=Elapsed", "--noheader", "--parsable2"],
        capture_output=True,
        text=True,
        check=True,
    )
    first_line = result.stdout.strip().splitlines()[0]
    parts = [int(p) for p in first_line.split(":")]
    while len(parts) < 3:
        parts.insert(0, 0)
    hours, minutes, seconds = parts[-3:]
    return hours * 3600 + minutes * 60 + seconds


def gpu_device_from_log(log_path):
    """Pull the cuda:0 device string the Factory's own startup print already contains."""
    if log_path is None or not log_path.exists():
        return "unknown"
    with open(log_path, "r", errors="replace") as f:
        for line in f:
            match = GPU_LINE_PATTERN.search(line)
            if match:
                return match.group(1)
    return "unknown"


def gpu_utilization_summary(samples_path):
    """Return mean/max GPU utilization and memory from a sampler JSONL file, or None if not given."""
    if samples_path is None:
        return None
    if not samples_path.exists():
        print(f"[mlflow-log] --gpu-samples given but not found at {samples_path}, treating as not sampled")
        return None
    with open(samples_path) as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if not rows:
        print(f"[mlflow-log] --gpu-samples file {samples_path} is empty, treating as not sampled")
        return None
    utilizations = [row["utilization_pct"] for row in rows]
    memory_used = [row["memory_used_mib"] for row in rows]
    return {
        "sample_count": len(rows),
        "utilization_pct_mean": sum(utilizations) / len(utilizations),
        "utilization_pct_max": max(utilizations),
        "memory_used_mib_mean": sum(memory_used) / len(memory_used),
        "memory_used_mib_max": max(memory_used),
    }


def directory_bytes(path):
    """Total size in bytes of every regular file directly under a directory."""
    return sum(p.stat().st_size for p in path.iterdir() if p.is_file())


def latest_run_dir(dev_output_root):
    """Return the most recently modified finished run directory under a dev output root."""
    candidates = [
        p for p in sorted(
            dev_output_root.glob("experiments/*/runs/run_*"),
            key=lambda p: p.stat().st_mtime,
        )
        if (p / "run_manifest.json").exists()
    ]
    if not candidates:
        raise FileNotFoundError(f"no finished runs found under {dev_output_root}/experiments/*/runs/")
    return candidates[-1]


def split_evidence_summary(root, settings_path, git_commit, job_id):
    """Read existing receipts only; do not decode data, rerun validators or claim acceptance."""
    root, settings_path = Path(root).resolve(), Path(settings_path).resolve()
    reports = {}
    def read(relative):
        path = root / relative
        raw = path.read_bytes()
        reports[relative] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)
    registry = read("initial/compiled_registry.json")
    collection = read("initial/generated_collection_verified.json")
    negative = read("initial/image-negative-controls/negative_evidence.json")
    cache = read("initial/cache-controls/cache_evidence.json")
    consumers = [read(str(p.relative_to(root))) for p in sorted(root.glob("generation-*/consumer_evidence.json"))]
    audit_paths = sorted(root.glob("initial/image-audit-final-*/image_audit.json"))
    audit_paths.append(root / "initial/generated-image-audit/image_audit.json")
    audits = [read(str(p.relative_to(root))) for p in audit_paths]
    if not consumers or len(audits) < 2:
        raise ValueError("Incomplete split evidence")
    if any(str(r.get("job_id")) != str(job_id) for r in [negative, cache, *consumers, *audits]):
        raise ValueError("Evidence job identity mismatch")
    if collection["audit"]["status"] != "pass" or any(r["status"] != "pass" for r in [negative, cache, *consumers]):
        raise ValueError("Incomplete or failed structural evidence")
    settings_raw = settings_path.read_bytes()
    settings = json.loads(settings_raw)
    catalogue_hash = hashlib.sha256(json.dumps(settings["catalogue"], sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    if registry["catalogue_sha256"] != catalogue_hash or registry["policy"] != settings["policy"]:
        raise ValueError("Settings do not match compiled registry")
    if not re.fullmatch(r"[0-9a-f]{40}", git_commit):
        raise ValueError("Use the full producing git commit")
    params = {"git_commit": git_commit, "job_id": str(job_id),
              "settings_sha256": hashlib.sha256(settings_raw).hexdigest(),
              "registry_id": registry["registry_id"], "policy_status": registry["policy"]["status"],
              "evidence_root": str(root), "acceptance": "not_claimed",
              "logger_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    metrics = {"families": len(registry["families"]), "records": len(collection["records"]),
               "images": len(collection["images"]), "consumer_proofs": len(consumers),
               "cache_controls": len(cache["checks"]), "leakage_controls": len(negative["checks"]),
               "upstream_quality_failures": sum(r["upstream_validation"].get("nominal_validator_exit") != 0 for r in consumers)}
    counts = Counter(f["role"] for f in registry["families"])
    metrics.update({f"families_{role}": counts[role] for role in ("train", "validation", "final_hidden", "quarantine", "roman_quarantine")})
    for path, report in zip(audit_paths, audits):
        prefix = "generated" if path.parent.name == "generated-image-audit" else f"pilot_batch_{report['batch_size']}"
        for key in ("images", "near_duplicate_pairs", "cross_split_candidates", "exact_duplicate_groups", "cross_split_exact_groups", "elapsed_seconds", "peak_gpu_bytes", "descriptor_side", "threshold"):
            metrics[f"{prefix}_{key}"] = report[key]
        metrics[f"{prefix}_filename_findings"] = len(report["filename_findings"])
    return {"schema_version": "split_tracking_summary_v1", "params": params, "metrics": metrics,
            "audit_statuses": {str(p.relative_to(root)): r["status"] for p, r in zip(audit_paths, audits)},
            "report_sha256": reports,
            "scope": "Searchable copy of retained evidence summaries; no validation or owner acceptance inferred"}


def log_split_evidence(root, settings_path, git_commit, job_id, receipt_path):
    """Best-effort tracking with a local receipt; no mutation of source evidence."""
    receipt_path = Path(receipt_path)
    summary = split_evidence_summary(root, settings_path, git_commit, job_id)
    identity = hashlib.sha256(json.dumps(summary, sort_keys=True).encode()).hexdigest()
    if receipt_path.exists():
        previous = json.loads(receipt_path.read_text())
        if previous.get("identity") != identity:
            raise ValueError("Tracking receipt belongs to different evidence")
        if previous.get("status") == "logged":
            print(f"[mlflow-log] summary already tracked run_id={previous['run_id']}")
            return previous
    receipt = {"identity": identity, "summary": summary, "status": "not_tracked", "run_id": None}
    tracker = None
    try:
        if os.environ.get("MLFLOW_ENABLED", "1") != "1":
            receipt["reason"] = "disabled"
        else:
            # Reuse training credentials without shell evaluation or printing secret values.
            auth = Path.home() / ".mlflow_auth"
            if auth.is_file():
                for raw in auth.read_text().splitlines():
                    if raw and not raw.lstrip().startswith("#") and "=" in raw:
                        key, value = raw.split("=", 1)
                        if key.strip() in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD"):
                            os.environ.setdefault(key.strip(), value)
            if TRACKING_URI.startswith(("http://", "https://")) and not all(os.environ.get(k) for k in ("MLFLOW_TRACKING_USERNAME", "MLFLOW_TRACKING_PASSWORD")):
                receipt["reason"] = "credentials_absent"
            else:
                tracker = Tracker.open("split-registry", tags={"git_commit": git_commit, "job_id": str(job_id), "evidence_identity": identity, "acceptance": "not_claimed"})
                receipt["run_id"] = tracker.run_id or None
                if not tracker.enabled:
                    receipt["reason"] = tracker.reason
                else:
                    tracker.params(summary["params"])
                    tracker.metrics(summary["metrics"])
                    # Upload only a compact summary, never raw captures or hidden labels.
                    import tempfile
                    with tempfile.TemporaryDirectory(prefix="split-tracking-") as tmp:
                        artifact = Path(tmp) / "split_summary.json"
                        artifact.write_text(json.dumps(summary, indent=2) + "\n")
                        tracker.artifact(artifact)
                    tracker.close()
                    receipt.update(status="logged", reason="tracking_on")
    except Exception as error:
        # Connection errors can contain credentials; record the type only.
        receipt.update(status="failed", reason=type(error).__name__)
        if tracker and tracker.enabled:
            try:
                tracker.close("FAILED")
            except Exception:
                pass
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = receipt_path.with_suffix(receipt_path.suffix + ".tmp")
    temporary.write_text(json.dumps(receipt, indent=2) + "\n")
    temporary.replace(receipt_path)
    print(f"[mlflow-log] split summary status={receipt['status']} reason={receipt['reason']} receipt={receipt_path}")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path, nargs="?", default=None, help="run directory containing run_manifest.json and dataset/; omit and pass --latest instead")
    parser.add_argument("--latest", action="store_true", help="use the most recently finished dev run instead of naming one explicitly")
    parser.add_argument(
        "--dev-output-root",
        type=Path,
        default=Path(os.environ.get("FACTORY_DEV_OUTPUT_ROOT", "/data/groups/benchmark/runs")),
        help="where --latest searches for runs",
    )
    parser.add_argument("--job-id", type=int, required=True, help="Slurm job id that produced this run")
    parser.add_argument("--log-file", type=Path, default=None, help="the job's factory_slurm_<id>.log; auto-derived from --job-id if omitted")
    parser.add_argument("--byte-identity-report", type=Path, default=None, help="JSON report from run_byte_identity.py, if one exists for this run")
    parser.add_argument("--gpu-samples", type=Path, default=None, help="JSONL from sample_gpu_utilization.py, if it was run")
    parser.add_argument("--split-evidence", type=Path, help="completed split evidence root; mutually exclusive with Factory run arguments")
    parser.add_argument("--settings", type=Path, help="settings snapshot used by the evidence run")
    parser.add_argument("--git-commit", help="full producing commit, captured when evidence starts")
    parser.add_argument("--receipt", type=Path, help="new tracking receipt outside retained read-only evidence")
    args = parser.parse_args()
    if args.split_evidence:
        if args.run_root or args.latest or args.log_file or args.byte_identity_report or args.gpu_samples:
            parser.error("--split-evidence cannot be combined with Factory run arguments")
        if not all((args.settings, args.git_commit, args.receipt)):
            parser.error("--split-evidence requires --settings, --git-commit and --receipt")
        log_split_evidence(args.split_evidence, args.settings, args.git_commit, args.job_id, args.receipt)
        return
    if any((args.settings, args.git_commit, args.receipt)):
        parser.error("--settings, --git-commit and --receipt require --split-evidence")

    if args.run_root is None:
        if not args.latest:
            raise SystemExit("pass either a run directory or --latest")
        args.run_root = latest_run_dir(args.dev_output_root)
        print(f"[mlflow-log] --latest resolved to {args.run_root}")

    if args.log_file is None:
        project_root = Path(os.environ.get("FACTORY_PROJECT_ROOT", "/data/groups/benchmark/synthetic_data_factory"))
        args.log_file = project_root / "output" / f"factory_slurm_{args.job_id}.log"
        print(f"[mlflow-log] --log-file auto-derived as {args.log_file}")

    run_manifest_path = args.run_root / "run_manifest.json"
    dataset_dir = args.run_root / "dataset"

    print(f"[mlflow-log] run_root={args.run_root} job_id={args.job_id}")

    if not run_manifest_path.exists():
        raise FileNotFoundError(f"no run_manifest.json under {args.run_root}")
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"no dataset/ under {args.run_root}")

    with open(run_manifest_path) as f:
        run_manifest = json.load(f)

    experiment_manifest_path = Path(run_manifest["experiment_directory"]) / "experiment_manifest.json"
    with open(experiment_manifest_path) as f:
        experiment_manifest = json.load(f)

    manifest = {
        "experiment_name": experiment_manifest["experiment_name"],
        "experiment_id": run_manifest["experiment_id"],
        "seed": run_manifest["seed"],
        "config": {"sha256": run_manifest["config_sha256"]},
        "scene": {"sha256": run_manifest["scene_sha256"]},
    }

    frame_files = sorted(dataset_dir.glob("depth_*.npy"))
    frame_count = len(frame_files)
    if frame_count == 0:
        raise RuntimeError(f"no depth_*.npy frames found under {dataset_dir}, cannot compute throughput")

    elapsed_seconds = sacct_elapsed_seconds(args.job_id)
    total_bytes = directory_bytes(dataset_dir)
    gpu_device = gpu_device_from_log(args.log_file)
    gpu_utilization = gpu_utilization_summary(args.gpu_samples)

    frames_per_second = frame_count / elapsed_seconds if elapsed_seconds else 0.0
    bytes_per_frame = total_bytes / frame_count

    print(
        f"[mlflow-log] frames={frame_count} elapsed_s={elapsed_seconds} "
        f"frames_per_s={frames_per_second:.4f} bytes_per_frame={bytes_per_frame:.0f} "
        f"gpu={gpu_device}"
    )
    if gpu_utilization is not None:
        print(
            f"[mlflow-log] gpu_utilization: mean={gpu_utilization['utilization_pct_mean']:.1f}% "
            f"max={gpu_utilization['utilization_pct_max']:.1f}% "
            f"over {gpu_utilization['sample_count']} samples"
        )
    else:
        print("[mlflow-log] gpu_utilization: not sampled (no --gpu-samples given; launch sample_gpu_utilization.py alongside the job to capture it)")

    byte_identity = None
    if args.byte_identity_report is not None:
        with open(args.byte_identity_report) as f:
            byte_identity = json.load(f)
        print(
            f"[mlflow-log] byte-identity: {byte_identity['total_bit_identical']}/"
            f"{byte_identity['total_files_compared']} "
            f"({byte_identity['overall_match_rate']:.1%})"
        )

    tracker = Tracker.open(
        manifest["experiment_name"],
        tags={"gpu_device": gpu_device, "job_id": str(args.job_id)},
    )
    print(f"[mlflow-log] tracking: enabled={tracker.enabled} reason={tracker.reason} experiment={tracker.experiment}")

    tracker.params(
        {
            "experiment_id": manifest["experiment_id"],
            "seed": manifest["seed"],
            "config_sha256": manifest["config"]["sha256"],
            "scene_sha256": manifest["scene"]["sha256"],
            "run_root": str(args.run_root),
            "gpu_device": gpu_device,
            "gpu_utilization_sampled": gpu_utilization is not None,
        }
    )
    tracker.metrics(
        {
            "frame_count": frame_count,
            "elapsed_seconds": elapsed_seconds,
            "frames_per_second": frames_per_second,
            "bytes_total": total_bytes,
            "bytes_per_frame": bytes_per_frame,
        }
    )
    if gpu_utilization is not None:
        tracker.metrics(
            {
                "gpu_utilization_pct_mean": gpu_utilization["utilization_pct_mean"],
                "gpu_utilization_pct_max": gpu_utilization["utilization_pct_max"],
                "gpu_memory_used_mib_mean": gpu_utilization["memory_used_mib_mean"],
                "gpu_memory_used_mib_max": gpu_utilization["memory_used_mib_max"],
                "gpu_utilization_sample_count": gpu_utilization["sample_count"],
            }
        )
        tracker.artifact(args.gpu_samples)
    if byte_identity is not None:
        tracker.metrics(
            {
                "byte_identity_overall_rate": byte_identity["overall_match_rate"],
                "byte_identity_files_compared": byte_identity["total_files_compared"],
                "byte_identity_bit_identical": byte_identity["total_bit_identical"],
            }
        )
        tracker.metrics(
            {
                f"byte_identity_rate_{channel}": counts["match"] / (counts["match"] + counts["mismatch"])
                for channel, counts in byte_identity["per_channel"].items()
                if (counts["match"] + counts["mismatch"]) > 0
            }
        )
        tracker.artifact(args.byte_identity_report)

    tracker.artifact(run_manifest_path)
    tracker.artifact(experiment_manifest_path)
    tracker.close()

    print(f"[mlflow-log] done: run_id={tracker.run_id or '(not tracked)'}")


if __name__ == "__main__":
    main()
