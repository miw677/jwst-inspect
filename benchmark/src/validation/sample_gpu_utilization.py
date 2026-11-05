"""Poll nvidia-smi on an interval and append one JSON line per sample.

Run in the background alongside the real job, since a single reading after
the job ends says nothing about utilization during the run:

    python sample_gpu_utilization.py --out gpu_samples.jsonl &
    SAMPLER_PID=$!
    <run the actual job>
    kill "$SAMPLER_PID"

log_run_to_mlflow.py reads the file via --gpu-samples if given.
"""
import argparse  # CLI for output path and interval
import json  # one JSON object per sample line
import os  # interval knob
import signal  # translate SIGTERM (a plain `kill`) into a clean stop, matching SIGINT handling
import subprocess  # nvidia-smi
import time  # sleep between samples, timestamp per sample

SAMPLE_INTERVAL_SECONDS = float(os.environ.get("GPU_SAMPLE_INTERVAL_SECONDS", "5.0"))


def _raise_keyboard_interrupt(signum, frame):
    raise KeyboardInterrupt


signal.signal(signal.SIGTERM, _raise_keyboard_interrupt)


def read_nvidia_smi():
    """Return a list of per-GPU dicts (index, utilization_pct, memory_used_mib, memory_total_mib)."""
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    samples = []
    for line in result.stdout.strip().splitlines():
        index, util_pct, mem_used, mem_total = (part.strip() for part in line.split(","))
        samples.append(
            {
                "gpu_index": int(index),
                "utilization_pct": float(util_pct),
                "memory_used_mib": float(mem_used),
                "memory_total_mib": float(mem_total),
            }
        )
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="path to append JSONL samples to")
    parser.add_argument(
        "--interval-seconds",
        type=float,
        default=SAMPLE_INTERVAL_SECONDS,
        help=f"seconds between samples (default {SAMPLE_INTERVAL_SECONDS}, env GPU_SAMPLE_INTERVAL_SECONDS)",
    )
    args = parser.parse_args()

    print(f"[gpu-sampler] starting, out={args.out} interval_seconds={args.interval_seconds}")
    sample_count = 0
    failure_count = 0
    start = time.monotonic()
    try:
        with open(args.out, "a") as f:
            while True:
                try:
                    gpus = read_nvidia_smi()
                except subprocess.CalledProcessError as exc:
                    failure_count += 1
                    stderr = exc.stderr.strip() if exc.stderr else "(no stderr)"
                    print(f"[gpu-sampler] nvidia-smi failed (exit {exc.returncode}): {stderr}")
                    if sample_count == 0:
                        # first failure means no GPU access at all, not a transient hiccup
                        raise SystemExit(
                            "nvidia-smi unreachable on the first sample; this must run inside a "
                            "scheduled GPU allocation, not a login session. See stderr above."
                        ) from exc
                    time.sleep(args.interval_seconds)
                    continue
                for gpu in gpus:
                    line = {"timestamp_utc": time.time(), **gpu}
                    f.write(json.dumps(line) + "\n")
                f.flush()
                sample_count += 1
                if sample_count % 12 == 0:
                    print(f"[gpu-sampler] {sample_count} samples written, elapsed={time.monotonic() - start:.0f}s")
                time.sleep(args.interval_seconds)
    except KeyboardInterrupt:
        pass
    finally:
        print(
            f"[gpu-sampler] stopped after {sample_count} samples "
            f"({failure_count} transient nvidia-smi failures), elapsed={time.monotonic() - start:.0f}s"
        )


if __name__ == "__main__":
    main()
