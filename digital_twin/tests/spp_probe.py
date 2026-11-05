#!/usr/bin/env python
"""Drive programs.spp_response and reduce the sweep into verdicts on sample accumulation, determinism and seeding.

Run from inside any allocation:

    python tests/spp_probe.py

The LOD fidelity gate failed in chain job 3493 because every rung and repeat produced byte-identical frames, which
makes the measured noise floor zero and the detect ratio undefined. A first sweep showed that raising totalSpp only
adds subframes whose accumulation is discarded, so this driver probes the orchestrator's own accumulation route,
/omni/replicator/captureMotionBlur with pathTracedMotionBlurSubSamples, and answers from stored buffers: whether that
mode actually accumulates samples into the captured AOV, whether noise falls with the subframe count, whether clampSpp
interferes, whether the buffer stays normalized, and whether repeats decorrelate on their own or under
/rtx-transient/frameRngSeed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import getpass
import json
import sys
from pathlib import Path
from typing import Any

from dtlib import allocation, container, kitcontract, report
from programs.exposure import ExposureSettings

DEFAULT_EXPERIENCE = "/isaac-sim/apps/isaacsim.exp.base.kit"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--image", type=Path, default=container.DEFAULT_IMAGE)
    parser.add_argument("--experience", default=DEFAULT_EXPERIENCE)
    parser.add_argument("--tonemap-op", type=int, default=0, help="Clamp keeps HdrColor raw, matching the capture contract the gates use")
    parser.add_argument("--exposure-time-s", type=float, default=0.02)
    parser.add_argument("--film-iso", type=float, default=100.0)
    parser.add_argument("--f-number", type=float, default=5.0)
    parser.add_argument("--responsivity", type=float, default=1.0)
    parser.add_argument("--base-spp", type=int, default=128, help="per-iteration sample count the sweep centres on")
    parser.add_argument("--accum-factor", type=int, default=8, help="subframe multiple the accumulation cases request")
    parser.add_argument("--high-factor", type=int, default=32, help="subframe multiple for the near-converged control case")
    parser.add_argument("--gt-factor", type=int, default=64, help="subframe multiple the ground-truth render requests")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--timeout-s", type=float, default=2400.0)
    parser.add_argument("--work-dir", type=Path, default=Path("/data/scratch") / getpass.getuser() / "spp_probe")
    args = parser.parse_args(argv)

    stamp = dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
    work = args.work_dir / stamp
    work.mkdir(parents=True, exist_ok=True)
    stage = report.start(
        "SPP RESPONSE PROBE",
        base_spp=args.base_spp,
        accum_factor=args.accum_factor,
        gt_factor=args.gt_factor,
        size=args.size,
        work=str(work),
    )

    granted = allocation.detect()
    stage.step(phase="parent", job_id=granted.job_id or "absent", shards=granted.shards, budget_mib=granted.budget_mib)
    if not granted.in_allocation:
        report.blocked("SPP RESPONSE PROBE", "no_parent_allocation", hint="submit via archive/m2_weeks_01_06/run_week.sbatch or run from a JupyterHub batch profile")
        return 2

    # the denoiser would erase the Monte Carlo noise the probe exists to measure
    exposure = ExposureSettings(
        tonemap_op=int(args.tonemap_op),
        film_iso=args.film_iso,
        f_number=args.f_number,
        responsivity=args.responsivity,
        srgb_to_gamma=True,
        exposure_time_s=args.exposure_time_s,
    )
    contract = kitcontract.build(exposure=exposure, denoiser=False, experience=args.experience, samples_per_pixel_per_frame=int(args.base_spp))
    contract_path = work / "kit_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    probe_report = work / "spp_response.json"
    step_argv = [
        container.PYTHON, "-m", "programs.spp_response",
        "--contract", str(contract_path), "--out", str(probe_report),
        "--accum-factor", str(args.accum_factor), "--high-factor", str(args.high_factor), "--gt-factor", str(args.gt_factor),
        "--width", str(args.size), "--height", str(args.size),
    ]
    stage.step(phase="launch", report=str(probe_report), log=str(work / "spp_response.log"))
    try:
        step = container.run_step(step_argv, log_path=work / "spp_response.log", image=args.image, timeout_s=args.timeout_s, env={"DT_KIT_CONTRACT": str(contract_path)}, check=False, cache_name="spp_response")
    except container.ContainerError as exc:
        report.blocked("SPP RESPONSE PROBE", "step_refused", detail=str(exc))
        return 3
    if not probe_report.is_file():
        stage.done("FAILED", returncode=step.returncode, log=str(step.log_path))
        return 4
    payload = json.loads(probe_report.read_text(encoding="utf-8"))
    if payload.get("status") != "MEASURED":
        stage.done("FAILED", failure=payload.get("failure"), returncode=step.returncode, log=str(step.log_path))
        return 4

    cases: dict[str, dict[str, Any]] = {row["name"]: row for row in payload["cases"]}
    base = cases["prog_1x"]

    def identical(a: str, b: str) -> bool:
        return cases[a]["sha256"] == cases[b]["sha256"]

    def time_ratio(name: str) -> float | None:
        return cases[name]["render_s"] / base["render_s"] if base["render_s"] else None

    verdicts = {
        "prog_accumulates": (not identical("prog_mid", "prog_1x")) and cases["prog_accum"]["mad_vs_gt"] < base["mad_vs_gt"],
        "prog_freezes_at_total": identical("prog_accum_repeat", "prog_accum"),
        "prog_seed_ignored_when_frozen": identical("prog_seed_7", "prog_accum"),
        "mb_repeat_decorrelates": not identical("mb_1x_a", "mb_1x_b"),
        "mb_accum_repeat_decorrelates": not identical("mb_accum_a", "mb_accum_b"),
        "mb_accumulates": cases["mb_accum_a"]["mad_vs_gt"] < cases["mb_1x_a"]["mad_vs_gt"],
        "mb_noise_falls_with_subframes": cases["mb_high"]["mad_vs_gt"] < cases["mb_accum_a"]["mad_vs_gt"],
        "buffer_normalized": abs(cases["mb_accum_a"]["mean_luma"] / cases["mb_1x_a"]["mean_luma"] - 1.0) < 0.05 if cases["mb_1x_a"]["mean_luma"] else None,
        "seed_decorrelates": not identical("mb_seed_1", "mb_seed_2"),
        "seed_reproducible": identical("mb_seed_1", "mb_seed_1_again"),
        "mb_accum_time_ratio": time_ratio("mb_accum_a"),
        "mb_high_time_ratio": time_ratio("mb_high"),
    }
    for name, value in verdicts.items():
        print(f"[PROBE verdict] {name}={value if not isinstance(value, float) else f'{value:.3f}'}", flush=True)
    for row in payload["cases"]:
        print(f"[PROBE case] name={row['name']} render_s={row['render_s']} mad_gt={row['mad_vs_gt']:.6f} mean_luma={row['mean_luma']:.5f} readback_total={row['settings_after']['total_spp']} readback_sub={row['settings_after'].get('sub_samples')} sha={row['sha256'][:12]}", flush=True)

    verdict = {
        "verdicts": verdicts,
        "ground_truth": payload["ground_truth"],
        "cases": payload["cases"],
        "contract": str(contract_path),
        "probe_report": str(probe_report),
        "elapsed_s": payload.get("elapsed_s"),
    }
    verdict_path = work / "verdict.json"
    verdict_path.write_text(json.dumps(verdict, indent=2) + "\n", encoding="utf-8")
    stage.done(
        "MEASURED",
        prog_accumulates=verdicts["prog_accumulates"],
        mb_accumulates=verdicts["mb_accumulates"],
        mb_repeat_decorrelates=verdicts["mb_repeat_decorrelates"],
        seed_decorrelates=verdicts["seed_decorrelates"],
        seed_reproducible=verdicts["seed_reproducible"],
        mb_accum_time_ratio=f"{verdicts['mb_accum_time_ratio']:.3f}" if verdicts["mb_accum_time_ratio"] else None,
        verdict=str(verdict_path),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
