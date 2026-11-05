"""Prove the build-up Script Editor wrapper inside headless Isaac Sim, in this allocation: on the pinned scene it must apply when opened as a file and when pasted with DT_PACKAGE_ROOT, and refuse when pasted with no location."""

import argparse
import json
import sys
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "src"))
sys.path.insert(0, str(PACKAGE / "tools"))

import jwst_build_up_rotation as demo  # noqa: E402  the build-up timing the wrapper must put on the timeline
import render_build_up_turntable as turntable  # noqa: E402  the turntable's knobs, scene and exposure, so the check starts Kit as the render does

from dtlib import container, kitcontract, renderstage  # noqa: E402


def main() -> int:
    """Command-line entry."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="the allocated attempt's output directory")
    parser.add_argument("--lighting", default="mirror_specular", help="the release lighting preset whose calibrated exposure the Kit contract holds")
    args = parser.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    knobs, timeout_s, _ = turntable.capture_knobs()
    exposure_time_s = float(json.loads(turntable.EXPOSURE_FILE.read_text(encoding="utf-8"))["presets"][args.lighting]["exposure_time_s"])
    contract = renderstage.lane_contract(knobs, exposure_time_s=exposure_time_s, renderer=kitcontract.REFERENCE_RENDERER, fast_render_mode=kitcontract.FAST_RENDER_MODE)
    contract_path = out / "kit_contract.json"
    contract_path.write_text(json.dumps(contract, indent=2) + "\n", encoding="utf-8")
    report_path = out / "build_up_kit_check.json"
    kit_script = PACKAGE / "tools" / "jwst_build_up_rotation_kit.py"
    print(f"[KIT CHECK start] scene={turntable.SCENE} kit_script={kit_script} contract={contract_path} report={report_path}", flush=True)
    end_frame, _ = demo.frames()
    argv = [container.PYTHON, "-m", "programs.build_up_kit_check", "--scene", str(turntable.SCENE), "--kit-script", str(kit_script), "--report", str(report_path),
            "--end-frame", str(end_frame), "--fps", str(demo.FPS)]
    step = container.run_step(argv, log_path=out / "build_up_kit_check.log", timeout_s=timeout_s, env={"DT_KIT_CONTRACT": str(contract_path)}, check=False, cache_name="build_up_kit_check")
    payload = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    print(f"[KIT CHECK end] container_exit={step.returncode} status={payload.get('status', 'NO_REPORT')} cases={[(c['case'], c['outcome'], c['passed']) for c in payload.get('cases', [])]}", flush=True)
    return 0 if payload.get("status") == "MEASURED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
