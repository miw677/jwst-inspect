"""Run the build-up Script Editor wrapper inside headless Isaac Sim on the pinned scene, the three ways a member can start it, and report what each left on the stage."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import time
from pathlib import Path
from typing import Any

from programs import kit_app

REPORT_SCHEMA = "build-up-kit-check-v1"
LOCATION_KNOBS = ("DEMO_SCRIPT_DIR", "DT_PACKAGE_ROOT")
# the timeline applies a change on the next application update, as the Script Editor's own loop would
SETTLE_UPDATES = int(os.environ.get("DT_KIT_CHECK_SETTLE_UPDATES", "4"))


def run_case(source: str, script: Path, *, as_file: bool, env: dict[str, str]) -> None:
    """Start the wrapper as an opened file (its __file__ is set) or as pasted text (no __file__), with only the given location knobs set."""
    for name in LOCATION_KNOBS:
        os.environ.pop(name, None)
    os.environ.update(env)
    if as_file:
        runpy.run_path(str(script), run_name="__main__")
    else:
        exec(compile(source, "<script editor>", "exec"), {"__name__": "__main__"})  # noqa: S102  the Script Editor runs pasted text exactly this way


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, required=True)
    parser.add_argument("--kit-script", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--end-frame", type=int, required=True, help="the last frame the build-up layer's timing gives, which the wrapper must set on the timeline")
    parser.add_argument("--fps", type=float, required=True, help="the build-up layer's frame rate, which the wrapper must set on the timeline")
    args = parser.parse_args(argv)
    started = time.perf_counter()
    app, startup = kit_app.start(kit_app.load_contract(), "build_up_kit_check")
    report: dict[str, Any] = {"schema": REPORT_SCHEMA, "scene": str(args.scene), "kit_script": str(args.kit_script), "startup_s": startup["startup_s"], "cases": [], "status": "FAILED"}
    try:
        import omni.timeline
        import omni.usd

        context = omni.usd.get_context()
        if not context.open_stage(str(args.scene)):
            raise RuntimeError(f"open_stage refused {args.scene}")
        stage = context.get_stage()
        timeline = omni.timeline.get_timeline_interface()
        tag = os.environ.get("DEMO_LAYER_TAG", "jwst_build_up_rotation")
        source = args.kit_script.read_text(encoding="utf-8")
        cases = (("opened_as_file", {}, True, "applied"),
                 ("pasted_with_package_root", {"DT_PACKAGE_ROOT": str(args.kit_script.resolve().parents[1])}, False, "applied"),
                 ("pasted_without_location", {}, False, "refused"))
        for name, env, as_file, expected in cases:
            row: dict[str, Any] = {"case": name, "location_knobs": sorted(env), "expected": expected}
            print(f"[KIT CHECK case] {name} as_file={as_file} knobs={sorted(env)} expected={expected}", flush=True)
            try:
                run_case(source, args.kit_script, as_file=as_file, env=env)
                for _ in range(SETTLE_UPDATES):
                    app.update()
                timeline.stop()
                layers = [p for p in stage.GetSessionLayer().subLayerPaths if tag in p]
                row.update(outcome="applied", tagged_session_layers=len(layers),
                           timeline_end_frames=round(timeline.get_end_time() * timeline.get_time_codes_per_second()), timecodes_per_second=timeline.get_time_codes_per_second())
            except RuntimeError as error:
                row.update(outcome="refused", error=str(error))
            applied_ok = row.get("tagged_session_layers") == 1 and row.get("timeline_end_frames") == args.end_frame and row.get("timecodes_per_second") == args.fps
            row["passed"] = row["outcome"] == expected and (applied_ok if expected == "applied" else "DEMO_SCRIPT_DIR" in row.get("error", ""))
            print(f"[KIT CHECK result] {json.dumps(row)}", flush=True)
            report["cases"].append(row)
        report["status"] = "MEASURED" if all(row["passed"] for row in report["cases"]) else "FAILED"
    except Exception as error:  # noqa: BLE001  the report carries the failure; the exit code carries the verdict
        report["failure"] = f"{type(error).__name__}: {error}"
        print(f"[KIT CHECK fail] {report['failure']}", flush=True)
    finally:
        report["elapsed_s"] = round(time.perf_counter() - started, 3)
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        kit_app.shutdown(app)
    print(f"[KIT CHECK done] status={report['status']} cases={[(c['case'], c['outcome'], c['passed']) for c in report['cases']]} report={args.report} elapsed_s={report['elapsed_s']:.1f}", flush=True)
    return 0 if report["status"] == "MEASURED" else 1


if __name__ == "__main__":
    raise SystemExit(main())
