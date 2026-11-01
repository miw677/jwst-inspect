"""Render a viewpoint atlas with the Raster: the nominal image and the randomized variants at every truth pose.

The poses are the truth layer's (atlas_truth), placed on a template capture's camera, lights and lamp mounts
(G2_benchmark.capture.pose_rows) and written to pose_rows.json, which the RTX renders reuse. The template's camera
mount is checked against the survey geometry's camera first, so the rendered views are the views whose visibility
the truth layer measured. The nominal image is the randomized driver with nothing randomized (byte-identical to
render_flight); the variants use the default randomization or --randomization's, seeded per (seed, capture, frame,
variant), in the folder --dr-name. A folder that already holds a complete render of the same settings is kept, so
a second set of variants (another randomization, another folder) reuses the atlas's poses and nominal images; one
made with other settings is refused, as is a pose_rows.json that holds other poses.

    python -m autonomous.viewpoint_policy.atlas_raster ATLAS --template CAPTURE_SOURCE --stage MATERIAL_STAGE
        --calibration LIGHT_CALIBRATION [--variants 4] [--seed 50] [--randomization JSON] [--dr-name raster_dr]
The Raster environment's python (nvdiffrast), GPU: about 0.4 s per image.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

# Every range collapsed to its nominal value: the randomized driver then renders the nominal frame.
NOMINAL = {"sun_direction_deg": 0.0, "sun_intensity_scale": [1.0, 1.0], "fill_intensity_scale": [1.0, 1.0],
           "fill_specular_scale": [1.0, 1.0], "lamp_intensity_scale": [1.0, 1.0], "light_color_jitter": 0.0,
           "ambient_fraction": [0.0, 0.0], "roughness_scale": [1.0, 1.0], "metallic_resample_p": 0.0,
           "base_color_scale": [1.0, 1.0], "base_color_jitter": 0.0, "exposure_scale": [1.0, 1.0]}


def atlas_rows(truth, template_rows, *, capture_run_id: str, atol: float = 1e-6) -> list[dict]:
    """Capture rows of every truth pose on the template's mounts; refuses a template with another camera mount."""
    from G2_benchmark.capture.pose_rows import pose_rows

    mount = np.asarray(template_rows[0]["frame"]["camera_in_body_transform"], dtype=np.float64)
    if not (np.allclose(mount[:3, :3].T, truth["camera_rotation"], atol=atol)
            and np.allclose(mount[3, :3], truth["camera_offset_m"], atol=atol)):
        raise ValueError("The template capture's camera mount differs from the survey geometry's camera")
    return pose_rows(template_rows, np.asarray(truth["mission_origin_m"]) + np.asarray(truth["positions_m"]),
                     np.asarray(truth["rotations"]), capture_run_id=capture_run_id)


def write_pose_rows(atlas_dir: Path, template: Path, rows: list[dict]) -> None:
    """pose_rows.json, which the RTX renders reuse: written once; a later run must compute the same poses."""
    path = atlas_dir / "pose_rows.json"
    poses = {"template": str(template), "rows": rows}
    if not path.is_file():
        path.write_text(json.dumps(poses), encoding="utf-8")
    elif json.loads(path.read_text(encoding="utf-8")) != json.loads(json.dumps(poses)):
        raise ValueError(f"{path} holds other poses: the images already rendered belong to them")


def complete_render(folder: Path, randomization: dict, variants: int, seed: int) -> bool:
    """True when folder holds a complete render of these settings (randomization as load_randomization returns it);
    a complete render of other settings is refused. Anything else is False: the renderer refuses a folder that is
    not empty, so a failed render is moved aside by hand."""
    path = folder / "report.json"
    if not path.is_file():
        return False
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("status") != "complete":
        return False
    made = ((report.get("randomization") or {}).get("sha256"), report.get("variants"), report.get("seed"))
    if made != (randomization["sha256"], variants, seed):
        raise ValueError(f"{folder} holds a render of other settings (randomization sha256, variants, seed) {made}; "
                         "render into another folder")
    return True


def main(argv=None) -> int:
    from G2_benchmark.capture.source_index import load_source
    from G2_benchmark.raster import randomize as R

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("atlas", type=Path, help="folder holding truth.npz")
    parser.add_argument("--template", type=Path, required=True, help="capture source whose scene and mounts to use")
    parser.add_argument("--stage", type=Path, required=True, help="the template's Raster material stage")
    parser.add_argument("--calibration", type=Path, required=True, help="Raster light calibration")
    parser.add_argument("--variants", type=int, default=4)
    parser.add_argument("--seed", type=int, default=50)
    parser.add_argument("--capture-run-id", help="default atlas_shell<poses>")
    parser.add_argument("--randomization", type=Path,
                        help=f"{R.SCHEMA} JSON for the variants (default: the module's DEFAULT_RANDOMIZATION)")
    parser.add_argument("--dr-name", default="raster_dr", help="folder of the randomized renders")
    args = parser.parse_args(argv)
    truth = np.load(args.atlas / "truth.npz")
    manifest, template_rows = load_source(args.template)
    rows = atlas_rows(truth, template_rows,
                      capture_run_id=args.capture_run_id or f"atlas_shell{len(truth['directions'])}")
    write_pose_rows(args.atlas, args.template, rows)
    print(f"{len(rows)} atlas poses on template {args.template.name}; camera mount matches the survey geometry",
          flush=True)
    for name, variants, randomization in (("raster_nominal", 1, NOMINAL),
                                          (args.dr_name, args.variants, args.randomization)):
        if complete_render(args.atlas / name, R.load_randomization(randomization), variants, args.seed):
            print(f"{name}: complete already, kept", flush=True)
            continue
        report = R.render_randomized(args.stage, args.template, args.atlas / name, variants=variants, seed=args.seed,
                                     randomization=randomization, calibration=args.calibration,
                                     source_rows=(manifest, rows))
        print(f"{name}: {report['status']} {report['images']} images in {report['timing']['elapsed_s']:.0f} s, "
              f"peak {report['timing']['peak_allocated_mib']:.0f} MiB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
