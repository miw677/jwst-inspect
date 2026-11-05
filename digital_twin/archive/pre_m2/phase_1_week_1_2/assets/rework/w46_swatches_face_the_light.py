#!/usr/bin/env python3
"""W46: the material swatches faced away from the Sun, and a zero phase angle meant "unset".

The capture suite died on its first job:

    WARN: capture material_plates frame 0 attempt 1 came out empty (display mean 0.00, lit fraction 0.0000)
    ERROR: capture material_plates frame 0 still empty after 2 attempts

The gate was right and the frame was real. Its buffer survives in the run tree: `HdrColor_f000.npy`, 99.9
percent non-zero, brightest channel 5.75 W/m2/sr, and a median of exactly zero. What made it a black picture
was not the renderer but the geometry. The plates in `material_check.usda` are authored with their face normal
along +X, and the direction to the Sun at the hero epoch is (-0.55, +0.84, +0.00): the dot product is negative,
so the face the camera was looking at is the unlit one and the sunlit side is the back. The same is true of the
four plates of `mdl_pair_check.usda`, authored with their normal along -Y. A swatch stage exists to show what a
material does with light, and both of them were built square to the stage's axes, which have nothing to do with
where the Sun is at any epoch. They faced the light only by coincidence, and at this epoch the coincidence went
the other way.

Nothing had caught it because the frame gate used to read the renderer's own tonemapped buffer, whose automatic
exposure lifts a black frame until it looks like a picture: the last run to pass this job, on 3 August, wrote an
`rgb` buffer with a mean of 71 out of 255 from scene-linear content whose ninety-ninth percentile was 1e-05.
The physically grounded exposure this run solves does not adapt, so the same frame now encodes to a display
mean of 0.002 and the job fails. That is the gate doing its job.

Measured before and after, with `assets/render_aov_diag.sh` on this stage in this run's own container: as the
run framed it, brightest scene-linear 5.75 and not one pixel above the 4.0 W/m2/sr floor for a sunlit surface;
with the camera moved onto the sun-relative cone, brightest 3510 and 1.1 percent of the frame sunlit. Turning
the plates to face the Sun is what makes that the normal case rather than a lucky camera: each plate is now
authored with its normal along the direction to the Sun, so it is fully lit by construction, and a camera at
the run's default 30 degree phase angle sees it nearly face on with the probe sphere still carrying a
terminator. The pair stage is authored in 7.1.9, before this run knows where the Sun is, so its plates are
turned in 8.2.5 where the material check stage is being pointed at the light anyway.

The camera was on the wrong side for a second reason, and it is the more dangerous one. `phase_angle_deg` is
read as `if job_phase_deg > 0`, so zero does not mean the phase angle zero — the fully lit, face-on geometry a
material swatch actually wants — it means "no phase angle was asked for", and the job silently falls back to a
camera placed by stage azimuth. Every job that had written `phase_angle_deg: 0.0` was asking for one thing and
getting another. The test is now on presence rather than magnitude: a job that wants its camera framed in the
stage's own azimuth says so with an explicit null, which is what the hero and the two turntables want (a
turntable's 360 degree orbit is degenerate on a phase-angle cone, since every frame of it would be the same
picture), and the two swatch jobs simply take the run's default phase angle.

Last, the lane that failed reported success. The capture script raises `SystemExit` when a frame will not come
out, and Kit catches an exception out of a script's module level, logs it and shuts down with status zero, so
the lane's own thread printed "finished clean on attempt 1" and the notebook then died reading a timings file
that was never written. The latency probe already carries the fix for this exact class and the capture script
did not: a completion flag, an `atexit` hook, and a non-zero exit for anything that does not reach the write.
The notebook's read of that file says what happened either way.
"""

# ---------------------------------------------------------------- the swatches are turned toward the light
PLATE_OLD = '''def author_plate(stage, name, y_offset, tex_file):
    """Author one vertical textured plate with UVs and a bound UsdPreviewSurface material."""'''
PLATE_NEW = '''def author_plate(stage, name, y_offset, tex_file, facing):
    """Author one textured plate with UVs, a bound UsdPreviewSurface material, and its face turned toward `facing`.

    The plate is built with its normal along +X and then rotated onto that direction, because which way a
    swatch points is not a property of the swatch: it is the one thing that decides whether a picture of it
    carries any light at all. The stage's axes have nothing to do with where the Sun is at the hero epoch, so a
    plate left square to them faces the light only by coincidence, and at this epoch the coincidence went the
    other way: the dot product of +X with the direction to the Sun is -0.55, so the camera was shown the back.
    """'''

PLATE_ROTATE_OLD = '''    mesh.CreateExtentAttr([Gf.Vec3f(0, y_offset - half, -half), Gf.Vec3f(0, y_offset + half, half)])'''
PLATE_ROTATE_NEW = '''    mesh.CreateExtentAttr([Gf.Vec3f(0, y_offset - half, -half), Gf.Vec3f(0, y_offset + half, half)])
    UsdGeom.Xformable(mesh.GetPrim()).AddTransformOp().Set(
        Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 0, 0), Gf.Vec3d(*facing).GetNormalized())))'''

PLATE_CALLS_OLD = '''author_plate(mat_stage, "GoldPlate", -1.2, plate_maps[0])
author_plate(mat_stage, "ShieldPlate", 1.2, plate_maps[1])'''
PLATE_CALLS_NEW = '''author_plate(mat_stage, "GoldPlate", -1.2, plate_maps[0], hero_sun_dir)
author_plate(mat_stage, "ShieldPlate", 1.2, plate_maps[1], hero_sun_dir)'''

PAIR_TURN_OLD = '''mat_stage.Save()
'''
PAIR_TURN_NEW = '''mat_stage.Save()

# The MDL against preview-surface pair stage is authored in 7.1.9, which runs before this notebook has read an
# ephemeris and therefore before it knows where the Sun is, so its four plates are turned here rather than
# there. They carry the same defect for the same reason: a normal along -Y, chosen by the stage's axes, against
# a Sun that is wherever the epoch puts it. The two comparison stages are pointed at the light together.
mdl_pair_edit = Usd.Stage.Open(str(mdl_pair_path))
mdl_pair_facing = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, -1, 0), Gf.Vec3d(*hero_sun_dir).GetNormalized()))
for _plate in mdl_pair_plates:
    _plate_prim = mdl_pair_edit.GetPrimAtPath(_plate["plate"])
    assert _plate_prim and _plate_prim.IsValid(), f"the pair stage recorded a plate at {_plate['plate']} that its own layer does not hold"
    _plate_xf = UsdGeom.Xformable(_plate_prim)
    _plate_ops = _plate_xf.GetOrderedXformOps()
    (_plate_ops[0] if _plate_ops else _plate_xf.AddTransformOp()).Set(mdl_pair_facing)
mdl_pair_edit.GetRootLayer().Save()
swatch_facing = {"direction_to_sun": [round(float(v), 6) for v in hero_sun_dir], "epoch": HERO_EPOCH,
                 "material_check_plates": 2, "mdl_pair_plates": len(mdl_pair_plates),
                 "note": "each swatch is authored with its face normal along the direction to the Sun, so it is fully lit whatever the epoch is; a plate square to the stage axes is lit only by coincidence and at this epoch it faced away"}
print(f"material swatches turned to face the epoch Sun at {np.array2string(np.array(hero_sun_dir), precision=4)}: "
      f"2 plate(s) on {material_check_path.name} and {len(mdl_pair_plates)} on {mdl_pair_path.name}, each fully lit by construction rather than by where the stage's axes happen to point")
'''

# ---------------------------------------------------------------- zero is a phase angle, not a missing value
CAPTURE_PHASE_OLD = '''    job_phase_deg = float(job.get("phase_angle_deg", CFG["phase_angle_deg"]))'''
CAPTURE_PHASE_NEW = '''    # Presence, not magnitude. Zero is the phase angle at which a surface is fully lit and face on, which is
    # exactly what a material swatch is for, and reading it as "no phase angle was requested" sent every job
    # that asked for it to a camera placed by stage azimuth instead. A job that wants the stage's own azimuth
    # says so with an explicit null: a turntable's 360 degree orbit is degenerate on a phase-angle cone.
    _job_phase = job["phase_angle_deg"] if "phase_angle_deg" in job else CFG["phase_angle_deg"]
    job_phase_deg = None if _job_phase is None else float(_job_phase)'''

CAPTURE_BRANCH_OLD = '''        if job_phase_deg > 0:'''
CAPTURE_BRANCH_NEW = '''        if job_phase_deg is not None:'''

CAPTURE_RECORD_OLD = '''                  "phase_angle_deg": round(job_phase_deg, 3), "radiometry": frame_radiometry}'''
CAPTURE_RECORD_NEW = '''                  "phase_angle_deg": None if job_phase_deg is None else round(job_phase_deg, 3), "radiometry": frame_radiometry}'''

CAPTURE_SIDECAR_OLD = '''        "phase_angle_deg": round(job_phase_deg, 3),'''
CAPTURE_SIDECAR_NEW = '''        "phase_angle_deg": None if job_phase_deg is None else round(job_phase_deg, 3),'''

PROBE_BRANCH_OLD = '''    if float(spec["phase_angle_deg"]) > 0:
        return sun_relative_offset(az_deg, float(spec["phase_angle_deg"]), spec["sun_dir"])'''
PROBE_BRANCH_NEW = '''    if spec["phase_angle_deg"] is not None:
        return sun_relative_offset(az_deg, float(spec["phase_angle_deg"]), spec["sun_dir"])'''

PROBE_RECORD_OLD = '''    "phase_angle_deg": float(spec["phase_angle_deg"]),'''
PROBE_RECORD_NEW = '''    "phase_angle_deg": None if spec["phase_angle_deg"] is None else float(spec["phase_angle_deg"]),'''

# The presentation jobs are the ones that mean "frame this in the stage's own azimuth", and they say it.
HERO_OLD = '''"apply_semantics": True, "phase_angle_deg": 0.0, "fill_intensity": HERO_FILL_INTENSITY'''
HERO_NEW = '''"apply_semantics": True, "phase_angle_deg": None, "fill_intensity": HERO_FILL_INTENSITY'''
TURNTABLE_OLD = '''"apply_semantics": False, "phase_angle_deg": 0.0, "fill_intensity": HERO_FILL_INTENSITY'''
TURNTABLE_NEW = '''"apply_semantics": False, "phase_angle_deg": None, "fill_intensity": HERO_FILL_INTENSITY'''

# The two swatch jobs take the run's default phase angle, which is what they wanted from a zero they never got.
PLATES_JOB_OLD = '''     "annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "phase_angle_deg": 0.0},'''
PLATES_JOB_NEW = '''     "annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False},'''
MDL_JOB_OLD = '''     "annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "phase_angle_deg": 0.0, "min_mean": 0.0},'''
MDL_JOB_NEW = '''     "annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "min_mean": 0.0},'''

# ---------------------------------------------------------------- a lane that failed does not report success
IMPORTS_OLD = '''import hashlib
import json
import math
import os
import subprocess
import threading
import time'''
IMPORTS_NEW = '''import atexit
import hashlib
import json
import math
import os
import subprocess
import sys
import threading
import time'''

COMPLETE_OLD = '''write_timings()
print("capture suite complete", flush=True)'''
COMPLETE_NEW = '''write_timings()
CAPTURE_COMPLETED = True
print("capture suite complete", flush=True)'''

EXIT_OLD = '''out_root = jobs_spec["out_dir"]'''
EXIT_NEW = '''# Kit catches an exception raised out of a script's module level, logs it, and shuts the application down with
# a zero status. The lane that failed on an empty frame therefore printed "finished clean on attempt 1" to its
# own launcher, and the notebook found out only by reading a timings file that was never written. The latency
# probe carries this same guard for the same reason.
CAPTURE_COMPLETED = False


def _exit_with_truth():
    if not CAPTURE_COMPLETED:
        print("capture lane exiting non-zero: it did not reach the write of its timings", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(3)


atexit.register(_exit_with_truth)

out_root = jobs_spec["out_dir"]'''

# ---------------------------------------------------------------- and the notebook says which of the two it was
LANE_READ_OLD = '''for idx in range(len(lanes)):
    lane_t = json.loads((DIR_CAPTURE / f"capture_timings_lane{idx}.json").read_text())["timings"]'''
LANE_READ_NEW = '''for idx in range(len(lanes)):
    lane_timings_path = DIR_CAPTURE / f"capture_timings_lane{idx}.json"
    assert lane_timings_path.exists(), (
        f"capture lane {idx} exited clean but wrote no timings at all, so it failed before finishing its first job "
        f"({', '.join(j['name'] for j in lanes[idx])}). Kit shuts down with status zero after an exception out of a "
        "script's module level, which is why the lane reported success; the reason is in the crash tail printed above")
    lane_t = json.loads(lane_timings_path.read_text())["timings"]'''


def apply(nbk):
    nbk.sub(PLATE_OLD, PLATE_NEW)
    nbk.sub(PLATE_ROTATE_OLD, PLATE_ROTATE_NEW)
    nbk.sub(PLATE_CALLS_OLD, PLATE_CALLS_NEW)
    nbk.sub(PAIR_TURN_OLD, PAIR_TURN_NEW)

    nbk.sub(CAPTURE_PHASE_OLD, CAPTURE_PHASE_NEW)
    nbk.sub(CAPTURE_BRANCH_OLD, CAPTURE_BRANCH_NEW)
    nbk.sub(CAPTURE_RECORD_OLD, CAPTURE_RECORD_NEW)
    nbk.sub(CAPTURE_SIDECAR_OLD, CAPTURE_SIDECAR_NEW)
    # The probe and the sweep both place a camera this way, and both read the sentinel the same wrong way.
    branch_cells = nbk.find_all(PROBE_BRANCH_OLD)
    assert len(branch_cells) == 2, f"expected the probe and the sweep to share this placement, found {len(branch_cells)} cell(s)"
    for index in branch_cells:
        nbk.edit_at(index, PROBE_BRANCH_OLD, PROBE_BRANCH_NEW)
    nbk.sub(PROBE_RECORD_OLD, PROBE_RECORD_NEW)

    nbk.edit(HERO_OLD, HERO_OLD, HERO_NEW, count=1)
    nbk.edit(TURNTABLE_OLD, TURNTABLE_OLD, TURNTABLE_NEW, count=2)
    nbk.edit(PLATES_JOB_OLD, PLATES_JOB_OLD, PLATES_JOB_NEW, count=1)
    nbk.edit(MDL_JOB_OLD, MDL_JOB_OLD, MDL_JOB_NEW, count=1)

    nbk.sub(IMPORTS_OLD, IMPORTS_NEW)
    nbk.sub(EXIT_OLD, EXIT_NEW)
    nbk.sub(COMPLETE_OLD, COMPLETE_NEW)
    nbk.sub(LANE_READ_OLD, LANE_READ_NEW)
