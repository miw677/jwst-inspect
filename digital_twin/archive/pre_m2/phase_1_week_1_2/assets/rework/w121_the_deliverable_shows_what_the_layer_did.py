#!/usr/bin/env python3
"""Render the delivered asset beside the authored one inside the notebook, from one camera under one light.

The published findings carried this comparison as a deck figure built outside the run, which makes the notebook the
only place the evidence does not exist. This adds it as two ordinary capture jobs and one figure: the delivered
appearance and the authored appearance, the same stage wrapper, camera, exposure and sample count, differing only in
whether the authored material layer is composed. The Sun is re-aimed off the camera axis rather than taken from the
epoch, because the shield keeps the optics dark at every real epoch and a comparison of surfaces needs them lit.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nbedit

KNOBS = '''# Delivered-against-authored ablation (section 9.4.7): one camera, one light, two stages that differ only in whether
# the authored material layer is composed. The Sun is re-aimed off the camera axis because the shield keeps the optics
# dark at every real epoch, so a frame that compares surfaces is a lighting study rather than epoch radiometry.
ABLATION_AZ_DEG = knob("ABLATION_AZ_DEG", 35.0, float, units="degrees", source_note="stage azimuth of the ablation camera, the aspect the material pair has been framed at since the first deck figure, so the two are read side by side")
ABLATION_ELEV_DEG = knob("ABLATION_ELEV_DEG", 20.0, float, units="degrees")
ABLATION_SUN_LIFT = knob("ABLATION_SUN_LIFT", 0.6, float, units="fraction of the camera direction", source_note="how far the ablation Sun is lifted toward the stage up axis from the camera direction. At 0 it is a flat headlight and the specular response it exists to show disappears; the default puts the source about 25 degrees off the camera axis, which shades the derived normals and separates the roughness tiers")
'''

JOB_MATH = '''# The ablation Sun, derived from the ablation camera rather than written down: lifted toward the stage up axis by
# ABLATION_SUN_LIFT so the surfaces shade, and reported with the angle it ended up at.
_abl_az, _abl_elev = math.radians(ABLATION_AZ_DEG), math.radians(ABLATION_ELEV_DEG)
_abl_cam = np.array([math.cos(_abl_elev) * math.cos(_abl_az), math.cos(_abl_elev) * math.sin(_abl_az), math.sin(_abl_elev)])
_abl_lifted = _abl_cam + np.array([0.0, 0.0, ABLATION_SUN_LIFT])
ablation_sun_dir = [float(v) for v in _abl_lifted / np.linalg.norm(_abl_lifted)]
ablation_sun_offset_deg = float(np.degrees(np.arccos(float(_abl_cam @ (_abl_lifted / np.linalg.norm(_abl_lifted))))))
'''

JOBS = '''    {"name": "ablation_delivered", "view": "scientific_validation", "stage": str(CHECK_STAGES["scene_check_model_a"]), "mode": "pt", "width": RENDER_W, "height": RENDER_H, "spp": RENDER_SPP,
     "frames": 1, "camera": {"orbit_start_deg": ABLATION_AZ_DEG, "orbit_span_deg": 0, "elev_deg": ABLATION_ELEV_DEG}, "frame_margin": FRAME_MARGIN,
     "phase_angle_deg": None, "sun_dir": ablation_sun_dir, "autofit_target_frac": 0.0,
     "annotators": ["rgb", "instance_id_segmentation"], "apply_semantics": False},
    {"name": "ablation_authored", "view": "scientific_validation", "stage": str(appearance_check_model_a), "mode": "pt", "width": RENDER_W, "height": RENDER_H, "spp": RENDER_SPP,
     "frames": 1, "camera": {"orbit_start_deg": ABLATION_AZ_DEG, "orbit_span_deg": 0, "elev_deg": ABLATION_ELEV_DEG}, "frame_margin": FRAME_MARGIN,
     "phase_angle_deg": None, "sun_dir": ablation_sun_dir, "autofit_target_frac": 0.0,
     "annotators": ["rgb", "instance_id_segmentation"], "apply_semantics": False},
'''

FIGURE_MD = '''<a id="sec9-4-7"></a>
### 9.4.7 Delivered Against Authored

The two frames below are the whole appearance workstream in one comparison: the delivered asset as it ships, and the same stage with the authored material layer composed over it. One camera, one light, one exposure, one sample count, and the same semantics and membrane overlays on both sides, so the only variable left is whether the recovered maps, the recorded roughness and specular, and the derived tangent normals are bound.

The Sun is re-aimed off the camera axis for this pair alone. At every real epoch the sunshield keeps the optics in shadow, which is what the shield is for, so a frame that shows what the material work did to the gold is a lighting study and is labelled as one rather than reported as epoch radiometry.

Read the difference panel rather than the two frames alone. The change this phase authored is smaller than the retired overlay's was, and that is the finding: that overlay bound ten maps as pigment where the recovered record holds nine of them as bump or reflection data, so it moved the frame loudly in the wrong direction.
'''

FIGURE_CODE = '''# The delivered stage beside the authored one, plus where they differ. Both frames come from the same camera, light
# and sample count, so the difference panel carries the authored material layer and nothing else.
TEL.set_phase("9.4 delivered against authored")
ablation_dirs = {name: DIR_CAPTURE / f"ablation_{name}" for name in ("delivered", "authored")}
ablation_png = {name: sorted(path.glob("rgb_f*.png")) for name, path in ablation_dirs.items()}
assert all(ablation_png.values()), (
    f"the ablation pair wrote no frame in {[str(p) for p in ablation_dirs.values()]}, so the appearance workstream has "
    f"no before and after of its own; the two jobs are in the scientific lane of section 9.2.1")
ablation_frames = {name: cp.asarray(plt.imread(str(files[0]))[..., :3]).astype(cp.float32) for name, files in ablation_png.items()}
assert ablation_frames["delivered"].shape == ablation_frames["authored"].shape, (
    f"the ablation frames differ in shape ({ablation_frames['delivered'].shape} against "
    f"{ablation_frames['authored'].shape}), so they were not rendered at one camera and cannot be differenced")

# The subject is the instance mask of the authored frame, which is the same geometry in both.
_abl_seg = sorted(ablation_dirs["authored"].glob("instance_id_segmentation_f*.npy"))
_abl_ids = np.load(str(_abl_seg[0])) if _abl_seg else None
_abl_ids = _abl_ids[..., 0] if _abl_ids is not None and _abl_ids.ndim > 2 else _abl_ids
ablation_subject = (cp.asarray(_abl_ids != 0) if _abl_ids is not None
                    else cp.maximum(ablation_frames["delivered"].max(axis=2), ablation_frames["authored"].max(axis=2)) > 0.01)
assert bool(ablation_subject.any()), "the ablation frames carry no subject pixels, so there is nothing to compare"

_abl_diff = cp.abs(ablation_frames["delivered"] - ablation_frames["authored"]).mean(axis=2)
_abl_ssim = ssim_map(ablation_frames["delivered"].mean(axis=2), ablation_frames["authored"].mean(axis=2), SSIM_WINDOW)
ablation_metrics = {
    "subject_px": int(ablation_subject.sum()), "subject_frac": float(ablation_subject.mean()),
    "subject_ssim": float(_abl_ssim[ablation_subject].mean()),
    "subject_mean_abs_diff_255": float(_abl_diff[ablation_subject].mean() * 255.0),
    "subject_p99_abs_diff_255": float(cp.percentile(_abl_diff[ablation_subject], 99) * 255.0),
    "sun_offset_from_camera_deg": round(ablation_sun_offset_deg, 2), "spp": RENDER_SPP,
    "camera": {"az_deg": ABLATION_AZ_DEG, "elev_deg": ABLATION_ELEV_DEG, "frame_margin": FRAME_MARGIN},
}

# Print space goes to the observatory rather than to the sky around it.
_abl_rows = cp.asnumpy(ablation_subject.any(axis=1)).nonzero()[0]
_abl_cols = cp.asnumpy(ablation_subject.any(axis=0)).nonzero()[0]
_abl_pad = int(0.04 * max(ablation_subject.shape))
_abl_box = (slice(max(int(_abl_rows.min()) - _abl_pad, 0), min(int(_abl_rows.max()) + _abl_pad + 1, ablation_subject.shape[0])),
            slice(max(int(_abl_cols.min()) - _abl_pad, 0), min(int(_abl_cols.max()) + _abl_pad + 1, ablation_subject.shape[1])))

fig, axes = plt.subplots(1, 3, figsize=(FIG_W_WIDE, FIG_W_WIDE / 3 * 0.78))
for ax, (title, img, cmap, vmax) in zip(axes, [
    ("delivered: 47 materials, no image bound to any of them", cp.asnumpy(ablation_frames["delivered"][_abl_box]), None, None),
    ("authored: recovered maps by recorded role, recorded roughness and specular, derived normals",
     cp.asnumpy(ablation_frames["authored"][_abl_box]), None, None),
    ("what the material layer changed", cp.asnumpy(_abl_diff[_abl_box]), "inferno", TRIPTYCH_DIFF_CLIP),
]):
    ax.imshow(np.clip(img, 0, 1) if img.ndim == 3 else img, cmap=cmap, vmax=vmax)
    ax.set_title(title, fontsize=FONT_SMALL, wrap=True)
    ax.axis("off")
fig.suptitle(f"Delivered against authored: one camera at azimuth {ABLATION_AZ_DEG:.0f} elevation {ABLATION_ELEV_DEG:.0f}, "
             f"one Sun {ablation_sun_offset_deg:.0f} degrees off the camera axis, {RENDER_SPP} samples per pixel.\\n"
             f"Structural similarity over the spacecraft {ablation_metrics['subject_ssim']:.3f}, mean absolute difference "
             f"{ablation_metrics['subject_mean_abs_diff_255']:.1f} of 255 on {ablation_metrics['subject_px']:,} subject pixels.",
             fontsize=FONT_MED)
save_fig(fig, "material_layer_ablation.png", data=ablation_metrics, kind="plate",
         sources=[CHECK_STAGES["scene_check_model_a"], appearance_check_model_a],
         decides="what the authored material layer changes about the rendered asset, as the delivered frame, the authored frame and the difference between them from one camera.",
         bar=f"the two frames differ in the composed material layer and in nothing else: same stage wrapper, camera, Sun, exposure and {RENDER_SPP} samples per pixel",
         samples=f"1 frame pair at {ablation_frames['authored'].shape[1]}x{ablation_frames['authored'].shape[0]}, {ablation_metrics['subject_px']:,} subject pixel(s), SSIM window {SSIM_WINDOW}")
plt.show()
atomic_write_text(DIR_REPORTS / "material_layer_ablation.json", json.dumps(ablation_metrics, indent=2, default=str),
                  producer="9.4.7 delivered against authored",
                  sources=[CHECK_STAGES["scene_check_model_a"], appearance_check_model_a],
                  note="the delivered and authored frames of one camera, scored on the subject mask the authored frame's instance ids define")
print(f"delivered against authored: structural similarity {ablation_metrics['subject_ssim']:.4f} over "
      f"{ablation_metrics['subject_px']:,} subject pixel(s), mean absolute difference "
      f"{ablation_metrics['subject_mean_abs_diff_255']:.2f} of 255, Sun {ablation_sun_offset_deg:.1f} degrees off the camera axis")
'''


def main():
    nb = nbedit.Notebook(backup_tag="w121_ablation")

    # ------------------------------------------------------------------ knobs, before the registry freezes
    nb.sub("# Retired: the baseline now frames with the capture suite's hero camera and margin so the probe and the",
           KNOBS + "# Retired: the baseline now frames with the capture suite's hero camera and margin so the probe and the")

    # ------------------------------------------------------------------ the authored-appearance twin of the scene check
    anchor = 'scene_check_model_a_annotated = author_wrapper(DIR_USD / "scene_check_model_a_annotated.usda", MODEL_A_USDC, "/root", model_a_deactivate, sublayers=("semantics_model_a.usda", "overlays_annotations.usda", membrane_separation_path.name))'
    nb.sub(anchor, anchor + "\n"
           "# The same wrapper over the flattened authored composition, so the ablation pair differs in the material\n"
           "# layer and in nothing else. It stays out of CHECK_STAGES: the validator lane scores the delivered asset.\n"
           'appearance_check_model_a = author_wrapper(DIR_USD / "appearance_check_model_a.usda", textured_stage_path, "/root", model_a_deactivate, sublayers=("semantics_model_a.usda", membrane_separation_path.name))\n'
           'record_artifact(appearance_check_model_a, sources=[textured_stage_path, SEMANTICS_LAYER],\n'
           '                note="authored-appearance twin of the scene check, rendered against it in section 9.4.7")')

    # ------------------------------------------------------------------ the two capture jobs
    nb.sub("scientific_jobs = [", JOB_MATH + "scientific_jobs = [")
    nb.sub('    {"name": "semantic_view", "view": "semantic_debug",', JOBS + '    {"name": "semantic_view", "view": "semantic_debug",')

    # ------------------------------------------------------------------ the section, after 9.4.6 and before 9.5
    nb.insert_after("# Material plates and the annotated safety view, each scored on segmentation-derived masks by its view family's gates;",
                    [("markdown", FIGURE_MD.rstrip("\n")), ("code", FIGURE_CODE.rstrip("\n"))])

    # ------------------------------------------------------------------ the contents list the tests hold to the headings
    nb.sub("    - [9.4.6 Material Plates & Safety View Gates](#sec9-4-6)",
           "    - [9.4.6 Material Plates & Safety View Gates](#sec9-4-6)\n    - [9.4.7 Delivered Against Authored](#sec9-4-7)")

    nb.save()


if __name__ == "__main__":
    main()
