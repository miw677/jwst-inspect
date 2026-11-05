"""w72: the hero is encoded from its own radiance through the run's exposure, and framed on its subject.

Moving the hero onto the sunlit hemisphere lit it and then blew it out: the sunlit part of the silhouette came
back at a median of 255 with zero contrast, every sunlit pixel clipped to white. The exposure was never the
run's. The hero composite was built from the rgb annotator, which is the renderer's own display output under
the renderer's own tone mapping, while every other measured frame in this run is encoded from its scene-linear
buffer by encode_display_host: reference albedo 0.18 fully lit by the epoch sun placed at display 0.18, then
the Reinhard white point and the sRGB transfer. The two agreed well enough to go unnoticed while the hero was
looking at a shadowed side and everything in frame was dark.

Through the run's own encode the same buffer is exposed rather than clipped. Measured on the frame this run
produced: the sunlit subject's 95th percentile radiance of 34.2 W/m2/sr lands at display 107 and its brightest
pixel at 239 W/m2/sr lands at 202, so the sunshield holds its shading and the specular highlights stay inside
the range instead of merging into one white shape. It also makes the presentation frame comparable with the
validation frames beside it, which is what a shared encode is for.

The framing changes with it. The hero silhouette covered 7.4 percent of the frame against a floor of 8, and its
bounding box reaches 62 percent of the way to the frame edge, so there is room to come closer: at a margin of
0.60 the same subject covers about 11.5 percent and still stands clear of every border by a fifth of the frame.
"""

MARGIN_OLD = '''HERO_FRAME_MARGIN = knob("HERO_FRAME_MARGIN", 0.75, float, units="bounding-sphere fit factor", source_note="tightened from 0.9 because the review measured 6.8 percent hero occupancy; gated by GATE_OCCUPANCY_MIN")'''
MARGIN_NEW = '''HERO_FRAME_MARGIN = knob("HERO_FRAME_MARGIN", 0.60, float, units="bounding-sphere fit factor", source_note="tightened again for the phase-cone placement, which shows the observatory at a narrower aspect: at 0.75 the silhouette covered 7.4 percent of the frame against a floor of 8, and its bounding box reached 62 percent of the way to the frame edge, so 0.60 puts about 11.5 percent of the frame on the subject and still leaves a fifth of the frame clear on every side; gated by GATE_OCCUPANCY_MIN above and by the frustum margin below")'''

HERO_OLD = '''    hero_rgba = np.load(DIR_CAPTURE / "hero_scene_check_model_a/rgb_f000.npy")'''
HERO_NEW = '''    # The renderer's own display output is the renderer's own exposure, and on the sunlit hemisphere it clipped
    # every lit pixel to white. The hero is encoded from its radiance by the transform that encodes every other
    # frame this run measures, so the presentation frame and the validation frames are the same picture of the
    # same light.
    hero_linear = np.load(DIR_CAPTURE / "hero_scene_check_model_a/HdrColor_f000.npy")
    hero_rgba = encode_display_host(hero_linear)'''

# The gates read the composite, and the composite is now this encode of that buffer.
GATES_OLD = '''    hero_gates = image_quality_gates(hero_path, DIR_CAPTURE / "hero_scene_check_model_a/HdrColor_f000.npy", target_mask=hero_mask_np, view="presentation")'''
GATES_NEW = '''    hero_gates = image_quality_gates(hero_path, hero_linear, target_mask=hero_mask_np, view="presentation")
    print(f"hero exposure: sunlit subject radiance p95 {np.percentile(hero_linear[..., :3].mean(axis=2)[hero_mask_np], 95):.1f} W/m2/sr "
          f"encodes to display {hero_gates['lum_p95']:.0f} of 255 through the run's own transform (exposure scale {EXPOSURE_SCALE:.6f}, white {TONEMAP_WHITE_SCALE})")'''


def apply(nbk):
    nbk.sub(MARGIN_OLD, MARGIN_NEW)
    nbk.sub(HERO_OLD, HERO_NEW)
    nbk.sub(GATES_OLD, GATES_NEW)
