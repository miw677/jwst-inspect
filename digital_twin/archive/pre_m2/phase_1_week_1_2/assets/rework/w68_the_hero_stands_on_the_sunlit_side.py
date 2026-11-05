"""w68: the presentation frame is taken from the hemisphere the sun lights.

The hero camera was placed at a stage azimuth of 35 degrees. The sun for this epoch comes from stage azimuth
123, so the camera stood 88 degrees off the sun line, looking at the terminator: 1.4 percent of the
observatory's silhouette in that frame carries direct sunlight, and the picture is a black frame with a faintly
lit mirror rim in it. That is a correct rendering of a body seen from its shadowed side, and it is not a
presentation frame.

The capture suite already places a camera by phase angle when a job asks for one, on the cone of constant
Sun-target-camera angle with the job's azimuth spinning the camera around the sun axis. The hero asks for one
now. At phase angle p, the sunlit share of a convex body's visible disc is (1 + cos p) / 2, so 35 degrees puts
91 percent of what the camera sees in sunlight while keeping enough of an angle for the shading to describe the
shape; at zero the camera sits on the sun line and the subject is lit flat, with no shadow anywhere to read
depth from.

The turntables keep their stage azimuth, and say why in the same place: a 360 degree orbit is degenerate on a
phase cone, which is the whole reason the capture suite lets a job choose.
"""

KNOB_OLD = '''HERO_AZ_DEG = knob("HERO_AZ_DEG", 35.0, float)'''
KNOB_NEW = '''HERO_PHASE_ANGLE_DEG = knob("HERO_PHASE_ANGLE_DEG", 35.0, float, units="degrees", source_note="Sun-target-camera angle the hero camera is placed at, so the presentation frame is taken from the hemisphere the sun lights. The sunlit share of a convex body's visible disc is (1 + cos p) / 2, which is 0.91 here; at 0 the camera sits on the sun line and the subject is lit flat. Measured on this stage: the previous stage-azimuth placement stood 88 degrees off the sun line and 1.4 percent of the silhouette carried sunlight")
HERO_AZ_DEG = knob("HERO_AZ_DEG", 35.0, float, units="degrees", source_note="with HERO_PHASE_ANGLE_DEG set, this spins the hero camera around the sun axis on the constant-phase cone, choosing which aspect of the observatory the lit frame shows rather than how much of it is lit")'''

JOB_OLD = '''     "annotators": ["rgb", "semantic_segmentation", "HdrColor"], "apply_semantics": True, "phase_angle_deg": None, "fill_intensity": HERO_FILL_INTENSITY, "rim_intensity": HERO_RIM_INTENSITY},'''
JOB_NEW = '''     "annotators": ["rgb", "semantic_segmentation", "HdrColor"], "apply_semantics": True, "phase_angle_deg": HERO_PHASE_ANGLE_DEG, "fill_intensity": HERO_FILL_INTENSITY, "rim_intensity": HERO_RIM_INTENSITY},'''

# Both turntables keep the stage azimuth. The comment above the job list is where a reader looks for the reason.
TURNTABLE_OLD = '''presentation_jobs = ['''
TURNTABLE_NEW = '''# The hero rides the constant-phase cone around the sun (HERO_PHASE_ANGLE_DEG) so its frame is lit; the two
# turntables keep the stage's own azimuth with an explicit null, because a 360 degree orbit is degenerate on a
# phase cone and an orbit is what a turntable is. Their dark frames are the shadowed side of the body and the
# series gate reads the brightest frame, which is the same distinction stated for a series instead of a frame.
presentation_jobs = ['''


def apply(nbk):
    nbk.sub(KNOB_OLD, KNOB_NEW)
    nbk.sub(JOB_OLD, JOB_NEW)
    nbk.sub(TURNTABLE_OLD, TURNTABLE_NEW)
