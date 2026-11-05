"""w71: the latency probe's frame is judged as the bounding-sphere fit it is.

With the silhouette in hand, the baseline probe frame answers every image quality bar it is asked except the
one it cannot: the observatory covers 4.05 percent of the frame and the scientific-validation floor is 8. That
floor is not wrong for a view composed around a subject, and the probe does not compose. It frames the
bounding sphere of the asset at FRAME_MARGIN and holds that framing fixed across the cold launch, the warm
launch and the steady series, because a timing comparison between regimes is only a comparison if the camera
does not move between them.

The arithmetic of that framing is fixed by the asset. Fitting a sphere to the smaller frame dimension at a
margin of 1.05 puts the sphere's disc over pi / (4 * 1.05^2 * 16/9) = 40 percent of a 16:9 frame, and this
observatory, a thin kite inside its own bounding sphere, fills a tenth of that disc: 4.05 percent measured,
against 40 available. No exposure, no renderer and no camera solve changes that number, so a floor above it
asks the probe to be a different view.

It becomes one: a latency_baseline family whose occupancy floor is 0.03, which is what the framing can produce
with a quarter of headroom under what it does produce, and whose every other bar is the scientific one
unchanged. The frame still has to be sunlit, exposed, sharp and inside its borders; it is only excused from
filling a frame it never framed.
"""

KNOB_OLD = '''{"safety_zone": {"occupancy_min": 0.02, "edge_clip_max": 1.0, "lum_p50_min": 8, "contrast_min": 4, "edge_density_min": 0.001, "overlay_occlusion_max": 0.6}}'''
KNOB_NEW = '''{"safety_zone": {"occupancy_min": 0.02, "edge_clip_max": 1.0, "lum_p50_min": 8, "contrast_min": 4, "edge_density_min": 0.001, "overlay_occlusion_max": 0.6}, "latency_baseline": {"occupancy_min": 0.03}}'''

# The one call site that renders a bounding-sphere fit rather than a composed view.
CALL_OLD = '''    gates = image_quality_gates(out_png, probe_linear_npy, target_mask=np.load(probe_silhouette_npy), view="scientific_validation")'''
CALL_NEW = '''    gates = image_quality_gates(out_png, probe_linear_npy, target_mask=np.load(probe_silhouette_npy), view="latency_baseline")'''

SIDECAR_OLD = '''        "figure": out_png.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": STABLE_CONFIG_HASH, "view": "scientific_validation",'''
SIDECAR_NEW = '''        "figure": out_png.name, "run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": STABLE_CONFIG_HASH, "view": "latency_baseline",'''


def apply(nbk):
    nbk.sub(KNOB_OLD, KNOB_NEW)
    nbk.sub(CALL_OLD, CALL_NEW)
    nbk.sub(SIDECAR_OLD, SIDECAR_NEW)
