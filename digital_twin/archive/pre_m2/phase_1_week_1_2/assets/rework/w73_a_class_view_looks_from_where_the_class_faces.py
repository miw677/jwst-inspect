"""w73: a class view searches directions in the stage's frame, and carries its own light when the Sun cannot reach.

Five of the six class-targeted views clear their occupancy bar. The sixth, the primary mirror, came back at
0.02 percent of frame with sixteen of its eighteen segments invisible, and the direction search reported that
none of its twenty-five candidates did any better than the seed. The reason is in the placement code rather
than in the asset. A job that names a phase angle has its camera placed by `sun_relative_offset`, which spins
the camera around the Sun axis at a fixed Sun-target-camera angle; the elevation argument is not read at all
in that branch. Class views never set `phase_angle_deg`, so they inherited the run's thirty degrees, and the
search that looked like eight azimuths at three elevations was in fact twenty-four points on one circle,
every one of them within thirty degrees of the Sun line.

The primary mirror is the one component on this observatory that is guaranteed never to be found there. Its
segments span y -3.05 to 3.05 and z 2.98 to 9.57 in a slab 0.41 units thick about x = 1.05, so the array faces
along x; the Sun at the hero epoch lies along (-0.55, 0.84, 0.00), which puts the mirror face 123 degrees from
the light. That is what the sunshield is for. Searching a cone around the Sun for a surface the sunshield
exists to shade can only ever return the tower housing behind it, which is what the frame shows.

So the search is given back the sphere: a job that fixes its phase angle searches its cone and is told so,
and every other job searches azimuths across six elevation bands from -75 to +75, no direction on the sphere
more than fifteen degrees from a searched band. And because a component in permanent shade renders black
however well it is framed, the class views take the camera-mounted fill the presentation frames already use,
at an intensity that puts a diffuse surface an order of magnitude above the run's sunlight floor. The fill is
a presentation light and the sidecar has always recorded it as one: these frames are evidence that a labelled
component is separable in pixels, not radiometry, and the run's radiometry comes from frames that have none.
"""

# The elevation argument only ever mattered for the jobs that leave the phase angle alone; those jobs now get
# bands coarse enough to be cheap and fine enough that nothing on the sphere is far from one.
ELEVS_OLD = '''CLASS_VIEW_SEARCH_ELEVS_DEG = knob("CLASS_VIEW_SEARCH_ELEVS_DEG", "-30,0,30", source_note="elevations paired with every searched azimuth")'''
ELEVS_NEW = '''CLASS_VIEW_SEARCH_ELEVS_DEG = knob("CLASS_VIEW_SEARCH_ELEVS_DEG", "-75,-45,-15,15,45,75", source_note="elevations paired with every searched azimuth, six bands spanning the sphere so no direction is more than 15 degrees from a searched one; the three-band grid could not see a component whose face is 60 degrees off the horizontal")
CLASS_VIEW_FILL_SOLAR_FRAC = knob("CLASS_VIEW_FILL_SOLAR_FRAC", 1.0, float, units="fraction of the epoch Sun's intensity", source_note="camera-mounted light for the class views, expressed against the Sun the same run authors rather than as a bare number. The primary mirror faces 123 degrees from the Sun at this epoch because the sunshield exists to keep it there, so under the epoch Sun alone its evidence frame is black from every direction it can be seen from; at the Sun's own strength the component is exposed on the same scale as every other frame in the run. It is a presentation light, recorded as one in every sidecar, and no radiometric result is read off these frames")'''

# The class views were the only jobs that took the run's phase angle without meaning to.
JOB_OLD = '''     "frame_margin": spec["fit"], "frame_on_paths": spec["paths"], "autofit_target_frac": CLASS_VIEW_AUTOFIT_TARGET_FRAC, "angle_search": CLASS_VIEW_ANGLE_SEARCH,
     "annotators": ["rgb", "semantic_segmentation", "instance_id_segmentation"], "apply_semantics": False,
     "target_class": spec["class"]}'''
JOB_NEW = '''     "frame_margin": spec["fit"], "frame_on_paths": spec["paths"], "autofit_target_frac": CLASS_VIEW_AUTOFIT_TARGET_FRAC, "angle_search": CLASS_VIEW_ANGLE_SEARCH,
     "annotators": ["rgb", "semantic_segmentation", "instance_id_segmentation"], "apply_semantics": False,
     # A class view asks where a component can be seen from, which is a question about the stage and not about the Sun: on the
     # run's phase cone the search covers a circle thirty degrees from the light, and the one component the sunshield exists to
     # shade is never on it. The light follows the camera, because that same component renders black wherever it is framed from.
     "phase_angle_deg": None, "fill_solar_frac": CLASS_VIEW_FILL_SOLAR_FRAC, "rim_intensity": 0.0,
     "target_class": spec["class"]}'''

FILL_OLD = '''    fill = None
    if float(job.get("fill_intensity", 0)) > 0:
        # Presentation fill from the camera direction: with the physically correct epoch sun alone parts of the structure face away from the light and read black; the fill is documented in the sidecar and never enters validation renders.
        fill = UsdLux.DistantLight.Define(stage, "/World/_CaptureFill")
        fill.CreateIntensityAttr(float(job["fill_intensity"]))
        fill.CreateAngleAttr(float(CFG["fill_angle_deg"]))'''
FILL_NEW = '''    fill = None
    # A job may name its fill outright or ask for a share of the Sun this run authored. The second form exists for the
    # class views: a component the sunshield keeps in permanent shade is black under the epoch Sun from every direction
    # it can be seen from, and a fill quoted against that same Sun puts it on the exposure scale the rest of the run uses.
    fill_intensity = float(environment["sun"]["intensity"]) * float(job["fill_solar_frac"]) if float(job.get("fill_solar_frac", 0)) > 0 else float(job.get("fill_intensity", 0))
    if fill_intensity > 0:
        # Presentation fill from the camera direction: with the physically correct epoch sun alone parts of the structure face away from the light and read black; the fill is documented in the sidecar and never enters validation renders.
        fill = UsdLux.DistantLight.Define(stage, "/World/_CaptureFill")
        fill.CreateIntensityAttr(fill_intensity)
        fill.CreateAngleAttr(float(CFG["fill_angle_deg"]))'''

SIDECAR_OLD = '''                   "presentation_lights": {"fill_intensity": float(job.get("fill_intensity", 0)), "rim_intensity": float(job.get("rim_intensity", 0))},
                   "render_mode": render_mode_used, "requested_mode": job["mode"], "spp": job["spp"]'''
SIDECAR_NEW = '''                   "presentation_lights": {"fill_intensity": round(fill_intensity, 3), "rim_intensity": float(job.get("rim_intensity", 0)),
                                           "fill_solar_frac": float(job.get("fill_solar_frac", 0)) or None,
                                           "note": "camera-mounted lights; the frame's radiometry is not a measurement of the epoch illumination when either is nonzero"},
                   "render_mode": render_mode_used, "requested_mode": job["mode"], "spp": job["spp"]'''

PROSE_OLD = '''and why validation views are placed at a stated {VIEW_PHASE_ANGLE_DEG:.0f} degree phase angle rather than orbited into a hemisphere that is genuinely unlit."))'''
PROSE_NEW = '''and why validation views are placed at a stated {VIEW_PHASE_ANGLE_DEG:.0f} degree phase angle rather than orbited into a hemisphere that is genuinely unlit. The class-targeted views are the one exception, and for the same physics: they ask where a component can be seen from, which is a question about the stage rather than about the Sun, and one of them frames the primary mirror, which the sunshield exists to keep out of the light. Those views search stage directions and carry a camera-mounted light quoted as a share of this same Sun, recorded as a presentation light in every frame they write."))'''

SEARCH_OLD = '''        az_step = float(CFG["angle_search_az_step_deg"])
        elevs = [float(v) for v in str(CFG["angle_search_elevs_deg"]).split(",") if v.strip()]
        candidates = [(seed_az, seed_elev)] + [(i * az_step, el) for i in range(int(round(360.0 / az_step))) for el in elevs]'''
SEARCH_NEW = '''        az_step = float(CFG["angle_search_az_step_deg"])
        elevs = [float(v) for v in str(CFG["angle_search_elevs_deg"]).split(",") if v.strip()]
        # place_camera reads the elevation only for a job that leaves the phase angle alone; a job that fixes one is
        # placed on a cone around the Sun, where the azimuth is the only free coordinate. Pairing elevations with
        # azimuths there measures the same direction once per band and searches a circle while reporting a sphere,
        # which is how a component the sunshield keeps in shade came back invisible from "twenty-five" directions.
        if job_phase_deg is not None:
            candidates = [(seed_az, seed_elev)] + [(i * az_step, seed_elev) for i in range(int(round(360.0 / az_step)))]
            search_frame = f"the {job_phase_deg:g} degree phase cone around the Sun, where elevation does not move the camera"
        else:
            candidates = [(seed_az, seed_elev)] + [(i * az_step, el) for i in range(int(round(360.0 / az_step))) for el in elevs]
            search_frame = f"stage directions over {len(elevs)} elevation band(s)"'''

PRINT_OLD = '''        print(f"capture {name} direction search over {len(candidates)} candidates: azimuth {best_az} elevation {best_elev} shows the most of the class at {best_frac * 100:.2f} percent of frame (seed direction {seed_az}/{seed_elev})", flush=True)'''
PRINT_NEW = '''        print(f"capture {name} direction search over {len(candidates)} candidates on {search_frame}: azimuth {best_az} elevation {best_elev} "
              f"shows the most of the class at {best_frac * 100:.2f} percent of frame (seed direction {seed_az}/{seed_elev})", flush=True)'''


def apply(nbk):
    nbk.sub(ELEVS_OLD, ELEVS_NEW)
    nbk.sub(JOB_OLD, JOB_NEW)
    nbk.sub(FILL_OLD, FILL_NEW)
    nbk.sub(SIDECAR_OLD, SIDECAR_NEW)
    nbk.sub(PROSE_OLD, PROSE_NEW)
    nbk.sub(SEARCH_OLD, SEARCH_NEW)
    nbk.sub(PRINT_OLD, PRINT_NEW)
