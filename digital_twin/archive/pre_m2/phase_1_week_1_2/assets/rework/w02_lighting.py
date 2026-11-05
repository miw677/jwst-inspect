#!/usr/bin/env python3
"""W2: physically grounded lighting.

Derives the illumination of the scene from the measured TSIS-1 solar spectrum and the JWST ephemeris
instead of from renderer-unit literals, measures the renderer's radiometric response so those physical
irradiances can be expressed as UsdLux intensities, lights path tracing and real time from the same
environment, and replaces the uncontrolled display encode with a measured photographic exposure.
"""

# ---------------------------------------------------------------------------- A. knobs
KNOB_CELL = '''\
# Physical lighting knobs (G1-04, pulled into Phase 1). Everything the renderer is told about light is derived
# here from measured spectra, the ephemeris, and cited physical constants; no illumination literal survives
# downstream. The renderer's own response is measured rather than assumed, so an intensity is only ever a
# physical irradiance divided by a measured response.
SOLAR_BAND_VISIBLE_NM = tuple(float(x) for x in knob("SOLAR_BAND_VISIBLE_NM", ",".join(f"{u * 1000:.0f}" for u in NK_BAND_UM), units="nm", source_note="visible band an RGB path tracer transports; defaulted from the optical-constants band knob so the spectrum integration and the n/k coverage test cannot drift apart, and the TSIS-1 spectrum is integrated over it to get the irradiance the renderer is actually responsible for").split(","))
SOLAR_TSI_REFERENCE_W_M2 = knob("SOLAR_TSI_REFERENCE_W_M2", 1361.0, float, units="W/m2", source_note="total solar irradiance at 1 au, Kopp and Lean 2011 as adopted by the TSIS-1 HSRS release; used only to report what fraction of the total the tabulated 202-2730 nm band covers")
SUN_RADIUS_KM = knob("SUN_RADIUS_KM", 695700.0, float, units="km", source_note="IAU 2015 Resolution B3 nominal solar radius; sets the angular diameter of the distant light at the measured range")
EARTH_RADIUS_KM = knob("EARTH_RADIUS_KM", 6371.0, float, units="km", source_note="IUGG mean Earth radius; sets the earthshine solid angle at the measured Earth range")
EARTH_BOND_ALBEDO = knob("EARTH_BOND_ALBEDO", 0.306, float, source_note="Earth Bond albedo, NASA Earth Fact Sheet; upper bound on the fraction of intercepted sunlight Earth returns toward L2")
AU_KM = knob("AU_KM", 149597870.7, float, units="km", source_note="IAU 2012 Resolution B2 astronomical unit; the ephemeris ranges are in au")
SKY_TO_SUN_IRRADIANCE_RATIO = knob("SKY_TO_SUN_IRRADIANCE_RATIO", 1.0e-8, float, source_note="diffuse sky (zodiacal light plus integrated starlight) irradiance at L2 as a fraction of solar irradiance, order of magnitude from the ~22.5 mag/arcsec2 V-band background the JWST background model assumes; the star map supplies the direction distribution and this scalar supplies its magnitude, because the EXR carries display-normalised values and no radiometric unit")
DOME_TEXTURE = knob("DOME_TEXTURE", STAR_BG_EXR, Path, source_note="latlong star map driving the dome light in every render mode; the same file the measured-data audit inventories")
DOME_SAMPLE_STRIDE = knob("DOME_SAMPLE_STRIDE", moded(2, 8), int, source_note="row and column stride when measuring the star map's directional distribution on GPU; the distribution is smooth at 8k so a stride costs no accuracy and keeps the read inside a second")
LIGHTING_EPOCH = knob("LIGHTING_EPOCH", HERO_EPOCH, source_note="epoch whose measured Sun and Earth ranges set the irradiances; held equal to the hero epoch so every render in the run shares one illumination state")

# Exposure is a photographic decision made once, from measured quantities, and applied identically to every
# frame: a reference reflector fully lit by the epoch sun lands at a chosen display level. Nothing auto-exposes.
EXPOSURE_REFERENCE_ALBEDO = knob("EXPOSURE_REFERENCE_ALBEDO", 0.18, float, source_note="reflectance of the photographic mid-grey reference the exposure is anchored on; the standard 18 percent card, chosen so the encode is a stated convention rather than a tuned constant")
EXPOSURE_TARGET_DISPLAY = knob("EXPOSURE_TARGET_DISPLAY", 0.18, float, source_note="display-linear value the fully lit reference reflector maps to; equal to the reference albedo, which is the definition of a correctly exposed mid-grey")
TONEMAP_WHITE_SCALE = knob("TONEMAP_WHITE_SCALE", 4.0, float, source_note="extended Reinhard white point in units of the exposure reference, so a surface up to four times brighter than lit mid-grey still separates instead of clipping; the mirror and the sunshield are both well above unity")
DISPLAY_TRANSFER = knob("DISPLAY_TRANSFER", "srgb", valid="srgb|linear", source_note="opto-electronic transfer function applied after tone mapping when the scene-linear buffer is encoded to the 8-bit frames the gates measure")
VIEW_PHASE_ANGLE_DEG = knob("VIEW_PHASE_ANGLE_DEG", 30.0, float, units="deg", source_note="Sun-target-camera phase angle for scientific validation views. A body in sunlight against a sky eight decades darker is half unlit by construction, so a validation camera is placed at a stated low phase angle the way every spacecraft inspection camera is, instead of orbiting into the unlit hemisphere and then reporting the darkness as a render defect")
LIT_ALBEDO_FLOOR = knob("LIT_ALBEDO_FLOOR", 0.02, float, source_note="reflectance below which a surface could not be returning direct sunlight; the scene-linear radiance of a reflector this dark under the epoch sun is the floor that separates a sunlit pixel from a shadowed one, so the lit fraction of a frame is measured in physical units rather than against a display level")
EXPOSURE_EVIDENCE_JOBS = [tuple(p.split(":")) for p in knob("EXPOSURE_EVIDENCE_JOBS", "annotated_reference:0,material_plates:0", source_note="capture jobs whose scene-linear buffers carry the before-and-after exposure evidence; both keep the HdrColor array on disk, which is what the evidence needs").split(",")]
EXPOSURE_EVIDENCE_JOBS = [(name, int(frame)) for name, frame in EXPOSURE_EVIDENCE_JOBS]

# Radiometric response measurement: one short container job renders a Lambertian reference plate over a grid of
# light intensities and albedos and fits the renderer's radiance response, which is what converts a physical
# irradiance into a UsdLux intensity. The linearity of that fit is itself a reported result.
RADIOMETRY_INTENSITIES = tuple(float(x) for x in knob("RADIOMETRY_INTENSITIES", "250,500,1000,2000", source_note="UsdLux DistantLight intensities the reference plate is rendered at; four points over a factor of eight so the response fit has leverage and its linearity is testable").split(","))
RADIOMETRY_ALBEDOS = tuple(float(x) for x in knob("RADIOMETRY_ALBEDOS", "0.18,0.5,1.0", source_note="Lambertian reference albedos rendered at each intensity; a correct renderer is linear in both, and the cross terms test that").split(","))
RADIOMETRY_RES = knob("RADIOMETRY_RES", 256, int, units="px", source_note="reference plate render resolution; the measurement is a mean over a flat central crop so resolution buys nothing beyond noise averaging")
RADIOMETRY_SPP = knob("RADIOMETRY_SPP", 64, int, source_note="samples per pixel for the reference plate; a flat Lambertian plate under a distant light converges almost immediately")
RADIOMETRY_MASK_ERODE_PX = knob("RADIOMETRY_MASK_ERODE_PX", 2, int, units="px", source_note="pixels the segmentation mask of each reference plate is shrunk by before averaging, so no measured pixel is partially covered by the background")
RADIOMETRY_LINEARITY_R2_MIN = knob("RADIOMETRY_LINEARITY_R2_MIN", 0.999, float, source_note="coefficient of determination the intensity-times-albedo response fit must reach for the renderer to be treated as radiometrically linear; below it the physical intensity solve would not be valid and the run fails here rather than shipping a miscalibrated scene")
RADIOMETRY_TIME_LIMIT = knob("RADIOMETRY_TIME_LIMIT", "00:25:00", source_note="Slurm time limit for the single radiometric calibration step")
print("4.6.1 Physical Lighting & Radiometry Knobs: " + ", ".join(f"{_n}={str(globals()[_n])[:60]}" for _n in ['SOLAR_BAND_VISIBLE_NM', 'SKY_TO_SUN_IRRADIANCE_RATIO', 'EXPOSURE_REFERENCE_ALBEDO', 'VIEW_PHASE_ANGLE_DEG', 'RADIOMETRY_INTENSITIES']) + " (and 18 more binding(s))")
'''

# ---------------------------------------------------------------------------- C. host lighting model
LIGHTING_MD = '''\
<a id="sec7-4-3"></a>
### 7.4.3 Physical Lighting Model

Task G1-04 [feature engineering; simulation parametrization], pulled into Phase 1 because every image bar in weeks 1 and 2 is decided by illumination and the run was previously lighting the scene with renderer-unit literals a review had raised twice.

The scene's illumination is derived here, once, from measured inputs: the TSIS-1 HSRS solar spectrum integrated over the band an RGB renderer transports, scaled to the Sun range the JWST Horizons ephemeris reports at the lighting epoch; the star map supplying the sky's direction distribution against a cited magnitude; and earthshine computed from the measured Earth range, the Earth radius, and the Bond albedo. The output is an irradiance budget in W/m2 with provenance on every term, and it is the only source of light the renderer is given for the rest of the run.

The budget is the finding, not a formality. The three sources span eight decades, which is why an inspection frame of this subject cannot be exposed by accident and why the exposure below is solved rather than left to the renderer.
'''

LIGHTING_CODE = '''\
# Derive the illumination budget from measured spectra and the measured ephemeris. Every number below is either
# integrated from a file in the frozen corpus or computed from a cited constant registered as a knob.
TEL.set_phase("7.4 measured data")
_t_light = time.time()

# Solar irradiance at 1 au: trapezoidal integration of the tabulated TSIS-1 spectrum on GPU, over the full
# tabulated band and over the visible band separately. The visible figure is the one the renderer transports.
_solar_wl_nm = cp.asarray(solar_df["wavelength_nm"].to_cupy(), dtype=cp.float64)
_solar_irr = cp.asarray(solar_df["irradiance_w_m2_nm"].to_cupy(), dtype=cp.float64)
_solar_unc = cp.asarray(solar_df["uncertainty_w_m2_nm"].to_cupy(), dtype=cp.float64)
_order = cp.argsort(_solar_wl_nm)
_solar_wl_nm, _solar_irr, _solar_unc = _solar_wl_nm[_order], _solar_irr[_order], _solar_unc[_order]
solar_band_total_w_m2 = float(cp.trapezoid(_solar_irr, _solar_wl_nm))
_vis = (_solar_wl_nm >= SOLAR_BAND_VISIBLE_NM[0]) & (_solar_wl_nm <= SOLAR_BAND_VISIBLE_NM[1])
solar_visible_1au_w_m2 = float(cp.trapezoid(_solar_irr[_vis], _solar_wl_nm[_vis]))
# Both bounds on the integral's uncertainty are carried, because which one applies depends on how correlated
# the tabulated per-bin uncertainties are and the release does not state it. Treating them as independent adds
# them in quadrature and gives a number small enough to be misleading at fifty thousand bins; treating them as
# a fully correlated scale error adds them linearly. The linear bound is the one reported.
_dl = cp.diff(_solar_wl_nm[_vis])
_dl = cp.concatenate([_dl[:1], _dl])
solar_visible_unc_uncorrelated_w_m2 = float(cp.sqrt(cp.sum((_solar_unc[_vis] * _dl) ** 2)))
solar_visible_unc_w_m2 = float(cp.sum(_solar_unc[_vis] * _dl))
solar_band_coverage_frac = solar_band_total_w_m2 / SOLAR_TSI_REFERENCE_W_M2

# Measured Sun and Earth ranges at the lighting epoch, read straight from the Horizons vector tables.
_epoch_dt = dt.datetime.strptime(LIGHTING_EPOCH, "%Y-%m-%d %H:%M").replace(tzinfo=dt.timezone.utc)
_epoch_jd = _epoch_dt.timestamp() / 86400.0 + 2440587.5
ephemeris_tables_read = []
def ephemeris_state(body):
    """Return the measured range in au, the unit direction from the spacecraft toward that body, and the tabulated
    epoch actually used, from the Horizons vector table. The tables are spacecraft-relative-to-body position, so
    the direction toward the body is the negated position, normalised."""
    csv_path = sorted(EPHEMERIS_DIR.glob(f"jwst_horizons_vectors_{body}_*.csv"))[0]
    ephemeris_tables_read.append(csv_path)
    table = cudf.read_csv(str(csv_path), usecols=["datetime_jd", "datetime_str", "x", "y", "z", "range"])
    idx = int(cp.argmin(cp.abs(table["datetime_jd"].to_cupy() - _epoch_jd)))
    xyz = cp.asarray([float(table[axis].iloc[idx]) for axis in ("x", "y", "z")])
    direction = [float(v) for v in (-xyz / cp.linalg.norm(xyz))]
    row_jd = float(table["datetime_jd"].iloc[idx])
    return float(table["range"].iloc[idx]), direction, str(table["datetime_str"].iloc[idx]), abs(row_jd - _epoch_jd) * 24.0

sun_range_au, hero_sun_dir, sun_epoch_row, sun_epoch_offset_h = ephemeris_state("sun")
earth_range_au, hero_earth_dir, earth_epoch_row, earth_epoch_offset_h = ephemeris_state("earth")
assert sun_epoch_offset_h <= 6.0 and earth_epoch_offset_h <= 6.0, f"the lighting epoch {LIGHTING_EPOCH} is more than one 6-hour ephemeris sample from the nearest tabulated row (sun {sun_epoch_offset_h:.1f}h, earth {earth_epoch_offset_h:.1f}h)"

# Inverse-square scaling to the epoch, then the geometry of the source and of the two secondary terms.
_range_scale = (1.0 / sun_range_au) ** 2
solar_visible_w_m2 = solar_visible_1au_w_m2 * _range_scale
solar_total_w_m2 = solar_band_total_w_m2 * _range_scale
sun_angular_diameter_deg = math.degrees(2.0 * math.asin(SUN_RADIUS_KM / (sun_range_au * AU_KM)))
# Earthshine upper bound: Earth intercepts the solar beam over its disc, returns a Bond-albedo fraction of it,
# and that power spreads over the sphere at the measured range. Full phase is assumed, which is the bound, not
# the truth: at L2 the observer looks at Earth's night side, so the real term is far below this.
_earth_range_km = earth_range_au * AU_KM
earthshine_w_m2 = solar_visible_w_m2 * EARTH_BOND_ALBEDO * (EARTH_RADIUS_KM ** 2) / (4.0 * _earth_range_km ** 2)
earth_angular_diameter_deg = math.degrees(2.0 * math.asin(EARTH_RADIUS_KM / _earth_range_km))
sky_w_m2 = solar_visible_w_m2 * SKY_TO_SUN_IRRADIANCE_RATIO

# Star map directional distribution, solid-angle weighted on GPU. The EXR carries no radiometric unit, so what
# is taken from it is the shape of the sky, normalised to unit mean; the magnitude comes from the cited ratio.
_dome_buf = oiio.ImageBuf(str(DOME_TEXTURE))
assert not _dome_buf.has_error, f"cannot read the dome texture {DOME_TEXTURE}: {_dome_buf.geterror()}"
_dome = cp.asarray(_dome_buf.get_pixels(oiio.FLOAT)[::DOME_SAMPLE_STRIDE, ::DOME_SAMPLE_STRIDE, :3])
_dome_lum = _dome.mean(axis=2)
_theta = cp.linspace(0.0, cp.pi, _dome_lum.shape[0], dtype=cp.float32)[:, None]
_weight = cp.broadcast_to(cp.sin(_theta), _dome_lum.shape)
dome_mean_radiance = float((_dome_lum * _weight).sum() / _weight.sum())
dome_stats = {
    "file": DOME_TEXTURE.name, "sampled_shape": [int(_dome_lum.shape[0]), int(_dome_lum.shape[1])], "stride": DOME_SAMPLE_STRIDE,
    "solid_angle_weighted_mean": round(dome_mean_radiance, 8),
    "p50": round(float(cp.percentile(_dome_lum, 50)), 8), "p99": round(float(cp.percentile(_dome_lum, 99)), 6),
    "p99_99": round(float(cp.percentile(_dome_lum, 99.99)), 6), "max": round(float(_dome_lum.max()), 6),
    "peak_to_mean_ratio": round(float(_dome_lum.max()) / max(dome_mean_radiance, 1e-12), 1),
}
# A dome light's intensity multiplies its texture, so the texture's own solid-angle mean has to be divided out
# for the authored dome to deliver the intended irradiance rather than an arbitrary multiple of it.
dome_relative_intensity = sky_w_m2 / max(dome_mean_radiance, 1e-12)

irradiance_budget = cudf.DataFrame([
    {"source": "sun", "irradiance_w_m2": solar_visible_w_m2, "fraction_of_sun": 1.0,
     "angular_diameter_deg": round(sun_angular_diameter_deg, 4),
     "derivation": f"TSIS-1 HSRS integrated over {SOLAR_BAND_VISIBLE_NM[0]:.0f}-{SOLAR_BAND_VISIBLE_NM[1]:.0f} nm at 1 au ({solar_visible_1au_w_m2:.2f} W/m2), inverse-square scaled to the measured range {sun_range_au:.6f} au"},
    {"source": "earthshine", "irradiance_w_m2": earthshine_w_m2, "fraction_of_sun": earthshine_w_m2 / solar_visible_w_m2,
     "angular_diameter_deg": round(earth_angular_diameter_deg, 4),
     "derivation": f"full-phase upper bound from the measured Earth range {earth_range_au:.6f} au ({_earth_range_km:,.0f} km), Bond albedo {EARTH_BOND_ALBEDO}; the true term at L2 is smaller because the observer faces Earth's night side"},
    {"source": "diffuse_sky", "irradiance_w_m2": sky_w_m2, "fraction_of_sun": SKY_TO_SUN_IRRADIANCE_RATIO,
     "angular_diameter_deg": 360.0,
     "derivation": f"cited zodiacal-plus-starlight fraction {SKY_TO_SUN_IRRADIANCE_RATIO:.1e} of solar irradiance, distributed over the sphere by the measured {DOME_TEXTURE.name} direction map (peak-to-mean {dome_stats['peak_to_mean_ratio']:.0f}x)"},
])
lighting_dynamic_range_decades = math.log10(solar_visible_w_m2 / sky_w_m2)

# The exposure solve. A reference reflector of the stated albedo, fully lit by the epoch sun, radiates
# rho * E / pi and is required to land at the stated display level; that single ratio is the exposure and it is
# applied unchanged to every frame the run encodes.
exposure_reference_radiance = EXPOSURE_REFERENCE_ALBEDO * solar_visible_w_m2 / math.pi
EXPOSURE_SCALE = EXPOSURE_TARGET_DISPLAY / exposure_reference_radiance
exposure_stops_from_unity = math.log2(1.0 / EXPOSURE_SCALE)
# A pixel is treated as carrying direct sunlight when its radiance exceeds what the darkest plausible reflector
# would return under the epoch sun; below that it is in shadow, lit by terms eight decades weaker.
LIT_RADIANCE_FLOOR = LIT_ALBEDO_FLOOR * solar_visible_w_m2 / math.pi

lighting_model = {
    "epoch": LIGHTING_EPOCH, "epoch_jd": round(_epoch_jd, 6),
    "ephemeris": {"sun_row": sun_epoch_row, "sun_range_au": round(sun_range_au, 8), "earth_row": earth_epoch_row,
                  "earth_range_au": round(earth_range_au, 8), "earth_range_km": round(_earth_range_km, 1)},
    "solar_spectrum": {"file": SOLAR_CSV.name, "rows": int(len(solar_df)),
                       "tabulated_band_nm": [float(solar_df["wavelength_nm"].min()), float(solar_df["wavelength_nm"].max())],
                       "tabulated_band_total_1au_w_m2": round(solar_band_total_w_m2, 3),
                       "reference_tsi_w_m2": SOLAR_TSI_REFERENCE_W_M2,
                       "band_coverage_of_tsi": round(solar_band_coverage_frac, 4),
                       "visible_band_nm": list(SOLAR_BAND_VISIBLE_NM),
                       "visible_1au_w_m2": round(solar_visible_1au_w_m2, 3),
                       "visible_1au_uncertainty_w_m2": round(solar_visible_unc_w_m2, 4),
                       "visible_1au_uncertainty_model": "per-bin uncertainties summed linearly, the fully correlated bound; the uncorrelated quadrature bound is given beside it and the TSIS-1 release does not state which applies",
                       "visible_1au_uncertainty_uncorrelated_w_m2": round(solar_visible_unc_uncorrelated_w_m2, 5)},
    "irradiance_w_m2": {"sun": round(solar_visible_w_m2, 4), "earthshine": earthshine_w_m2, "diffuse_sky": sky_w_m2,
                        "sun_full_tabulated_band": round(solar_total_w_m2, 3)},
    "dynamic_range_decades": round(lighting_dynamic_range_decades, 2),
    "geometry": {"sun_angular_diameter_deg": round(sun_angular_diameter_deg, 4), "earth_angular_diameter_deg": round(earth_angular_diameter_deg, 4),
                 "direction_to_sun": [round(v, 8) for v in hero_sun_dir], "direction_to_earth": [round(v, 8) for v in hero_earth_dir],
                 "frame": "Horizons ecliptic frame, applied in the stage frame pending the V1/V2/V3 mapping"},
    "lit_radiance_floor_w_m2_sr": round(LIT_RADIANCE_FLOOR, 4),
    "dome": {**dome_stats, "relative_intensity_per_unit_irradiance": dome_relative_intensity},
    "exposure": {"reference_albedo": EXPOSURE_REFERENCE_ALBEDO, "target_display_linear": EXPOSURE_TARGET_DISPLAY,
                 "reference_radiance_w_m2_sr": round(exposure_reference_radiance, 4),
                 "scale": EXPOSURE_SCALE, "stops_below_unity": round(exposure_stops_from_unity, 2),
                 "tonemap": f"extended Reinhard, white point {TONEMAP_WHITE_SCALE}x the exposure reference",
                 "transfer": DISPLAY_TRANSFER},
    "phase_angle_deg": VIEW_PHASE_ANGLE_DEG,
}
LIGHTING_MODEL_PATH = DIR_REPORTS / "lighting_model.json"
atomic_write_text(LIGHTING_MODEL_PATH, json.dumps(lighting_model, indent=2), producer="7.4.3 physical lighting model",
                  sources=[SOLAR_CSV, DOME_TEXTURE] + ephemeris_tables_read, note="illumination budget and exposure solve derived from measured spectra and ephemeris")
step_done("lighting_model", sun_w_m2=round(solar_visible_w_m2, 2), decades=round(lighting_dynamic_range_decades, 2), exposure_scale=EXPOSURE_SCALE)
display(irradiance_budget)
print(f"7.4.3 Physical Lighting Model: sun {solar_visible_w_m2:.1f} W/m2 visible at range {sun_range_au:.5f} au (angular diameter {sun_angular_diameter_deg:.3f} deg), earthshine {earthshine_w_m2:.2e} W/m2, diffuse sky {sky_w_m2:.2e} W/m2, spanning {lighting_dynamic_range_decades:.1f} decades; exposure scale {EXPOSURE_SCALE:.4g} ({exposure_stops_from_unity:.1f} stops below unity) in {time.time() - _t_light:.1f}s")
display(Markdown(f"**Observation.** The tabulated TSIS-1 band carries {solar_band_coverage_frac * 100:.1f}% of the {SOLAR_TSI_REFERENCE_W_M2:.0f} W/m2 reference total solar irradiance, and {solar_visible_1au_w_m2:.0f} +/- {solar_visible_unc_w_m2:.1f} W/m2 of it falls in the {SOLAR_BAND_VISIBLE_NM[0]:.0f}-{SOLAR_BAND_VISIBLE_NM[1]:.0f} nm band an RGB renderer transports. Against that, earthshine is {solar_visible_w_m2 / earthshine_w_m2:,.0f} times weaker and the diffuse sky {1 / SKY_TO_SUN_IRRADIANCE_RATIO:,.0f} times weaker: the scene spans {lighting_dynamic_range_decades:.1f} decades of illumination. That is the physical reason an inspection frame of this subject is never accidentally well exposed, and it is why the exposure below is solved from the reference reflector rather than left to the renderer, and why validation views are placed at a stated {VIEW_PHASE_ANGLE_DEG:.0f} degree phase angle rather than orbited into a hemisphere that is genuinely unlit."))
'''

LIGHTING_FIG_CODE = '''\
# Visualise the derived illumination: what the renderer transports out of the measured spectrum, how far apart
# the three sources are, and how non-uniform the sky's direction distribution is.
fig, axes = plt.subplots(1, 3, figsize=(FIG_W_WIDE, FIG_H_STD))

_wl_host = cp.asnumpy(_solar_wl_nm)
_irr_host = cp.asnumpy(_solar_irr)
_cum = np.concatenate([[0.0], np.cumsum(np.diff(_wl_host) * 0.5 * (_irr_host[1:] + _irr_host[:-1]))])
axes[0].plot(_wl_host, _irr_host, color="#76b900", linewidth=0.7, label="TSIS-1 HSRS spectral irradiance")
axes[0].axvspan(*SOLAR_BAND_VISIBLE_NM, color="#1f78b4", alpha=0.15, label=f"transported band {SOLAR_BAND_VISIBLE_NM[0]:.0f}-{SOLAR_BAND_VISIBLE_NM[1]:.0f} nm")
axes[0].set_xlabel("wavelength (nm)")
axes[0].set_ylabel("spectral irradiance at 1 au (W/m$^2$/nm)")
axes[0].set_title(f"Measured solar spectrum\\n{solar_visible_1au_w_m2:.0f} W/m$^2$ in band of {solar_band_total_w_m2:.0f} W/m$^2$ tabulated")
_cum_ax = axes[0].twinx()
_cum_ax.plot(_wl_host, _cum / _cum[-1] * 100.0, color="#333333", linewidth=1.0, linestyle="--")
_cum_ax.set_ylabel("cumulative share of tabulated band (%)")
axes[0].legend(loc="upper right", fontsize=7)

_labels = irradiance_budget["source"].to_arrow().to_pylist()
_values = irradiance_budget["irradiance_w_m2"].to_arrow().to_pylist()
_bars = axes[1].bar(_labels, _values, color=["#76b900", "#1f78b4", "#8c564b"])
axes[1].set_yscale("log")
axes[1].set_ylabel("irradiance at the spacecraft (W/m$^2$, log)")
axes[1].set_title(f"Illumination budget at {LIGHTING_EPOCH}\\n{lighting_dynamic_range_decades:.1f} decades from sun to sky")
for _bar, _value in zip(_bars, _values):
    axes[1].annotate(f"{_value:.3g}", (_bar.get_x() + _bar.get_width() / 2, _value), textcoords="offset points", xytext=(0, 4), ha="center", fontsize=8)
axes[1].set_ylim(min(_values) / 20, max(_values) * 20)

_dome_host = cp.asnumpy(_dome_lum.ravel())
axes[2].hist(np.log10(np.clip(_dome_host, 1e-8, None)), bins=64, color="#8c564b", log=True)
axes[2].axvline(math.log10(max(dome_mean_radiance, 1e-12)), color="#76b900", linewidth=1.4, label=f"solid-angle mean {dome_mean_radiance:.3g}")
axes[2].set_xlabel("log$_{10}$ star map radiance (map units)")
axes[2].set_ylabel("texel count (log)")
axes[2].set_title(f"Sky direction distribution\\n{DOME_TEXTURE.name}, peak {dome_stats['peak_to_mean_ratio']:.0f}x the mean")
axes[2].legend(loc="upper right", fontsize=7)

fig.tight_layout()
save_fig(fig, "lighting_model.png", data=lighting_model, sources=[SOLAR_CSV, DOME_TEXTURE])
plt.show()
print(f"lighting model figure written; the dome carries a peak-to-mean radiance ratio of {dome_stats['peak_to_mean_ratio']:.0f}, so the sky is a direction map with structure rather than a uniform fill")
'''

# ---------------------------------------------------------------------------- D. radiometric calibration
RADIOMETRY_MD = '''\
<a id="sec7-4-4"></a>
### 7.4.4 Radiometric Response Calibration

An irradiance in W/m2 is not a UsdLux intensity, and no published table converts one to the other for this renderer build. So the conversion is measured: one container job renders a Lambertian reference plate normal to a distant light over a grid of light intensities and surface albedos, reads the scene-linear HdrColor buffer, and fits the plate's radiance against intensity times albedo.

Two results come out. The fit's slope is the renderer's response, and dividing the derived physical irradiance by it is what turns section 7.4.3's budget into the intensities the stage is authored with. The fit's linearity is a check on the renderer itself: a path tracer that is not linear in light intensity and surface albedo cannot carry a physical scale at all, and the run stops here rather than shipping a scene calibrated against a curve that is not a line.
'''

RADIOMETRY_SCRIPT_CODE = '''\
# Write the in-container radiometric calibration probe. It authors its own minimal stage, so it measures the
# renderer and nothing about the delivered asset, and every parameter arrives through the spec JSON.
TEL.set_phase("7.4 measured data")
RADIOMETRY_SCRIPT = \'\'\'# Radiometric response probe: render a Lambertian reference plate over a grid of distant-light intensities and
# albedos, read the scene-linear buffer, and report the radiance response. This script defines no numeric defaults.
import json
import math
import os
import time

spec = json.loads(open(os.environ["RADIOMETRY_SPEC"]).read())
for required in ("intensities", "albedos", "res", "spp", "mask_erode_px", "sun_angle_deg", "render_mode", "warmup_updates", "record_path", "seed"):
    assert required in spec, f"radiometry spec missing required key {required}; the probe carries no fallback values"

from isaacsim import SimulationApp
sim = SimulationApp({"headless": True, "width": int(spec["res"]), "height": int(spec["res"]),
                     "renderer": spec["render_mode"], "samples_per_pixel_per_frame": int(spec["spp"])})

import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade

rep.set_global_seed(int(spec["seed"]))
rep.orchestrator.set_capture_on_play(False)
ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)

# One plate per reference albedo, side by side in the z = 0 plane with normals along +z, so every albedo is
# measured in the same frame under the same light. Changing one plate's albedo between renders would recompile
# its material and measure each albedo under separately compiled shading; this measures them simultaneously.
plate_paths = []
pitch = 2.5
span = 1.0
for slot, albedo in enumerate(spec["albedos"]):
    cx = (slot - (len(spec["albedos"]) - 1) / 2.0) * pitch
    path = f"/World/Plate_{slot}"
    plate = UsdGeom.Mesh.Define(stage, path)
    plate.CreatePointsAttr([Gf.Vec3f(cx - span, -span, 0), Gf.Vec3f(cx + span, -span, 0),
                            Gf.Vec3f(cx + span, span, 0), Gf.Vec3f(cx - span, span, 0)])
    plate.CreateFaceVertexCountsAttr([4])
    plate.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    plate.CreateNormalsAttr([Gf.Vec3f(0, 0, 1)] * 4)
    plate.SetNormalsInterpolation("faceVarying")
    plate.CreateExtentAttr([Gf.Vec3f(cx - span, -span, 0), Gf.Vec3f(cx + span, span, 0)])
    material = UsdShade.Material.Define(stage, f"/World/Looks/Reference_{slot}")
    shader = UsdShade.Shader.Define(stage, f"/World/Looks/Reference_{slot}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(float(albedo), float(albedo), float(albedo)))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(plate.GetPrim()).Bind(material)
    plate_paths.append(path)

# The light travels along -z, so it lands square on the plate: the cosine factor is exactly one and the
# expected Lambertian radiance is albedo times irradiance over pi with no geometry left to get wrong.
sun = UsdLux.DistantLight.Define(stage, "/World/Sun")
intensity_attr = sun.CreateIntensityAttr(0.0)
sun.CreateAngleAttr(float(spec["sun_angle_deg"]))
UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(0, 0, 0))

cam = UsdGeom.Camera.Define(stage, "/World/Cam")
cam.CreateFocalLengthAttr(50.0)
cam.CreateHorizontalApertureAttr(20.955)
cam.CreateVerticalApertureAttr(20.955)
cam.CreateClippingRangeAttr(Gf.Vec2f(0.1, 1000.0))
_reach = (pitch * len(spec["albedos"]) / 2.0 + span) / math.tan(math.atan(20.955 / (2.0 * 50.0)))
UsdGeom.Xformable(cam.GetPrim()).AddTransformOp().Set(
    Gf.Matrix4d().SetLookAt(Gf.Vec3d(0, 0, _reach), Gf.Vec3d(0, 0, 0), Gf.Vec3d(0, 1, 0)).GetInverse())

for _ in range(int(spec["warmup_updates"])):
    sim.update()
rp = rep.create.render_product("/World/Cam", (int(spec["res"]), int(spec["res"])))
hdr = rep.AnnotatorRegistry.get_annotator("HdrColor")
hdr.attach([rp])
seg = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation")
seg.attach([rp])
rep.settings.set_render_pathtraced(samples_per_pixel=int(spec["spp"]))

def render():
    """Advance one accumulated frame and return its scene-linear buffer."""
    rep.orchestrator.step(rt_subframes=1, delta_time=0.0, wait_for_render=True)
    rep.orchestrator.wait_until_complete()
    return np.asarray(hdr.get_data())[..., :3].astype(np.float64)

# One discarded render so the first-accumulation quirk and shader compilation land outside every measurement,
# then the plate masks: each plate is located by its own segmentation identity rather than by a computed crop,
# so a projection convention cannot silently move the measurement onto the wrong plate or onto the background.
intensity_attr.Set(float(spec["intensities"][-1]))
render()
seg_data = seg.get_data()
seg_ids = np.asarray(seg_data["data"])
id_to_path = {int(k): v for k, v in seg_data.get("info", {}).get("idToLabels", {}).items() if str(k).isdigit()}
erode = int(spec["mask_erode_px"])
masks = []
for path in plate_paths:
    ids = [i for i, labelled in id_to_path.items() if labelled == path]
    assert ids, f"reference plate {path} has no segmentation identity in the rendered frame; the measurement would have no pixels"
    mask = np.isin(seg_ids, ids)
    # Shrink the mask off the plate edge so no measured pixel is partially covered by the background.
    interior = mask.copy()
    for shift in range(1, erode + 1):
        interior &= np.roll(mask, shift, 0) & np.roll(mask, -shift, 0) & np.roll(mask, shift, 1) & np.roll(mask, -shift, 1)
    assert interior.sum() > 64, f"reference plate {path} covers only {int(interior.sum())} interior pixel(s); the plate is too small in frame to measure"
    masks.append(interior)
print(f"radiometry plate masks: {[int(m.sum()) for m in masks]} interior pixel(s) per albedo {list(spec['albedos'])}", flush=True)

rows = []
for intensity in spec["intensities"]:
    t0 = time.time()
    intensity_attr.Set(float(intensity))
    frame = render()
    lum = frame.mean(axis=2)
    for albedo, mask in zip(spec["albedos"], masks):
        patch = lum[mask]
        rows.append({"intensity": float(intensity), "albedo": float(albedo), "radiance": float(patch.mean()),
                     "radiance_std": float(patch.std()), "pixels": int(mask.sum()), "frame_max": float(lum.max()),
                     "render_s": round(time.time() - t0, 3)})
        print(f"radiometry intensity {intensity:g} albedo {albedo:g} radiance {patch.mean():.6g} (std {patch.std():.3g} over {int(mask.sum())} px)", flush=True)
intensity_attr.Set(0.0)
dark = render().mean(axis=2)
dark_mean = float(np.concatenate([dark[m] for m in masks]).mean())
dark_std = float(np.concatenate([dark[m] for m in masks]).std())

record = {"samples": rows, "dark_radiance": dark_mean, "dark_radiance_std": dark_std,
          "res": int(spec["res"]), "plate_pixels": [int(m.sum()) for m in masks], "spp": int(spec["spp"]),
          "geometry": "coplanar Lambertian reference plates, one per albedo, distant light along their shared normal so the cosine factor is exactly one",
          "masking": "each plate located by its own instance-id segmentation identity and eroded off its edge",
          "buffer": "HdrColor, scene-linear",
          "albedo_definition": "the authored UsdPreviewSurface diffuseColor; any renderer-side normalisation of it is absorbed into the fitted response constant"}
tmp = spec["record_path"] + ".tmp"
with open(tmp, "w") as f:
    json.dump(record, f, indent=2)
os.replace(tmp, spec["record_path"])
print(f"radiometry done: {len(rows)} measurement(s), record {spec['record_path']}", flush=True)
sim.close()
\'\'\'
RADIOMETRY_SCRIPT_PATH = DIR_SRC / "radiometric_probe.py"
write_container_script(RADIOMETRY_SCRIPT_PATH, RADIOMETRY_SCRIPT, "7.4.4 radiometric calibration", "in-container Lambertian reference plate response probe")
print(f"radiometric probe written to {RADIOMETRY_SCRIPT_PATH} ({RADIOMETRY_SCRIPT_PATH.stat().st_size} bytes); {len(RADIOMETRY_INTENSITIES)} intensities x {len(RADIOMETRY_ALBEDOS)} albedos = {len(RADIOMETRY_INTENSITIES) * len(RADIOMETRY_ALBEDOS)} measurements per launch")
'''

RADIOMETRY_RUN_CODE = '''\
%%step_checkpoint radiometric_calibration first
# Run the response probe once, fit the renderer's radiance response, and convert the derived irradiance budget
# into the UsdLux intensities the rest of the run authors. Checkpointed, because it is one container launch.
mlflow_task_start("G1-04-radiometry")
_radiometry_record_path = DIR_REPORTS / "radiometric_calibration.json"
_radiometry_spec = {
    "intensities": list(RADIOMETRY_INTENSITIES), "albedos": list(RADIOMETRY_ALBEDOS),
    "res": RADIOMETRY_RES, "spp": RADIOMETRY_SPP, "mask_erode_px": RADIOMETRY_MASK_ERODE_PX,
    "sun_angle_deg": sun_angular_diameter_deg, "render_mode": RENDER_PT_MODE,
    "warmup_updates": CAPTURE_WARMUP_UPDATES, "seed": GLOBAL_SEED,
    "record_path": str(DIR_CAPTURE / "radiometry_raw.json"),
}
_radiometry_spec_path = DIR_CAPTURE / "radiometry_spec.json"
atomic_write_text(_radiometry_spec_path, json.dumps(_radiometry_spec, indent=2))
_radiometry_env = dict(os.environ)
_radiometry_env["RADIOMETRY_SPEC"] = str(_radiometry_spec_path)
_radiometry_cmd = gpu_step_cmd(0, PROBE_CPUS, PROBE_MEM, RADIOMETRY_TIME_LIMIT,
                               "/data:/data,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin",
                               "RADIOMETRY_SPEC,ACCEPT_EULA=Y,PRIVACY_CONSENT=Y",
                               f'/isaac-sim/python.sh "{RADIOMETRY_SCRIPT_PATH}"', container_image=CAPTURE_CONTAINER)
note(f"radiometric calibration: one contained Kit launch rendering {len(RADIOMETRY_INTENSITIES) * len(RADIOMETRY_ALBEDOS)} reference-plate frames at {RADIOMETRY_RES}px and {RADIOMETRY_SPP} spp")
_t_radiometry = time.time()
_radio_code, _radio_lines, _radio_timeout = run_streamed(_radiometry_cmd, RENDER_MAX_WALL_S, env=_radiometry_env,
                                                         on_line=lambda line: logger.info(f"radiometry: {line[:200]}"), label="radiometric_calibration")
assert not _radio_timeout and _radio_code == 0, f"radiometric calibration failed (exit {_radio_code}, timeout {_radio_timeout}); last output:\\n" + "\\n".join(_radio_lines[-25:])
_radio_raw = json.loads((DIR_CAPTURE / "radiometry_raw.json").read_text())

# Fit radiance = response * intensity * albedo / pi through the origin. A Lambertian plate lit head-on has no
# other free parameter, so a single slope is the whole model and its residuals are the linearity evidence.
radiometry_df = cudf.DataFrame(_radio_raw["samples"])
radiometry_df["drive"] = radiometry_df["intensity"] * radiometry_df["albedo"] / math.pi
_drive = radiometry_df["drive"].to_cupy()
_measured = radiometry_df["radiance"].to_cupy() - float(_radio_raw["dark_radiance"])
RENDERER_RADIANCE_RESPONSE = float((_drive * _measured).sum() / (_drive * _drive).sum())
_predicted = _drive * RENDERER_RADIANCE_RESPONSE
_ss_res = float(((_measured - _predicted) ** 2).sum())
_ss_tot = float(((_measured - _measured.mean()) ** 2).sum())
radiometry_r2 = 1.0 - _ss_res / max(_ss_tot, 1e-30)
radiometry_df["predicted"] = _predicted
radiometry_df["residual_frac"] = (_measured - _predicted) / cp.maximum(_predicted, 1e-12)
radiometry_max_residual = float(radiometry_df["residual_frac"].abs().max())
assert radiometry_r2 >= RADIOMETRY_LINEARITY_R2_MIN, f"the renderer's radiance response is not linear in intensity times albedo (R2 {radiometry_r2:.6f} against a {RADIOMETRY_LINEARITY_R2_MIN} floor, worst residual {radiometry_max_residual * 100:.1f}%); a physical light scale cannot be carried through a non-linear response, so the run stops here instead of authoring a miscalibrated stage"

# The conversion the rest of the run uses: a physical irradiance divided by the measured response is the
# UsdLux intensity that delivers it. Nothing downstream writes an illumination literal again.
def intensity_for_irradiance(irradiance_w_m2):
    """Return the UsdLux intensity that delivers this irradiance in W/m2, using the measured renderer response."""
    return float(irradiance_w_m2 / RENDERER_RADIANCE_RESPONSE)

SUN_INTENSITY_PHYSICAL = intensity_for_irradiance(solar_visible_w_m2)
EARTHSHINE_INTENSITY_PHYSICAL = intensity_for_irradiance(earthshine_w_m2)
DOME_INTENSITY_PHYSICAL = intensity_for_irradiance(sky_w_m2) / max(dome_mean_radiance, 1e-12)
radiometric_calibration = {
    "response_radiance_per_unit_drive": RENDERER_RADIANCE_RESPONSE,
    "model": "HdrColor radiance = response * intensity * albedo / pi, fitted through the origin on a head-on Lambertian plate",
    "r2": round(radiometry_r2, 8), "max_abs_residual_frac": round(radiometry_max_residual, 6),
    "r2_floor": RADIOMETRY_LINEARITY_R2_MIN,
    "dark_radiance": _radio_raw["dark_radiance"], "dark_radiance_std": _radio_raw["dark_radiance_std"],
    "samples": _radio_raw["samples"], "res": _radio_raw["res"], "plate_pixels": _radio_raw["plate_pixels"], "spp": _radio_raw["spp"],
    "geometry": _radio_raw["geometry"], "masking": _radio_raw["masking"], "albedo_definition": _radio_raw["albedo_definition"],
    "derived_intensities": {"sun": SUN_INTENSITY_PHYSICAL, "earthshine": EARTHSHINE_INTENSITY_PHYSICAL,
                            "dome_texture_multiplier": DOME_INTENSITY_PHYSICAL},
    "supersedes": {"RENDER_SUN": RENDER_SUN, "CAPTURE_SUN_INTENSITY": CAPTURE_SUN_INTENSITY,
                   "note": "the previous validation and capture sun intensities were renderer-unit literals raised by hand after a review found the frames too dark; both are retained here only to record what the physical solve replaced"},
    "wall_s": round(time.time() - _t_radiometry, 1),
}
atomic_write_text(_radiometry_record_path, json.dumps(radiometric_calibration, indent=2), producer="7.4.4 radiometric calibration",
                  sources=[RADIOMETRY_SCRIPT_PATH], note="measured renderer radiance response and the physical UsdLux intensities derived from it")
mlflow_task_end("G1-04-radiometry", metrics={"radiometry_r2": radiometry_r2, "sun_intensity_physical": SUN_INTENSITY_PHYSICAL})
step_done("radiometric_calibration", r2=round(radiometry_r2, 6), sun_intensity=round(SUN_INTENSITY_PHYSICAL, 1))
display(radiometry_df[["intensity", "albedo", "radiance", "predicted", "residual_frac"]])
print(f"7.4.4 Radiometric Response Calibration: response {RENDERER_RADIANCE_RESPONSE:.6g} radiance per unit intensity-times-albedo over pi, R2 {radiometry_r2:.6f} with a worst residual of {radiometry_max_residual * 100:.2f}% across {len(radiometry_df)} measurements in {radiometric_calibration['wall_s']:.0f}s")
print(f"derived physical intensities: sun {SUN_INTENSITY_PHYSICAL:.1f} (replacing the hand-raised literals {RENDER_SUN:.0f} and {CAPTURE_SUN_INTENSITY:.0f}), earthshine {EARTHSHINE_INTENSITY_PHYSICAL:.4g}, dome texture multiplier {DOME_INTENSITY_PHYSICAL:.4g}")
'''

RADIOMETRY_FIG_CODE = '''\
# The response fit and its residuals: the evidence that a physical light scale can be carried by this renderer.
fig, axes = plt.subplots(1, 2, figsize=(FIG_W_MED, FIG_H_STD))
_drv = radiometry_df["drive"].to_numpy()
_rad = (radiometry_df["radiance"] - float(_radio_raw["dark_radiance"])).to_numpy()
_alb = radiometry_df["albedo"].to_numpy()
for _a in sorted(set(_alb.tolist())):
    _m = _alb == _a
    axes[0].scatter(_drv[_m], _rad[_m], s=26, label=f"albedo {_a:g}")
_line = np.linspace(0, _drv.max() * 1.05, 32)
axes[0].plot(_line, _line * RENDERER_RADIANCE_RESPONSE, color="#333333", linewidth=1.0, linestyle="--",
             label=f"fit, response {RENDERER_RADIANCE_RESPONSE:.4g}, $R^2$ {radiometry_r2:.5f}")
axes[0].set_xlabel(r"drive: intensity $\\times$ albedo / $\\pi$")
axes[0].set_ylabel("measured scene-linear radiance")
axes[0].set_title("Renderer radiance response\\nLambertian reference plate, head-on distant light")
axes[0].legend(fontsize=7)

_res_pct = radiometry_df["residual_frac"].to_numpy() * 100.0
axes[1].axhline(0.0, color="#333333", linewidth=0.8)
for _a in sorted(set(_alb.tolist())):
    _m = _alb == _a
    axes[1].scatter(radiometry_df["intensity"].to_numpy()[_m], _res_pct[_m], s=26, label=f"albedo {_a:g}")
axes[1].set_xlabel("UsdLux DistantLight intensity")
axes[1].set_ylabel("residual from the linear fit (%)")
axes[1].set_title(f"Response linearity\\nworst residual {radiometry_max_residual * 100:.2f}%, floor $R^2$ {RADIOMETRY_LINEARITY_R2_MIN}")
axes[1].legend(fontsize=7)
fig.tight_layout()
save_fig(fig, "radiometric_response.png", data=radiometric_calibration)
plt.show()
display(Markdown(f"**Observation.** Across {len(radiometry_df)} renders spanning a factor of {max(RADIOMETRY_INTENSITIES) / min(RADIOMETRY_INTENSITIES):.0f} in light intensity and {max(RADIOMETRY_ALBEDOS) / min(RADIOMETRY_ALBEDOS):.1f} in surface albedo, the RTX path tracer's scene-linear output follows a single line through the origin to $R^2$ {radiometry_r2:.6f}, worst residual {radiometry_max_residual * 100:.2f}%. The renderer is radiometrically linear at this build, so section 7.4.3's irradiance budget can be authored directly as UsdLux intensities: sun {SUN_INTENSITY_PHYSICAL:.1f}, earthshine {EARTHSHINE_INTENSITY_PHYSICAL:.3g}, dome multiplier {DOME_INTENSITY_PHYSICAL:.3g}. Every illumination literal in the run is now a measured quantity divided by a measured response."))
'''


# ---------------------------------------------------------------------------- E. in-container helpers
# Shared verbatim by the latency probe and the capture suite so the two instruments cannot drift apart on the
# thing they are both measuring. Kept as plain text because each script is written to disk independently.
ENV_HELPERS = '''
def aim_light(light_prim, travel_dir):
    """Orient a distant light so it travels along the given direction."""
    rot = Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*travel_dir))
    xf = UsdGeom.Xformable(light_prim)
    ops = xf.GetOrderedXformOps()
    op = ops[0] if ops else xf.AddTransformOp()
    op.Set(Gf.Matrix4d().SetRotate(rot))

def author_environment(stage, root, cfg):
    """Author the derived illumination: the epoch sun, the star-map dome, and the earthshine term, in every
    render mode. The dome used to be authored for real time only, which is why path-traced frames of the same
    scene arrived near black while their real-time counterparts looked lit; the sky is physically eight decades
    below the sun and contributes almost nothing, but a renderer with no environment at all also has no
    reflection to put in a mirror, and this asset is mostly mirror. Every intensity here is a measured
    irradiance divided by the measured renderer response; the script computes none of them."""
    authored = {}
    sun = UsdLux.DistantLight.Define(stage, root + "/Sun")
    sun.CreateIntensityAttr(float(cfg["sun_intensity"]))
    sun.CreateAngleAttr(float(cfg["sun_angle_deg"]))
    sun_dir = [float(v) for v in cfg["sun_dir"]]
    aim_light(sun.GetPrim(), [-sun_dir[0], -sun_dir[1], -sun_dir[2]])
    authored["sun"] = {"prim": root + "/Sun", "intensity": float(cfg["sun_intensity"]),
                       "angular_diameter_deg": float(cfg["sun_angle_deg"]), "direction_to_source": sun_dir,
                       "irradiance_w_m2": float(cfg["sun_irradiance_w_m2"])}
    if float(cfg["dome_intensity"]) > 0 and cfg["dome_texture"] and os.path.exists(cfg["dome_texture"]):
        dome = UsdLux.DomeLight.Define(stage, root + "/Dome")
        dome.CreateIntensityAttr(float(cfg["dome_intensity"]))
        dome.CreateTextureFileAttr(cfg["dome_texture"])
        dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)
        authored["dome"] = {"prim": root + "/Dome", "intensity": float(cfg["dome_intensity"]),
                            "texture": os.path.basename(cfg["dome_texture"]),
                            "irradiance_w_m2": float(cfg["sky_irradiance_w_m2"])}
    if float(cfg["earthshine_intensity"]) > 0:
        earth = UsdLux.DistantLight.Define(stage, root + "/Earthshine")
        earth.CreateIntensityAttr(float(cfg["earthshine_intensity"]))
        earth.CreateAngleAttr(float(cfg["earthshine_angle_deg"]))
        earth_dir = [float(v) for v in cfg["earth_dir"]]
        aim_light(earth.GetPrim(), [-earth_dir[0], -earth_dir[1], -earth_dir[2]])
        authored["earthshine"] = {"prim": root + "/Earthshine", "intensity": float(cfg["earthshine_intensity"]),
                                  "angular_diameter_deg": float(cfg["earthshine_angle_deg"]),
                                  "direction_to_source": earth_dir, "irradiance_w_m2": float(cfg["earthshine_irradiance_w_m2"])}
    return authored

def encode_display(linear, cfg):
    """Encode a scene-linear buffer to 8-bit display through the run's one solved exposure: scale so a fully lit
    mid-grey reference lands at its target level, roll highlights off against the stated white point, then apply
    the transfer function. Nothing here adapts to the image, so two frames of different scenes stay comparable
    and the measured pixel statistics mean the same thing in every frame the run produces."""
    x = np.clip(np.asarray(linear, dtype=np.float32)[..., :3], 0.0, None) * float(cfg["exposure_scale"])
    w = float(cfg["tonemap_white_scale"])
    y = x * (1.0 + x / (w * w)) / (1.0 + x)
    if cfg["display_transfer"] == "srgb":
        y = np.where(y <= 0.0031308, y * 12.92, 1.055 * np.power(np.clip(y, 0.0031308, None), 1.0 / 2.4) - 0.055)
    return (np.clip(y, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

def sun_relative_offset(az_deg, phase_deg, sun_dir):
    """Unit direction from the framing centre to the camera at a fixed Sun-target-camera phase angle, with the
    azimuth spinning the camera around the sun axis. A body in sunlight against a sky eight decades darker is
    half unlit by construction, so an orbit parameterised in stage azimuth walks into a hemisphere that is
    genuinely black and then reports it as a render defect; an orbit parameterised in phase angle holds the
    illumination geometry fixed and varies only what a validation view is supposed to vary, the aspect."""
    s = Gf.Vec3d(*sun_dir).GetNormalized()
    ref = Gf.Vec3d(0, 0, 1) if abs(s[2]) < 0.9 else Gf.Vec3d(1, 0, 0)
    u = Gf.Cross(s, ref).GetNormalized()
    v = Gf.Cross(s, u).GetNormalized()
    p, a = math.radians(phase_deg), math.radians(az_deg)
    return (s * math.cos(p) + (u * math.cos(a) + v * math.sin(a)) * math.sin(p)).GetNormalized()

def measure_hdr(linear, sun_dir, cfg):
    """Summarise one scene-linear frame in physical units: what fraction of it carries direct sunlight, and how
    the radiance is distributed. The lit fraction is the number that says whether a dark frame is a lighting
    failure or a correct picture of a body whose far side is in shadow."""
    lum = np.asarray(linear, dtype=np.float32)[..., :3].mean(axis=2)
    lit_floor = float(cfg["lit_radiance_floor"])
    finite = lum[np.isfinite(lum)]
    if finite.size == 0:
        return {"lit_fraction": 0.0, "linear_mean": 0.0, "linear_p50": 0.0, "linear_p99": 0.0, "linear_max": 0.0}
    return {"lit_fraction": round(float((finite > lit_floor).mean()), 6),
            "lit_radiance_floor_w_m2_sr": lit_floor,
            "linear_mean": round(float(finite.mean()), 6), "linear_p50": round(float(np.percentile(finite, 50)), 6),
            "linear_p99": round(float(np.percentile(finite, 99)), 4), "linear_max": round(float(finite.max()), 4)}
'''


def _pipeline_steps(nbk):
    nbk.sub('    "nk_audit", "solar_starmap_audit", "governance", "convert_script", "lit_preview",',
            '    "nk_audit", "solar_starmap_audit", "lighting_model", "radiometric_calibration", "governance", "convert_script", "lit_preview",')
    # The checkpoint contract: exactly the names this step binds that a later cell reads, so a resume restores the
    # calibration instead of failing on the first physical intensity. Derived by assets/rework/ckpt_provides.py.
    nbk.sub('''    "physics_authoring": [''',
            '''    "radiometric_calibration": [
        "SUN_INTENSITY_PHYSICAL",
        "DOME_INTENSITY_PHYSICAL",
        "EARTHSHINE_INTENSITY_PHYSICAL",
        "RENDERER_RADIANCE_RESPONSE",
        "radiometric_calibration",
        "radiometry_df",
        "radiometry_r2",
        "radiometry_max_residual"
    ],
    "physics_authoring": [''')


def apply(nbk):
    _pipeline_steps(nbk)
    # ---------------------------------------------------------------- knobs
    nbk.insert_after('print("4.6 Capture Suite & Benchmark Knobs: "',
                     [("markdown", '<a id="sec4-6-1"></a>\n### 4.6.1 Physical Lighting & Radiometry Knobs'),
                      ("code", KNOB_CELL)])

    # ---------------------------------------------------------------- table of contents
    nbk.sub("  - [4.7 Quality Gates, Evidence & Release Gate Knobs](#sec4-7)",
            "    - [4.6.1 Physical Lighting & Radiometry Knobs](#sec4-6-1)\n"
            "  - [4.7 Quality Gates, Evidence & Release Gate Knobs](#sec4-7)")
    nbk.sub("  - [7.5 Arthur: Governance Setup](#sec7-5)",
            "    - [7.4.3 Physical Lighting Model](#sec7-4-3)\n"
            "    - [7.4.4 Radiometric Response Calibration](#sec7-4-4)\n"
            "  - [7.5 Arthur: Governance Setup](#sec7-5)")

    # ---------------------------------------------------------------- new sections
    nbk.insert_after('step_done("solar_starmap_audit"',
                     [("markdown", LIGHTING_MD), ("code", LIGHTING_CODE), ("code", LIGHTING_FIG_CODE),
                      ("markdown", RADIOMETRY_MD), ("code", RADIOMETRY_SCRIPT_CODE),
                      ("code", RADIOMETRY_RUN_CODE), ("code", RADIOMETRY_FIG_CODE)])

    _latency_probe(nbk)
    _capture_script(nbk)
    _sweep_script(nbk)
    _job_specs(nbk)
    _exposure_evidence(nbk)


# ---------------------------------------------------------------------------- samples-per-pixel sweep
def _sweep_script(nbk):
    """The quality study measures the images the sweep renders, so it lights them the same way as everything else."""
    nbk.edit("SWEEP_SCRIPT = \'\'\'", '                 "sun_intensity", "sun_angle_deg", "sun_dir", "fill_intensity", "fill_angle_deg", "focal_mm", "h_aperture_mm",',
            '                 "sun_intensity", "sun_angle_deg", "sun_dir", "dome_texture", "dome_intensity", "earthshine_intensity",\n'
            '                 "earthshine_angle_deg", "earth_dir", "phase_angle_deg", "exposure_scale", "tonemap_white_scale",\n'
            '                 "display_transfer", "lit_radiance_floor", "sun_irradiance_w_m2", "sky_irradiance_w_m2", "earthshine_irradiance_w_m2",\n'
            '                 "fill_intensity", "fill_angle_deg", "focal_mm", "h_aperture_mm",')

    nbk.edit("SWEEP_SCRIPT = \'\'\'", 'def aim_light(prim, travel_dir):\n'
            '    """Orient a distant light so it travels along the given direction."""\n'
            '    rot = Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*travel_dir))\n'
            '    xf = UsdGeom.Xformable(prim)\n'
            '    ops = xf.GetOrderedXformOps()\n'
            '    (ops[0] if ops else xf.AddTransformOp()).Set(Gf.Matrix4d().SetRotate(rot))\n'
            '\n'
            'sun = UsdLux.DistantLight.Define(stage, "/World/_SweepSun")\n'
            'sun.CreateIntensityAttr(float(spec["sun_intensity"]))\n'
            'sun.CreateAngleAttr(float(spec["sun_angle_deg"]))\n'
            'aim_light(sun.GetPrim(), [-spec["sun_dir"][0], -spec["sun_dir"][1], -spec["sun_dir"][2]])\n'
            'up = UsdGeom.GetStageUpAxis(stage)',
            ENV_HELPERS +
            '\nenvironment = author_environment(stage, "/World/_Sweep", spec)\n'
            'print(f"sweep environment authored: {sorted(environment)}", flush=True)\n'
            'up = UsdGeom.GetStageUpAxis(stage)')

    nbk.edit("SWEEP_SCRIPT = \'\'\'", 'def view_offset(az_deg):\n'
            '    """Unit direction from the framing centre to the camera at this azimuth."""\n'
            '    az = math.radians(az_deg)\n'
            '    return Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)) if up == UsdGeom.Tokens.z else Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el))\n'
            '\n'
            'def place_camera(az_deg):\n'
            '    """Point the camera at the framing centre from this azimuth, holding elevation, distance, and every optical parameter fixed."""',
            'def view_offset(az_deg):\n'
            '    """Unit direction from the framing centre to the camera at this azimuth, on the constant-phase-angle cone\n'
            '    around the sun when the spec asks for one, so every sample count is compared on an identically lit view."""\n'
            '    if float(spec["phase_angle_deg"]) > 0:\n'
            '        return sun_relative_offset(az_deg, float(spec["phase_angle_deg"]), spec["sun_dir"])\n'
            '    az = math.radians(az_deg)\n'
            '    return Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)) if up == UsdGeom.Tokens.z else Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el))\n'
            '\n'
            'def place_camera(az_deg):\n'
            '    """Point the camera at the framing centre from this azimuth, holding elevation, distance, and every optical parameter fixed."""')


# ---------------------------------------------------------------------------- latency probe
def _latency_probe(nbk):
    nbk.edit("LATENCY_PROBE = \'\'\'", 'for required in ("stage", "kind", "stage_path", "width", "height", "spp", "rt_subframes", "render_mode", "sun_intensity", "sun_angle_deg", "sun_rotate_xyz_deg",\n'
            '                 "focal_mm", "h_aperture_mm", "frame_margin", "warmup_updates", "max_asset_load_s", "warmup_frames", "timed_frames", "seed",\n'
            '                 "out_png", "repeat_png", "record_path", "ready_max_steps", "view_step_deg", "require_distinct_frames", "elev_deg", "milestones"):',
            'for required in ("stage", "kind", "stage_path", "width", "height", "spp", "rt_subframes", "render_mode", "sun_intensity", "sun_angle_deg", "sun_dir",\n'
            '                 "dome_texture", "dome_intensity", "earthshine_intensity", "earthshine_angle_deg", "earth_dir", "phase_angle_deg",\n'
            '                 "exposure_scale", "tonemap_white_scale", "display_transfer", "lit_radiance_floor",\n'
            '                 "sun_irradiance_w_m2", "sky_irradiance_w_m2", "earthshine_irradiance_w_m2",\n'
            '                 "focal_mm", "h_aperture_mm", "frame_margin", "warmup_updates", "max_asset_load_s", "warmup_frames", "timed_frames", "seed",\n'
            '                 "out_png", "repeat_png", "record_path", "ready_max_steps", "view_step_deg", "require_distinct_frames", "elev_deg", "milestones"):')

    nbk.edit("LATENCY_PROBE = \'\'\'", "from pxr import Gf, Usd, UsdGeom, UsdLux\n"
            "\n"
            "settings = carb.settings.get_settings()",
            "from pxr import Gf, Usd, UsdGeom, UsdLux\n"
            + ENV_HELPERS +
            "\nsettings = carb.settings.get_settings()")

    nbk.edit("LATENCY_PROBE = \'\'\'", 'sun = UsdLux.DistantLight.Define(stage, "/World/_ProbeSun")\n'
            'sun.CreateIntensityAttr(float(spec["sun_intensity"]))\n'
            'sun.CreateAngleAttr(float(spec["sun_angle_deg"]))\n'
            'UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(*spec["sun_rotate_xyz_deg"]))\n'
            'mark("lights_ready")',
            'environment = author_environment(stage, "/World/_Probe", spec)\n'
            'print(f"probe environment authored: {sorted(environment)}", flush=True)\n'
            'mark("lights_ready")')

    # The probe's camera moves on the sun-relative cone, so every timed frame is a fresh accumulation of an
    # equally lit view and the renderer is timed on comparable work instead of on progressively darker frames.
    nbk.edit("LATENCY_PROBE = \'\'\'", 'def view_offset(az_deg):\n'
            '    """Unit direction from the framing centre to the camera at this azimuth."""\n'
            '    az = math.radians(az_deg)\n'
            '    return Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)) if up == UsdGeom.Tokens.z else Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el))',
            'def view_offset(az_deg):\n'
            '    """Unit direction from the framing centre to the camera at this azimuth, on the constant-phase-angle\n'
            '    cone around the sun when the spec asks for one so every timed frame is lit identically."""\n'
            '    if float(spec["phase_angle_deg"]) > 0:\n'
            '        return sun_relative_offset(az_deg, float(spec["phase_angle_deg"]), spec["sun_dir"])\n'
            '    az = math.radians(az_deg)\n'
            '    return Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el)) if up == UsdGeom.Tokens.z else Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el))')

    # Readiness on stable content rather than on the first non-black pixel, and the written frame is the
    # exposure-encoded scene-linear buffer rather than whatever the renderer's own display path produced.
    nbk.edit("LATENCY_PROBE = \'\'\'", 'Image.fromarray(first_frame[..., :3]).save(spec["out_png"])\n'
            'np.save(spec["out_png"] + ".linear.npy", np.asarray(hdr_annot.get_data()))\n'
            'mark("file_write_completes")',
            'first_linear = np.asarray(hdr_annot.get_data())\n'
            'Image.fromarray(encode_display(first_linear, spec)).save(spec["out_png"])\n'
            'np.save(spec["out_png"] + ".linear.npy", first_linear)\n'
            'first_hdr_stats = measure_hdr(first_linear, spec["sun_dir"], spec)\n'
            'print(f"probe frame radiometry {first_hdr_stats}", flush=True)\n'
            'mark("file_write_completes")')

    nbk.edit("LATENCY_PROBE = \'\'\'", 'repeat_rms = float(np.sqrt(((repeat_frame[..., :3].astype(np.float32) - first_frame[..., :3].astype(np.float32)) ** 2).mean()))\n'
            'Image.fromarray(repeat_frame[..., :3]).save(spec["repeat_png"])',
            'repeat_rms = float(np.sqrt(((repeat_frame[..., :3].astype(np.float32) - first_frame[..., :3].astype(np.float32)) ** 2).mean()))\n'
            'Image.fromarray(encode_display(np.asarray(hdr_annot.get_data()), spec)).save(spec["repeat_png"])')

    nbk.edit("LATENCY_PROBE = \'\'\'", '    "max_asset_load_s": float(spec["max_asset_load_s"]),',
            '    "environment": environment,\n'
            '    "display": {"exposure_scale": float(spec["exposure_scale"]), "tonemap_white_scale": float(spec["tonemap_white_scale"]),\n'
            '                "transfer": spec["display_transfer"], "source_buffer": "HdrColor scene-linear, encoded in this script",\n'
            '                "auto_exposure": False},\n'
            '    "radiometry": first_hdr_stats,\n'
            '    "phase_angle_deg": float(spec["phase_angle_deg"]),\n'
            '    "max_asset_load_s": float(spec["max_asset_load_s"]),')

    # Probe launcher: hand the derived environment and exposure to the probe instead of the old literals.
    nbk.sub('        "sun_intensity": RENDER_SUN, "sun_angle_deg": CAPTURE_SUN_ANGLE_DEG, "sun_rotate_xyz_deg": CAPTURE_SUN_ROTATE_XYZ_DEG,',
            '        **LIGHTING_SPEC,')


# ---------------------------------------------------------------------------- capture suite
def _capture_script(nbk):
    nbk.edit("CAPTURE_SCRIPT = \'\'\'", '# Runs inside the Isaac Sim container; follows the platform render helper patterns validated on this box (explicit app dims, path-tracing warm step plus scene dirty, sun-only lighting for path tracing, dome only for realtime). All parameters come from the jobs JSON; this script defines no numeric defaults.',
            '# Runs inside the Isaac Sim container; follows the platform render helper patterns validated on this box (explicit app dims, path-tracing warm step plus scene dirty). The platform pattern of lighting path tracing from the sun alone and giving the dome to real time only is deliberately not followed: it left a mirror-dominated asset with no environment to reflect, and it is the direct cause of the near-black path-traced frames two reviews raised. All parameters come from the jobs JSON; this script defines no numeric defaults.')

    nbk.edit("CAPTURE_SCRIPT = \'\'\'", 'for required in ("min_mean", "updates_between", "warmup_updates", "focal_mm", "h_aperture_mm", "timings_name", "warm_subframes",\n'
            '                 "sun_intensity", "sun_angle_deg", "sun_rotate_xyz_deg", "fill_angle_deg", "default_elev_deg", "default_az_deg", "frame_margin",',
            'for required in ("min_mean", "updates_between", "warmup_updates", "focal_mm", "h_aperture_mm", "timings_name", "warm_subframes",\n'
            '                 "sun_intensity", "sun_angle_deg", "sun_dir", "dome_texture", "dome_intensity", "earthshine_intensity",\n'
            '                 "earthshine_angle_deg", "earth_dir", "phase_angle_deg", "exposure_scale", "tonemap_white_scale",\n'
            '                 "display_transfer", "lit_radiance_floor", "sun_irradiance_w_m2", "sky_irradiance_w_m2", "earthshine_irradiance_w_m2",\n'
            '                 "fill_angle_deg", "default_elev_deg", "default_az_deg", "frame_margin",')

    # Replace the capture suite's own light authoring with the shared, physically derived environment.
    nbk.edit("CAPTURE_SCRIPT = \'\'\'", 'def aim_light(light_prim, travel_dir):\n'
            '    """Orient a distant light so it travels along the given direction."""\n'
            '    rot = Gf.Rotation(Gf.Vec3d(0, 0, -1), Gf.Vec3d(*travel_dir))\n'
            '    xf = UsdGeom.Xformable(light_prim)\n'
            '    ops = xf.GetOrderedXformOps()\n'
            '    op = ops[0] if ops else xf.AddTransformOp()\n'
            '    op.Set(Gf.Matrix4d().SetRotate(rot))\n',
            ENV_HELPERS)

    nbk.edit("CAPTURE_SCRIPT = \'\'\'", '    sun = UsdLux.DistantLight.Define(stage, "/World/_CaptureSun")\n'
            '    sun.CreateIntensityAttr(float(job.get("sun_intensity", CFG["sun_intensity"])))\n'
            '    sun.CreateAngleAttr(float(CFG["sun_angle_deg"]))\n'
            '    if job.get("sun_dir"):\n'
            '        aim_light(sun.GetPrim(), [-job["sun_dir"][0], -job["sun_dir"][1], -job["sun_dir"][2]])\n'
            '    else:\n'
            '        UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(*job.get("sun_rotate_xyz_deg", CFG["sun_rotate_xyz_deg"])))\n'
            '    fill = None',
            '    env_cfg = dict(CFG)\n'
            '    env_cfg.update({k: v for k, v in job.items() if k in env_cfg})\n'
            '    environment = author_environment(stage, "/World/_Capture", env_cfg)\n'
            '    fill = None')

    nbk.edit("CAPTURE_SCRIPT = \'\'\'", '    if job["mode"] == "rt" and job.get("dome_texture") and os.path.exists(job["dome_texture"]):\n'
            '        dome = UsdLux.DomeLight.Define(stage, "/World/_CaptureDome")\n'
            '        dome.CreateIntensityAttr(float(job.get("dome_intensity", 1000)))\n'
            '        dome.CreateTextureFileAttr(job["dome_texture"])\n'
            '        dome.CreateTextureFormatAttr(UsdLux.Tokens.latlong)\n'
            '    up = UsdGeom.GetStageUpAxis(stage)',
            '    up = UsdGeom.GetStageUpAxis(stage)')

    # Camera on the constant-phase cone for any job that asks for one.
    nbk.edit("CAPTURE_SCRIPT = \'\'\'", '    def place_camera(az_deg):\n'
            '        """Aim the solved camera (and any camera-following presentation lights) at the target from one azimuth."""\n'
            '        az = math.radians(az_deg)\n'
            '        el = math.radians(elev)\n'
            '        if up == UsdGeom.Tokens.z:\n'
            '            offset = Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))\n'
            '        else:\n'
            '            offset = Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el))',
            '    job_phase_deg = float(job.get("phase_angle_deg", CFG["phase_angle_deg"]))\n'
            '\n'
            '    def place_camera(az_deg):\n'
            '        """Aim the solved camera (and any camera-following presentation lights) at the target from one azimuth,\n'
            '        on the constant-phase-angle cone around the sun when this job asks for one."""\n'
            '        az = math.radians(az_deg)\n'
            '        el = math.radians(elev)\n'
            '        if job_phase_deg > 0:\n'
            '            offset = sun_relative_offset(az_deg, job_phase_deg, env_cfg["sun_dir"])\n'
            '        elif up == UsdGeom.Tokens.z:\n'
            '            offset = Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))\n'
            '        else:\n'
            '            offset = Gf.Vec3d(math.cos(az) * math.cos(el), math.sin(el), math.sin(az) * math.cos(el))')

    # Every job carries the scene-linear buffer, whether or not it wants the array on disk, because the frame
    # that ships is encoded from it.
    nbk.edit("CAPTURE_SCRIPT = \'\'\'", '    annots = {}\n'
            '    for annot_name in job["annotators"]:\n'
            '        annots[annot_name] = rep.AnnotatorRegistry.get_annotator(annot_name)\n'
            '        annots[annot_name].attach([rp])',
            '    annots = {}\n'
            '    for annot_name in job["annotators"]:\n'
            '        annots[annot_name] = rep.AnnotatorRegistry.get_annotator(annot_name)\n'
            '        annots[annot_name].attach([rp])\n'
            '    # The display frame is encoded from scene-linear radiance through the run\'s solved exposure, so the\n'
            '    # buffer is attached for every job; it is only written to disk for the jobs that asked for the array.\n'
            '    saved_annotators = set(job["annotators"])\n'
            '    if "HdrColor" not in annots:\n'
            '        annots["HdrColor"] = rep.AnnotatorRegistry.get_annotator("HdrColor")\n'
            '        annots["HdrColor"].attach([rp])')

    nbk.edit("CAPTURE_SCRIPT = \'\'\'", '            outputs = {}\n'
            '            frame_ok = True\n'
            '            frame_digest = "no_colour_annotator"\n'
            '            for annot_name, annot in annots.items():\n'
            '                data = annot.get_data()',
            '            outputs = {}\n'
            '            frame_ok = True\n'
            '            frame_digest = "no_colour_annotator"\n'
            '            frame_radiometry = {}\n'
            '            for annot_name, annot in annots.items():\n'
            '                if annot_name not in saved_annotators and annot_name != "HdrColor":\n'
            '                    continue\n'
            '                data = annot.get_data()')

    nbk.edit("CAPTURE_SCRIPT = \'\'\'", '                else:\n'
            '                    arr = np.asarray(data)\n'
            '                    npy_rel = f"{annot_name}_f{i:03d}.npy"\n'
            '                    np.save(os.path.join(job_dir, npy_rel + ".tmp.npy"), arr)\n'
            '                    os.replace(os.path.join(job_dir, npy_rel + ".tmp.npy"), os.path.join(job_dir, npy_rel))\n'
            '                    outputs[npy_rel] = sha256_file(os.path.join(job_dir, npy_rel))\n'
            '                    if annot_name == "rgb":\n'
            '                        frame_digest = hashlib.sha256(arr.tobytes()).hexdigest()[:16]\n'
            '                        if arr.shape[-1] == 4:\n'
            '                            alpha = arr[..., 3:4].astype(np.float32) / 255.0\n'
            '                            rgb = (arr[..., :3].astype(np.float32) * alpha).astype(np.uint8)\n'
            '                        else:\n'
            '                            rgb = arr[..., :3]\n'
            '                        mean = float(rgb.mean())\n'
            '                        job_min_mean = float(job.get("min_mean", min_mean))\n'
            '                        if job["mode"] == "pt" and mean < job_min_mean:\n'
            '                            frame_ok = False\n'
            '                            print(f"WARN: capture {name} frame {i} attempt {attempts} came out empty (mean {mean:.2f})", flush=True)\n'
            '                            break\n'
            '                        png_rel = f"rgb_f{i:03d}.png"\n'
            '                        Image.fromarray(rgb).save(os.path.join(job_dir, png_rel + ".tmp.png"))\n'
            '                        os.replace(os.path.join(job_dir, png_rel + ".tmp.png"), os.path.join(job_dir, png_rel))\n'
            '                        outputs[png_rel] = sha256_file(os.path.join(job_dir, png_rel))',
            '                else:\n'
            '                    arr = np.asarray(data)\n'
            '                    if annot_name in saved_annotators:\n'
            '                        npy_rel = f"{annot_name}_f{i:03d}.npy"\n'
            '                        np.save(os.path.join(job_dir, npy_rel + ".tmp.npy"), arr)\n'
            '                        os.replace(os.path.join(job_dir, npy_rel + ".tmp.npy"), os.path.join(job_dir, npy_rel))\n'
            '                        outputs[npy_rel] = sha256_file(os.path.join(job_dir, npy_rel))\n'
            '                    if annot_name == "HdrColor":\n'
            '                        frame_radiometry = measure_hdr(arr, env_cfg["sun_dir"], env_cfg)\n'
            '                        # The frame that ships is this buffer under the run\'s solved exposure. The renderer\'s own\n'
            '                        # display output is kept beside it as the rgb array, but it is not what the gates measure:\n'
            '                        # it carries whatever adaptation the renderer chose, which is not comparable frame to frame.\n'
            '                        display_rgb = encode_display(arr, env_cfg)\n'
            '                        frame_digest = hashlib.sha256(display_rgb.tobytes()).hexdigest()[:16]\n'
            '                        mean = float(display_rgb.mean())\n'
            '                        job_min_mean = float(job.get("min_mean", min_mean))\n'
            '                        if job["mode"] == "pt" and mean < job_min_mean:\n'
            '                            frame_ok = False\n'
            '                            print(f"WARN: capture {name} frame {i} attempt {attempts} came out empty (display mean {mean:.2f}, lit fraction {frame_radiometry.get(chr(108) + chr(105) + chr(116) + chr(95) + chr(102) + chr(114) + chr(97) + chr(99) + chr(116) + chr(105) + chr(111) + chr(110), 0):.4f})", flush=True)\n'
            '                            break\n'
            '                        png_rel = f"rgb_f{i:03d}.png"\n'
            '                        Image.fromarray(display_rgb).save(os.path.join(job_dir, png_rel + ".tmp.png"))\n'
            '                        os.replace(os.path.join(job_dir, png_rel + ".tmp.png"), os.path.join(job_dir, png_rel))\n'
            '                        outputs[png_rel] = sha256_file(os.path.join(job_dir, png_rel))')

    nbk.edit("CAPTURE_SCRIPT = \'\'\'", '        record = {"frame": i, "az_deg": round(az_deg, 2), "elev_deg": elev, "distance_units": round(distance, 3), "spp": job["spp"], "attempts": attempts,\n'
            '                  "rt_subframes": int(CFG["rt_subframes"]), "frame_digest": frame_digest, "frame_s": round(time.time() - t_frame, 2)}',
            '        record = {"frame": i, "az_deg": round(az_deg, 2), "elev_deg": elev, "distance_units": round(distance, 3), "spp": job["spp"], "attempts": attempts,\n'
            '                  "rt_subframes": int(CFG["rt_subframes"]), "frame_digest": frame_digest, "frame_s": round(time.time() - t_frame, 2),\n'
            '                  "phase_angle_deg": round(job_phase_deg, 3), "radiometry": frame_radiometry}')

    nbk.edit("CAPTURE_SCRIPT = \'\'\'", '    with open(os.path.join(job_dir, "frames_sidecar.json"), "w") as f:\n'
            '        json.dump({"job": name, "view": job.get("view", "unspecified"), "param_hash": param_hash, "resumed_frames": resumed_frames,',
            '    with open(os.path.join(job_dir, "frames_sidecar.json"), "w") as f:\n'
            '        json.dump({"job": name, "view": job.get("view", "unspecified"), "param_hash": param_hash, "resumed_frames": resumed_frames,\n'
            '                   "environment": environment,\n'
            '                   "display": {"exposure_scale": float(env_cfg["exposure_scale"]), "tonemap_white_scale": float(env_cfg["tonemap_white_scale"]),\n'
            '                               "transfer": env_cfg["display_transfer"], "source_buffer": "HdrColor scene-linear, encoded in this script",\n'
            '                               "auto_exposure": False},\n'
            '                   "phase_angle_deg": round(job_phase_deg, 3),\n'
            '                   "presentation_lights": {"fill_intensity": float(job.get("fill_intensity", 0)), "rim_intensity": float(job.get("rim_intensity", 0))},')


# ---------------------------------------------------------------------------- job specs
def _job_specs(nbk):
    # One derived lighting spec, built once from the measured model and handed to every instrument.
    nbk.sub('def run_probe(stage_name, kind, device_index, cache_dir):',
            'LIGHTING_SPEC = {\n'
            '    "sun_intensity": SUN_INTENSITY_PHYSICAL, "sun_angle_deg": sun_angular_diameter_deg, "sun_dir": hero_sun_dir,\n'
            '    "dome_texture": str(DOME_TEXTURE), "dome_intensity": DOME_INTENSITY_PHYSICAL,\n'
            '    "earthshine_intensity": EARTHSHINE_INTENSITY_PHYSICAL, "earthshine_angle_deg": earth_angular_diameter_deg,\n'
            '    "earth_dir": hero_earth_dir, "phase_angle_deg": VIEW_PHASE_ANGLE_DEG,\n'
            '    "exposure_scale": EXPOSURE_SCALE, "tonemap_white_scale": TONEMAP_WHITE_SCALE, "display_transfer": DISPLAY_TRANSFER,\n'
            '    "lit_radiance_floor": LIT_RADIANCE_FLOOR,\n'
            '    "sun_irradiance_w_m2": solar_visible_w_m2, "sky_irradiance_w_m2": sky_w_m2, "earthshine_irradiance_w_m2": earthshine_w_m2,\n'
            '}\n'
            'print("render environment handed to every instrument: " + ", ".join(f"{_k}={_v}" for _k, _v in LIGHTING_SPEC.items() if _k.endswith("intensity") or _k.endswith("w_m2") or _k == "exposure_scale"))\n'
            '\n'
            'def run_probe(stage_name, kind, device_index, cache_dir):')

    # Capture defaults and the samples-per-pixel sweep spec: the derived environment replaces the literals.
    nbk.sub('    "sun_intensity": CAPTURE_SUN_INTENSITY, "sun_angle_deg": CAPTURE_SUN_ANGLE_DEG, "sun_rotate_xyz_deg": CAPTURE_SUN_ROTATE_XYZ_DEG, "fill_angle_deg": CAPTURE_FILL_ANGLE_DEG,',
            '    **LIGHTING_SPEC, "fill_angle_deg": CAPTURE_FILL_ANGLE_DEG,')
    nbk.sub('    "sun_intensity": CAPTURE_SUN_INTENSITY, "sun_angle_deg": CAPTURE_SUN_ANGLE_DEG, "sun_dir": hero_sun_dir,\n'
            '    "fill_intensity": HERO_FILL_INTENSITY, "fill_angle_deg": CAPTURE_FILL_ANGLE_DEG,',
            '    **LIGHTING_SPEC,\n'
            '    "fill_intensity": 0.0, "fill_angle_deg": CAPTURE_FILL_ANGLE_DEG,')

    # Remaining consumers of the hand-raised intensity: the deployment-path check that launches the member
    # facing command, the baseline sidecar, and the resume drill. All three take the derived value.
    nbk.sub('"RENDER_SPP": str(RENDER_SPP), "RENDER_STEPS": str(RENDER_STEPS), "RENDER_ZOOM": str(RENDER_ZOOM), "RENDER_SUN": str(RENDER_SUN)',
            '"RENDER_SPP": str(RENDER_SPP), "RENDER_STEPS": str(RENDER_STEPS), "RENDER_ZOOM": str(RENDER_ZOOM), "RENDER_SUN": str(SUN_INTENSITY_PHYSICAL)')
    nbk.sub('"sun_intensity": RENDER_SUN, "stages": stage_list, "gpu_lanes": GPU_LANES},',
            '"sun_intensity": SUN_INTENSITY_PHYSICAL, "lighting": {k: v for k, v in LIGHTING_SPEC.items() if k != "sun_dir" and k != "earth_dir"},\n'
            '        "stages": stage_list, "gpu_lanes": GPU_LANES},')
    nbk.sub('             "frame_margin": FRAME_MARGIN, "annotators": ["rgb"], "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY}',
            '             "frame_margin": FRAME_MARGIN, "annotators": ["rgb"], "apply_semantics": False}')
    nbk.sub('RENDER_SUN = knob("RENDER_SUN", 3000.0, float, units="light intensity", source_note="validation render sun; raised from the tool default because the review found the baseline frames too dark to serve as visual evidence, gated by GATE_LUM_P50_MIN")',
            'RENDER_SUN = knob("RENDER_SUN", 3000.0, float, units="light intensity", source_note="retired as a light source and superseded by the intensity section 7.4.4 derives from the measured solar irradiance divided by the measured renderer response; kept only so the radiometric calibration record can state what the physical solve replaced. It was a validation render sun raised by hand from the tool default because a review found the baseline frames too dark, which treated the symptom of an unlit environment and an uncontrolled exposure rather than either cause")')
    nbk.sub('CAPTURE_SUN_INTENSITY = knob("CAPTURE_SUN_INTENSITY", 1200.0, float, units="light intensity")',
            'CAPTURE_SUN_INTENSITY = knob("CAPTURE_SUN_INTENSITY", 1200.0, float, units="light intensity", source_note="retired alongside RENDER_SUN and superseded by the derived physical sun intensity; kept only as the before value in the radiometric calibration record")')

    # The hand-set sun orientation knob has no remaining consumer: every instrument now aims the sun from the
    # ephemeris direction at the lighting epoch.
    nbk.sub('CAPTURE_SUN_ROTATE_XYZ_DEG = [float(x) for x in knob("CAPTURE_SUN_ROTATE_XYZ_DEG", "-45,25,0", units="deg", source_note="default sun orientation for jobs without an ephemeris sun vector").split(",")]\n', "")

    # The ephemeris loader recomputes the sun direction from the full validated table; hold it against the one
    # the lighting model derived from a single row, so a disagreement between the two reads is caught here.
    nbk.sub('hero_sun_dir = [float(v) for v in cp.asnumpy(sun_vec[epoch_idx])]',
            '_eph_sun_dir = [float(v) for v in cp.asnumpy(sun_vec[epoch_idx])]\n'
            '_sun_dir_disagreement = float(np.abs(np.array(_eph_sun_dir) - np.array(hero_sun_dir)).max())\n'
            'assert _sun_dir_disagreement < 1e-9, f"the sun direction the validated ephemeris table gives at the hero epoch disagrees with the one the lighting model derived from the raw row by {_sun_dir_disagreement:.2e}; the scene was lit from a direction the ephemeris does not support"\n'
            'print(f"hero-epoch sun direction cross-checked between the lighting model and the validated ephemeris table: agreement to {_sun_dir_disagreement:.2e}")')

    # Validation views: no presentation fill or rim, and a stated phase angle.
    for old, new in [
        ('"annotators": ["rgb"], "dome_texture": str(STAR_BG_EXR), "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY},',
         '"annotators": ["rgb"], "apply_semantics": False},'),
        ('"annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False},',
         '"annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "phase_angle_deg": 0.0},'),
        ('"annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY, "min_mean": 0.0, "sun_dir": hero_sun_dir, "sun_intensity": RENDER_SUN},\n'
         '    {"name": "annotated_reference"',
         '"annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "min_mean": 0.0},\n'
         '    {"name": "annotated_reference"'),
        ('"annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY, "min_mean": 0.0, "sun_dir": hero_sun_dir, "sun_intensity": RENDER_SUN},\n'
         ']',
         '"annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "min_mean": 0.0},\n'
         ']'),
        ('"annotators": [a.strip() for a in CAPTURE_ANNOTATORS.split(",")], "apply_semantics": True, "fill_intensity": HERO_FILL_INTENSITY},',
         '"annotators": [a.strip() for a in CAPTURE_ANNOTATORS.split(",")], "apply_semantics": True},'),
        ('"annotators": ["rgb", "instance_id_segmentation"], "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY},',
         '"annotators": ["rgb", "instance_id_segmentation"], "apply_semantics": False},'),
    ]:
        nbk.sub(old, new)

    # Presentation views keep their authored composition, so they opt out of the phase-angle cone explicitly.
    nbk.sub('"annotators": ["rgb", "semantic_segmentation"], "sun_dir": hero_sun_dir, "apply_semantics": True, "fill_intensity": HERO_FILL_INTENSITY, "rim_intensity": HERO_RIM_INTENSITY},',
            '"annotators": ["rgb", "semantic_segmentation"], "apply_semantics": True, "phase_angle_deg": 0.0, "fill_intensity": HERO_FILL_INTENSITY, "rim_intensity": HERO_RIM_INTENSITY},')
    nbk.sub('"annotators": ["rgb"], "sun_dir": hero_sun_dir, "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY, "rim_intensity": HERO_RIM_INTENSITY, "min_mean": 0.0},\n'
            '    {"name": "turntable_annotated"',
            '"annotators": ["rgb"], "apply_semantics": False, "phase_angle_deg": 0.0, "fill_intensity": HERO_FILL_INTENSITY, "rim_intensity": HERO_RIM_INTENSITY, "min_mean": 0.0},\n'
            '    {"name": "turntable_annotated"')
    nbk.sub('"annotators": ["rgb"], "sun_dir": hero_sun_dir, "apply_semantics": False, "fill_intensity": HERO_FILL_INTENSITY, "rim_intensity": HERO_RIM_INTENSITY, "min_mean": 0.0},\n'
            ']',
            '"annotators": ["rgb"], "apply_semantics": False, "phase_angle_deg": 0.0, "fill_intensity": HERO_FILL_INTENSITY, "rim_intensity": HERO_RIM_INTENSITY, "min_mean": 0.0},\n'
            ']')
    nbk.sub('"annotators": ["rgb", "semantic_segmentation", "instance_id_segmentation"], "apply_semantics": False,\n'
            '     "fill_intensity": HERO_FILL_INTENSITY, "min_mean": 0.0, "target_class": s',
            '"annotators": ["rgb", "semantic_segmentation", "instance_id_segmentation"], "apply_semantics": False,\n'
            '     "min_mean": 0.0, "target_class": s')

    # The material plate job authored its own sun direction to match its camera; the phase-angle cone does that
    # from the epoch sun instead, so the hand-built vector goes.
    nbk.sub('     "sun_dir": [math.cos(math.radians(15)) * math.cos(math.radians(10)), math.sin(math.radians(15)) * math.cos(math.radians(10)), math.sin(math.radians(10))],\n', '')


# ---------------------------------------------------------------------------- exposure evidence
EXPOSURE_EVIDENCE = '''\
# The exposure evidence: the same scene-linear buffer encoded the way the renderer's own display path would
# have encoded it, and the way this run encodes it, side by side with their pixel histograms. This is what the
# review asked for when it said the image quality verdict rested on an 8-bit rendering nobody had characterised.
_exposure_pairs = []
for _job_name, _frame in EXPOSURE_EVIDENCE_JOBS:
    _linear_path = DIR_CAPTURE / _job_name / f"HdrColor_f{_frame:03d}.npy"
    _kit_path = DIR_CAPTURE / _job_name / f"rgb_f{_frame:03d}.npy"
    if not _linear_path.exists():
        continue
    _linear = np.load(_linear_path)[..., :3].astype(np.float32)
    _measured = encode_display_host(_linear)
    _kit = np.load(_kit_path)[..., :3].astype(np.uint8) if _kit_path.exists() else None
    _exposure_pairs.append({"job": _job_name, "frame": _frame, "linear": _linear, "measured": _measured, "kit": _kit})
assert _exposure_pairs, f"no scene-linear buffer found for any of {[j for j, _ in EXPOSURE_EVIDENCE_JOBS]}; the exposure evidence cannot be built without one"

fig, axes = plt.subplots(len(_exposure_pairs), 3, figsize=(FIG_W_WIDE, FIG_H_STD * len(_exposure_pairs)), squeeze=False)
exposure_evidence_rows = []
for _row, _pair in enumerate(_exposure_pairs):
    _lum_lin = _pair["linear"].mean(axis=2)
    _lum_new = cp.asarray(_pair["measured"]).max(axis=2).astype(cp.float32)
    axes[_row][0].imshow(_pair["kit"] if _pair["kit"] is not None else _pair["measured"])
    axes[_row][0].set_title(f"{_pair['job']}: renderer display path" + ("" if _pair["kit"] is not None else " (unavailable, showing measured)"))
    axes[_row][0].axis("off")
    axes[_row][1].imshow(_pair["measured"])
    axes[_row][1].set_title(f"{_pair['job']}: solved exposure {EXPOSURE_SCALE:.4g}")
    axes[_row][1].axis("off")
    _bins = np.arange(0, 257, 4)
    if _pair["kit"] is not None:
        axes[_row][2].hist(cp.asnumpy(cp.asarray(_pair["kit"]).max(axis=2).ravel()), bins=_bins, histtype="step", color="#888888", linewidth=1.2, log=True, label="renderer display path")
    axes[_row][2].hist(cp.asnumpy(_lum_new.ravel()), bins=_bins, histtype="step", color="#76b900", linewidth=1.4, log=True, label="solved exposure")
    axes[_row][2].axvline(GATE_LUM_P50_MIN, color="#d62728", linestyle="--", linewidth=1.0, label=f"median floor {GATE_LUM_P50_MIN:.0f}")
    axes[_row][2].set_xlabel("display luminance (8-bit level)")
    axes[_row][2].set_ylabel("pixel count (log)")
    axes[_row][2].set_title("Pixel distribution before and after")
    axes[_row][2].legend(fontsize=7)
    exposure_evidence_rows.append({
        "job": _pair["job"], "frame": _pair["frame"],
        "linear_p50_w_m2_sr": round(float(np.percentile(_lum_lin, 50)), 6),
        "linear_p99_w_m2_sr": round(float(np.percentile(_lum_lin, 99)), 4),
        "lit_fraction": round(float((_lum_lin > LIT_RADIANCE_FLOOR).mean()), 5),
        "kit_display_p50": round(float(cp.percentile(cp.asarray(_pair["kit"]).max(axis=2).astype(cp.float32), 50)), 2) if _pair["kit"] is not None else None,
        "measured_display_p50": round(float(cp.percentile(_lum_new, 50)), 2),
        "measured_display_p99": round(float(cp.percentile(_lum_new, 99)), 2),
        "saturated_frac": round(float((_lum_new >= SAT_LEVEL).mean()), 6),
    })
fig.tight_layout()
save_fig(fig, "exposure_calibration.png", data={"exposure": lighting_model["exposure"], "frames": exposure_evidence_rows})
plt.show()
exposure_evidence_df = cudf.DataFrame(exposure_evidence_rows)
atomic_write_text(DIR_REPORTS / "exposure_evidence.json", json.dumps({"exposure": lighting_model["exposure"], "frames": exposure_evidence_rows}, indent=2),
                  producer="9.2 exposure evidence", note="before and after pixel distributions for the solved exposure")
step_done("exposure_evidence", frames=len(exposure_evidence_rows))
display(exposure_evidence_df)
print(f"exposure evidence over {len(exposure_evidence_rows)} scene-linear frame(s): solved exposure {EXPOSURE_SCALE:.4g} maps a fully lit {EXPOSURE_REFERENCE_ALBEDO:.2f} reflector to display-linear {EXPOSURE_TARGET_DISPLAY:.2f}")
'''

EXPOSURE_HOST_ENCODE = '''\
def encode_display_host(linear):
    """Host-side twin of the encode the capture scripts apply in-container, so any scene-linear buffer this
    notebook reads back can be shown and measured through exactly the transform that produced the shipped
    frames. The two are kept identical by construction: same exposure, same white point, same transfer."""
    x = np.clip(np.asarray(linear, dtype=np.float32)[..., :3], 0.0, None) * EXPOSURE_SCALE
    w = TONEMAP_WHITE_SCALE
    y = x * (1.0 + x / (w * w)) / (1.0 + x)
    if DISPLAY_TRANSFER == "srgb":
        y = np.where(y <= 0.0031308, y * 12.92, 1.055 * np.power(np.clip(y, 0.0031308, None), 1.0 / 2.4) - 0.055)
    return (np.clip(y, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
'''


def _exposure_evidence(nbk):
    nbk.sub("def image_content_metrics(png_path):", EXPOSURE_HOST_ENCODE + "\ndef image_content_metrics(png_path):")
    nbk.sub('print("8.3.3 Image Metrics & Capture Mask Helpers: defined image_content_metrics',
            'print("8.3.3 Image Metrics & Capture Mask Helpers: defined encode_display_host, image_content_metrics')
    nbk.insert_after('which is where the time and energy curves stop buying visible accuracy."))',
                     [("markdown", '<a id="sec9-2-10"></a>\n#### 9.2.10 Exposure Calibration Evidence\n\n'
                                   'The image quality bars are scored on 8-bit frames, so the transform that produces those frames is part of the measurement and is shown here rather than assumed. Each row is one captured scene-linear buffer encoded twice: once by the renderer\'s own display path, and once through the exposure solved in section 7.4.3, where a fully lit reference reflector of the stated albedo lands at its stated display level. The histograms are the evidence that the median-luminance floor is met by exposing the frame correctly rather than by adding light the scene does not have.'),
                      ("code", EXPOSURE_EVIDENCE)])
