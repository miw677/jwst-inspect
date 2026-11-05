#!/usr/bin/env python3
"""W3: material and BRDF calibration with factorial attribution.

Replaces the identity eccentricity-to-roughness multiply with a mapping derived from the microfacet
model Maya's Blinn implements and inverted through the renderer's own measured specular lobe; replaces
the raw-pixel bump gradient with a texel-and-UV normalised conversion whose amplitude comes from the
authoring scene; validates the tangent basis, green-channel convention and energy behaviour of the
derived normal maps on a controlled test plate; authors an MDL tier beside UsdPreviewSurface for the
gold-mirror and kapton regimes; and closes with a factorial that attributes the original darkness
between the lighting and the BRDF conversion instead of assuming which one caused it.
"""

TITLE = "measured Blinn-to-microfacet roughness, texel-normalised normals, MDL tier, lighting-vs-BRDF factorial"

# ------------------------------------------------------------------------------------ A. knobs
BRDF_KNOBS_MD = '''\
<a id="sec4-3-1"></a>
### 4.3.1 BRDF Calibration & Factorial Knobs

The recovered Maya shaders are Blinn, and the release stage is microfacet. Nothing in either format states the conversion between them, so it is derived here from the model Blinn (1977) defines and then inverted through the renderer's own measured specular lobe, which is what makes the resulting roughness a measurement rather than a guess. The bump conversion carries the same treatment: its amplitude comes from the authoring scene and its gradient is normalised by the texel and UV scale the mesh actually carries, so the derived slope is a slope and not a pixel difference.
'''

BRDF_KNOBS = '''\
# G1-01 BRDF conversion knobs. Maya's Blinn "eccentricity" is the root-mean-square microfacet slope m of the
# Beckmann facet-slope distribution in Blinn's 1977 model, which is what Maya's Blinn shader implements; the
# release stage's UsdPreviewSurface specular lobe is GGX. The two distributions are not the same function, so
# the conversion is a numeric lobe match (Beckmann m to GGX alpha) followed by an inversion of the renderer's
# own measured roughness-to-alpha response. Both legs report a residual and both residuals gate the run.
BLINN_ECC_MODEL = knob("BLINN_ECC_MODEL", "beckmann_rms_slope", valid="beckmann_rms_slope", source_note="interpretation of the recorded Maya Blinn eccentricity: the RMS microfacet slope m of the Beckmann facet-slope distribution in Blinn, 'Models of Light Reflection for Computer Synthesized Pictures', SIGGRAPH 1977, which Maya's Blinn shader implements")
NDF_MATCH_THETA_SAMPLES = knob("NDF_MATCH_THETA_SAMPLES", 4096, int, units="samples", source_note="half-angle samples used when the Beckmann and GGX normal-distribution functions are matched; the match is a projected-solid-angle-weighted least squares over this grid")
NDF_MATCH_ALPHA_MIN = knob("NDF_MATCH_ALPHA_MIN", 0.002, float, source_note="lower end of the GGX alpha search when a Beckmann slope is matched")
NDF_MATCH_ALPHA_MAX = knob("NDF_MATCH_ALPHA_MAX", 1.0, float, source_note="upper end of the GGX alpha search when a Beckmann slope is matched")
NDF_MATCH_ALPHA_STEPS = knob("NDF_MATCH_ALPHA_STEPS", 2048, int, units="steps", source_note="log-spaced GGX alpha candidates evaluated in the lobe match; the grid is dense enough that its own quantisation is far below the fit residual")
NDF_MATCH_RESIDUAL_MAX = knob("NDF_MATCH_RESIDUAL_MAX", 0.35, float, source_note="largest accepted normalised L2 residual between a recorded Beckmann lobe and its best-matching GGX lobe; above this the two distributions are too different in shape for a single-parameter conversion to be honest and the run stops")

# The renderer's own roughness convention is measured, not assumed: a row of spheres of known roughness is
# rendered under a distant light of negligible angular size, the per-pixel half-angle geometry is reconstructed
# analytically, and the GGX alpha each authored roughness actually produces is fitted from the rendered lobe.
# The probed roughness values are not a hand-written list: they are laid down around the widths the recorded
# eccentricities actually need, so the inversion below is always an interpolation and never an extrapolation.
SPECULAR_PROBE_POINTS = knob("SPECULAR_PROBE_POINTS", 9, int, units="spheres", source_note="reference spheres rendered across the probed range; nine gives an interior spacing finer than the spread of the recorded eccentricities while keeping every sphere large enough in frame to resolve its lobe")
SPECULAR_PROBE_ALPHA_MARGIN = knob("SPECULAR_PROBE_ALPHA_MARGIN", 1.6, float, source_note="factor the probed GGX-width range is widened by beyond the narrowest and widest width the recorded eccentricities require, so the measured response brackets every needed width with room to spare and the inversion interpolates rather than extrapolates")
SPECULAR_PROBE_RES = knob("SPECULAR_PROBE_RES", 1536, int, units="px", source_note="square resolution of the reference-sphere frame. This is not reduced in the quick mode, and that is deliberate: the narrowest lobe in the probed set spans 5.1 px at half maximum here and 2.6 px at half this resolution, which is under the bar that says the frame resolves the lobe at all, so a reduced-resolution run would not be a cheaper version of this measurement but a failing one. The sample count is what the quick mode reduces")
SPECULAR_PROBE_SPP = knob("SPECULAR_PROBE_SPP", moded(512, 128), int, units="samples/px", source_note="path-traced samples per pixel for the reference-sphere frame; a specular lobe fit is a fit to a ratio of small numbers in the tail, so this is deliberately above the capture-suite sample count")
SPECULAR_PROBE_LIGHT_ELEV_DEG = knob("SPECULAR_PROBE_LIGHT_ELEV_DEG", 40.0, float, units="deg", source_note="angle between the probe camera axis and the probe light, so the specular peak sits well inside the sphere silhouette instead of on its limb where the projected area collapses")
SPECULAR_PROBE_SPHERE_FRAC = knob("SPECULAR_PROBE_SPHERE_FRAC", 0.78, float, source_note="fraction of its grid cell each reference sphere fills; below one so neighbouring spheres never touch and each mask is unambiguous")
SPECULAR_PROBE_TIME_LIMIT = knob("SPECULAR_PROBE_TIME_LIMIT", "00:40:00", source_note="Slurm wall limit for the combined specular and normal-convention probe step")
SPECULAR_FIT_MASK_IOU_MIN = knob("SPECULAR_FIT_MASK_IOU_MIN", 0.995, float, source_note="smallest accepted intersection-over-union between the analytically predicted sphere mask and the rendered instance-id mask; this is the check that the host-side camera and ray-sphere reconstruction matches the renderer's own projection, without which every per-pixel half-angle would be wrong. The bar is this tight because the reference spheres are authored as meshes fine enough that the measured agreement is 0.9995 to 0.9997 across the set, so anything looser would no longer be testing the reconstruction")
SPECULAR_FIT_RESIDUAL_MAX = knob("SPECULAR_FIT_RESIDUAL_MAX", 0.10, float, source_note="largest accepted normalised RMS residual of the rendered-lobe fit per sphere; above this the microfacet model does not describe what the renderer drew and the derived roughness would not mean what it claims. Measured against the authored reference meshes the worst residual across the set is 0.065, so this leaves headroom of about half again and still catches the 0.3 to 0.5 residuals that a sphere carrying a normal spread of its own produces")
SPECULAR_PROBE_SPHERE_SEGMENTS = knob("SPECULAR_PROBE_SPHERE_SEGMENTS", 128, int, units="segments", source_note="segments around the equator of each authored reference sphere. The spheres are explicit meshes rather than UsdGeom.Sphere primitives because the implicit surface is tessellated at a refinement level outside this script's control, and that tessellation was measured to add about 1.7 degrees of normal spread, which broadened the narrowest lobe by 27 percent. At this count the facet's own normal error is a small fraction of the narrowest width being fitted, which the fit checks and records")
SPECULAR_PROBE_FACET_FRAC_MAX = knob("SPECULAR_PROBE_FACET_FRAC_MAX", 0.05, float, source_note="largest accepted ratio of the reference sphere's facet normal error to the narrowest fitted GGX width. This is the bound that says the sphere is not contributing a lobe of its own, in the same form as the bound on the light's angular size")
SPECULAR_FIT_MIN_PIXELS = knob("SPECULAR_FIT_MIN_PIXELS", 4000, int, units="px", source_note="fewest lit pixels a reference sphere must contribute before its lobe is fitted")
SPECULAR_FIT_MIN_HWHM_PX = knob("SPECULAR_FIT_MIN_HWHM_PX", 3.0, float, units="px", source_note="fewest pixels the fitted lobe must span at half maximum. A lobe narrower than the pixel grid is point-sampled by the host model where the renderer area-averaged it, which biases the fit toward the sampling and not the material, so this is measured per sphere from the reconstructed half-angle gradient and gates the row")
SPECULAR_RESPONSE_R2_MIN = knob("SPECULAR_RESPONSE_R2_MIN", 0.995, float, source_note="smallest accepted coefficient of determination for the fitted alpha against the square of the authored roughness; UsdPreviewSurface's specular lobe is specified on that convention, and this is where the run finds out whether this renderer build honours it")

# Probe illumination. A distant light is a delta source in the limit of zero angular size, but this RTX build was
# measured to render a zero-angle distant light unreliably, so the probe uses the smallest angle that is sampled
# and then proves the source is still negligible against the narrowest lobe it fits.
PROBE_LIGHT_ANGLE_DEG = knob("PROBE_LIGHT_ANGLE_DEG", 0.02, float, units="deg", source_note="angular diameter of every probe light. Measured on this build: a UsdLux DistantLight authored at angle zero is not reliably sampled by the path tracer and can return an unlit frame, so the probe uses a small non-zero disc instead of a mathematical delta and bounds the difference explicitly through SPECULAR_FIT_LIGHT_ANGLE_FRAC_MAX")
SPECULAR_FIT_LIGHT_ANGLE_FRAC_MAX = knob("SPECULAR_FIT_LIGHT_ANGLE_FRAC_MAX", 0.05, float, source_note="largest accepted ratio of the probe light's half-angle in radians to the narrowest fitted GGX width. Below this the source disc widens the rendered lobe by a fraction of its own width that is far under the fit residual, which is what entitles the fit to treat the source as a delta and skip convolving it")
PROBE_FLOOR_MAX = knob("PROBE_FLOOR_MAX", 1e-6, float, units="scene-linear radiance", source_note="largest accepted radiance anywhere in the probe frames with every authored light switched off. The probe fits a ratio of small numbers, so any illumination it did not author, a default viewport light or a stray dome, would land in the fit as signal; this is the pass that proves there is none")
PROBE_SETTLE_MAX_STEPS = knob("PROBE_SETTLE_MAX_STEPS", 12, int, units="frames", source_note="most frames a probe pass may step while waiting for the renderer to deliver a lit frame. This build was measured to return an entirely empty buffer for the first frames after a lighting or render-setting change, with the count depending on the sample count, so every pass establishes readiness by finding light in the frame rather than by trusting a fixed number of warm-up steps, and records how many frames that took")

# Bump-to-normal conversion. The height amplitude is recovered from the authoring scene rather than assumed,
# and the gradient is divided by the surface distance a texel actually spans on the mesh that binds the map.
MAYA_BUMP_FORM = knob("MAYA_BUMP_FORM", "RBUM", source_note="Maya binary form code of the bump2d node, whose bumpDepth is the height amplitude the recorded bump chains carry; the shading-network recovery keeps the chain but not this scalar, so it is read here from the same authoring scene the recovery hashed")
MAYA_BUMP_DEPTH_PLUG = knob("MAYA_BUMP_DEPTH_PLUG", "bd", source_note="short name Maya writes bumpDepth under in the binary scene")
# Every Maya linear working unit in metres. The scene's own unit is read from the LUNI chunk of its header rather
# than assumed, because bumpDepth is a length in that unit and the slope derived from it divides by a distance
# measured in stage units; the two are a hundred apart on this asset.
MAYA_LINEAR_UNIT_METRES = {"mm": 0.001, "cm": 0.01, "dm": 0.1, "m": 1.0, "km": 1000.0,
                           "in": 0.0254, "ft": 0.3048, "yd": 0.9144, "mi": 1609.344}
BUMP_LUMINANCE_WEIGHTS = [float(v) for v in knob("BUMP_LUMINANCE_WEIGHTS", "0.30,0.59,0.11", source_note="Maya's luminance weights, used because the recorded bump chains read the file node's outAlpha with alphaIsLuminance, so the height field is that luminance and not a channel mean").split(",")]
BUMP_SLOPE_CLAMP = knob("BUMP_SLOPE_CLAMP", 8.0, float, units="dimensionless slope", source_note="largest surface slope a single texel of a recovered height map is allowed to imply; a legacy map digitised at low bit depth can carry single-texel steps that encode a discontinuity rather than a real gradient, and an unclamped normal there points nearly into the surface")
NORMAL_MEAN_TILT_MAX_DEG = knob("NORMAL_MEAN_TILT_MAX_DEG", 2.0, float, units="deg", source_note="largest accepted angle between the mean derived normal over a map and the geometric normal; a perturbation that tilts the surface on average is adding a net shading bias rather than texture, which under uniform illumination shows up directly as a change in mean radiance")
TEXEL_DENSITY_MIN_FACES = knob("TEXEL_DENSITY_MIN_FACES", 8, int, units="faces", source_note="fewest UV-carrying faces a bound mesh must contribute before it counts toward a material's measured texel density")
TEXEL_DENSITY_MAX_MESHES = knob("TEXEL_DENSITY_MAX_MESHES", 24, int, units="meshes", source_note="most bound meshes sampled per material when its texel density is measured; the density is a per-face median and converges long before the whole membership list is walked")
TEXEL_DENSITY_MAX_FACES = knob("TEXEL_DENSITY_MAX_FACES", 20000, int, units="faces", source_note="most faces read per sampled mesh when the UV-to-world Jacobian is measured")
TEXEL_ANISOTROPY_MAX = knob("TEXEL_ANISOTROPY_MAX", 8.0, float, source_note="largest accepted ratio between a material's measured texel density along the two texture axes; beyond it a single isotropic bump amplitude is not a fair description of the mapping and the row is reported as anisotropic rather than silently averaged")
BUMP_RMS_SLOPE_MAX = knob("BUMP_RMS_SLOPE_MAX", 2.0, float, units="dimensionless slope", source_note="largest accepted root-mean-square surface slope of a fully normalised bump map. The normalisation divides the recovered bumpDepth by the texel scale measured on the delivered stage, so it is only a slope if both are in stage units; this bar is what caught them not being, at the factor of a hundred between the authoring scene's centimetres and the stage's metres, and it stays as the guard that the conversion between them is still being applied")
TEXEL_DENSITY_QUANTILE = knob("TEXEL_DENSITY_QUANTILE", 0.5, float, source_note="quantile of the per-face texel density taken as a material's representative value; the median resists the handful of degenerate faces the delivered mesh carries")

# Normal-map convention probe: five patches of known tilt, each a solid-colour tangent-space normal texture read
# through the same UsdUVTexture scale and bias the authored materials use, lit from four directions in turn.
NORMAL_PROBE_TILT_DEG = knob("NORMAL_PROBE_TILT_DEG", 30.0, float, units="deg", source_note="tilt encoded into each convention patch; large enough that the brightness ordering is unambiguous at the probe's sample count and small enough to stay far from grazing")
NORMAL_PROBE_LIGHT_ELEV_DEG = knob("NORMAL_PROBE_LIGHT_ELEV_DEG", 45.0, float, units="deg", source_note="angle between the plate normal and each convention light, the geometry that makes a tilt toward the light measurably brighter than a tilt away from it")
NORMAL_PROBE_RES = knob("NORMAL_PROBE_RES", moded(512, 320), int, units="px", source_note="square resolution of the convention-plate frames; the measurement is a patch mean, so this only has to resolve the patches")
NORMAL_PROBE_SPP = knob("NORMAL_PROBE_SPP", moded(256, 64), int, units="samples/px", source_note="path-traced samples per pixel for the convention plates")
NORMAL_PROBE_MARGIN = knob("NORMAL_PROBE_MARGIN", 0.05, float, source_note="smallest relative brightness separation that lets the probe call which tangent direction a channel drives; below it the frame is called ambiguous and the run stops rather than guessing a convention")
NORMAL_PROBE_ENERGY_TOL = knob("NORMAL_PROBE_ENERGY_TOL", 0.05, float, source_note="largest accepted relative difference in dome-lit mean radiance between the flat reference patch and the sinusoidally perturbed patch; a perturbation that changes mean radiance under uniform illumination is not conserving energy")
NORMAL_PROBE_SINE_SLOPE = knob("NORMAL_PROBE_SINE_SLOPE", 0.35, float, units="dimensionless slope", source_note="peak surface slope of the sinusoidal patch used for the energy check, chosen near the steepest slope the recovered bump maps produce")

# MDL tier. Authored into its own layer, so the release stage keeps one renderable surface definition and the
# comparison is an explicit pair of renders rather than a silent substitution of one shading language for another.
MDL_MODULE = knob("MDL_MODULE", "OmniPBR.mdl", source_note="MDL module the Omniverse RTX renderer ships and resolves by name; the MDL tier is authored against it rather than a bespoke module so the layer opens in any Kit-based application without a search-path change")
MDL_SUBIDENTIFIER = knob("MDL_SUBIDENTIFIER", "OmniPBR", source_note="material definition inside the MDL module")
MDL_REGIME_ROLES = [s.strip() for s in knob("MDL_REGIME_ROLES", "gold_mirror,kapton_sunshield", source_note="the two material regimes the MDL tier covers, named as the north-star components whose appearance the phase depends on").split(",")]
MDL_GOLD_MATCH = knob("MDL_GOLD_MATCH", "mirror", source_note="lowercase substrings of a recorded shader name that place its material in the gold-mirror regime. The authoring scene names its mirror shaders mirror_blinn and omnimirror_blinn, and those are the two this matches; sa_edge_gold is the solar-array edge trim and is deliberately not swept in, because a regime named for the primary mirror has to contain the primary mirror's material and nothing that merely shares its colour")
MDL_KAPTON_MATCH = knob("MDL_KAPTON_MATCH", "shld", source_note="lowercase substrings that place a recorded material in the kapton sunshield regime. The authoring scene abbreviates the sunshield to shld, so the members are shld_pink1, shld_silv1 and shld_double; the multi-layer insulation blankets named mli elsewhere in the scene are a different material on different components and are not matched here")

# Lighting-versus-BRDF factorial. Four two-level factors crossed completely, every cell rendered from the same
# camera at the same sample count, and scored on the calibrated frame metrics so the attribution is a measured
# decomposition of the frame's log-luminance rather than a narrative about which change mattered.
FACTORIAL_ENABLED = knob("FACTORIAL_ENABLED", moded(True, True), lambda v: str(v).lower() in ("1", "true", "yes"), source_note="whether the lighting-versus-BRDF factorial runs; it is the evidence that closes the darkness finding, so it runs in every mode and only the resolution and sample count reduce in test")
FACTORIAL_W = knob("FACTORIAL_W", moded(960, 480), int, units="px")
FACTORIAL_H = knob("FACTORIAL_H", moded(540, 270), int, units="px")
FACTORIAL_SPP = knob("FACTORIAL_SPP", moded(96, 24), int, units="samples/px", source_note="samples per pixel per factorial cell; the response is a masked distribution statistic over the whole subject, which converges far faster than a per-pixel image comparison")
FACTORIAL_TIMEOUT_S = knob("FACTORIAL_TIMEOUT_S", moded(5400, 1800), int, units="s", source_note="wall limit for the factorial lane, which renders every cell in one contained launch")
FACTORIAL_LEGACY_SUN_INTENSITY = knob("FACTORIAL_LEGACY_SUN_INTENSITY", 3000.0, float, units="UsdLux intensity", source_note="the sun intensity this notebook shipped before the illumination was derived from the TSIS-1 spectrum and the ephemeris; retained only as the low level of the lighting factor, which is what makes the original darkness reproducible and therefore attributable")
FACTORIAL_LEGACY_SUN_ROTATE_XYZ_DEG = [float(v) for v in knob("FACTORIAL_LEGACY_SUN_ROTATE_XYZ_DEG", "-45,25,0", units="deg", source_note="the sun orientation that shipped with the legacy intensity, kept with it so the low level of the lighting factor is the whole original rig and not a partial one").split(",")]
FACTORIAL_ATTRIBUTION_R2_MIN = knob("FACTORIAL_ATTRIBUTION_R2_MIN", 0.90, float, source_note="smallest accepted coefficient of determination for the main-effects-plus-pairwise model of the factorial response; below it the four factors do not explain the frame and no attribution derived from them would be sound")
'''

# --------------------------------------------------------- B. analytic Beckmann-to-GGX lobe match (host)
NDF_MD = '''\
<a id="sec7-1-6"></a>
### 7.1.6 Blinn Eccentricity To Microfacet Roughness

The recovered shaders are Maya Blinn and the release stage is microfacet, and the conversion between them was an identity multiply: the recorded eccentricity was written into `roughness` unchanged, which is a different lobe on a different parameterisation. It is derived here in two measured legs.

The first leg is analytic and runs on the GPU. Eccentricity is the root-mean-square microfacet slope of the Beckmann facet-slope distribution in Blinn's 1977 model; the release lobe is GGX. For each recorded eccentricity the Beckmann distribution is matched against the GGX family over half-angle, weighted by projected solid angle, and the best GGX width is taken with its residual. Two lobes of different shape cannot be made identical by one parameter, so the residual is reported per eccentricity and bounded, and the half-width at half maximum of both lobes is carried beside it as the interpretable form of the same number.

The second leg is measured, in section 7.1.6.1: a GGX width is still not a `roughness` input, because only the renderer knows what its own input means. A row of reference spheres of known authored roughness is rendered, each rendered lobe is fitted for the GGX width it actually produced, and the recorded eccentricities are converted by inverting that measured response. The fitted response is also checked against the square-law UsdPreviewSurface specifies, which is how this run finds out whether this renderer build honours the convention rather than assuming it does.
'''

NDF_CODE = '''\
# Match each recorded Blinn eccentricity to the GGX lobe width closest to it, on the GPU, over a dense
# half-angle grid weighted by projected solid angle. Both distributions are normalised the same way, so the
# residual below is a shape difference and not a scale difference, and it is the honest statement of how much
# of the original Blinn lobe a single-parameter microfacet lobe can carry.
TEL.set_phase("7.1 textures")
_theta = cp.linspace(0.0, math.pi / 2.0 * 0.999, NDF_MATCH_THETA_SAMPLES, dtype=cp.float64)
_cos, _sin = cp.cos(_theta), cp.sin(_theta)
_weight = _cos * _sin  # projected solid angle: dω cosθ = 2π cosθ sinθ dθ
_alpha_grid = cp.logspace(math.log10(NDF_MATCH_ALPHA_MIN), math.log10(NDF_MATCH_ALPHA_MAX), NDF_MATCH_ALPHA_STEPS, dtype=cp.float64)

def beckmann_ndf(m):
    """Beckmann facet-slope distribution at RMS slope m, as Blinn's 1977 model uses it, over the half-angle grid."""
    tan2 = (_sin / _cos) ** 2
    return cp.exp(-tan2 / (m * m)) / (math.pi * m * m * _cos ** 4)

def ggx_ndf(alpha):
    """Trowbridge-Reitz (GGX) normal distribution at width alpha over the half-angle grid, broadcasting alpha."""
    a2 = cp.asarray(alpha, dtype=cp.float64).reshape(-1, 1) ** 2
    return a2 / (math.pi * (_cos.reshape(1, -1) ** 2 * (a2 - 1.0) + 1.0) ** 2)

def hwhm_of(profile):
    """Half-angle at which a monotonically falling lobe profile reaches half its peak, by linear interpolation."""
    p = cp.asarray(profile).ravel()
    half = p[0] / 2.0
    below = cp.nonzero(p <= half)[0]
    if below.size == 0:
        return float(_theta[-1])
    i = int(below[0])
    if i == 0:
        return 0.0
    t0, t1, p0, p1 = float(_theta[i - 1]), float(_theta[i]), float(p[i - 1]), float(p[i])
    return t0 + (t1 - t0) * (p0 - float(half)) / max(p0 - p1, 1e-30)

def match_beckmann_to_ggx(m):
    """Return the GGX width closest to the Beckmann lobe of RMS slope m, its normalised residual, and both widths."""
    target = beckmann_ndf(m)
    candidates = ggx_ndf(_alpha_grid)
    # Scale-free comparison: each candidate is allowed its own least-squares amplitude, so the match is on lobe
    # shape. Both distributions already integrate to one over projected solid angle, so the recovered amplitudes
    # come out near unity and a large residual means the shapes genuinely differ.
    num = (candidates * target.reshape(1, -1) * _weight.reshape(1, -1)).sum(axis=1)
    den = (candidates * candidates * _weight.reshape(1, -1)).sum(axis=1)
    scale = num / den
    resid = cp.sqrt(((candidates * scale.reshape(-1, 1) - target.reshape(1, -1)) ** 2 * _weight.reshape(1, -1)).sum(axis=1)
                    / (target ** 2 * _weight).sum())
    best = int(cp.argmin(resid))
    return (float(_alpha_grid[best]), float(resid[best]), hwhm_of(target), hwhm_of(candidates[best]), float(scale[best]))

recorded_eccentricities = sorted({round(float(rec["shader_parameters"]["ec"][0]), 9)
                                  for rec in record_by_material.values() if "ec" in rec.get("shader_parameters", {})})
assert recorded_eccentricities, "the recovered record carries no Blinn eccentricity at all; there is nothing to convert and the material authoring below would have no roughness source"
ndf_rows = []
for ecc in recorded_eccentricities:
    alpha, resid, hwhm_b, hwhm_g, scale = match_beckmann_to_ggx(ecc)
    ndf_rows.append({"eccentricity": ecc, "ggx_alpha": alpha, "lobe_residual": resid,
                     "beckmann_hwhm_deg": math.degrees(hwhm_b), "ggx_hwhm_deg": math.degrees(hwhm_g),
                     "hwhm_ratio": hwhm_g / max(hwhm_b, 1e-12), "amplitude": scale,
                     "materials": sum(1 for rec in record_by_material.values()
                                      if abs(float(rec.get("shader_parameters", {}).get("ec", [-1])[0]) - ecc) < 1e-9)})
ndf_match_df = cudf.DataFrame(ndf_rows)
worst_lobe_residual = float(ndf_match_df["lobe_residual"].max())
assert worst_lobe_residual <= NDF_MATCH_RESIDUAL_MAX, f"the worst Beckmann-to-GGX lobe match leaves a normalised residual of {worst_lobe_residual:.3f} against the {NDF_MATCH_RESIDUAL_MAX:.3f} bar; a single microfacet width cannot carry these recorded lobes and the conversion would be reporting a precision it does not have"
GGX_ALPHA_FOR_ECCENTRICITY = {row["eccentricity"]: row["ggx_alpha"] for row in ndf_rows}
note(f"Blinn-to-microfacet lobe match: {len(ndf_rows)} distinct recorded eccentricit(ies) from {BLINN_ECC_MODEL}, GGX widths {min(GGX_ALPHA_FOR_ECCENTRICITY.values()):.4f} to {max(GGX_ALPHA_FOR_ECCENTRICITY.values()):.4f}, worst residual {worst_lobe_residual:.3f}")
print(f"Beckmann-to-GGX lobe match over {NDF_MATCH_THETA_SAMPLES} half-angle samples and {NDF_MATCH_ALPHA_STEPS} candidate widths: {len(ndf_rows)} recorded eccentricity value(s) covering {int(ndf_match_df['materials'].sum())} material(s)")
for row in ndf_rows:
    print(f"  eccentricity {row['eccentricity']:.4f} -> GGX alpha {row['ggx_alpha']:.4f} (Blinn lobe half-width {row['beckmann_hwhm_deg']:.2f} deg against {row['ggx_hwhm_deg']:.2f} deg matched, residual {row['lobe_residual']:.3f}, {row['materials']} material(s))")
display(ndf_match_df)
'''

# --------------------------------------------------------- C. in-container specular + normal probe script
BRDF_PROBE_MD = '''\
<a id="sec7-1-6-1"></a>
#### 7.1.6.1 Reference Sphere & Test Plate Probe

One container launch renders everything the BRDF conversion has to measure, in a stage it authors itself so nothing about the delivered asset can enter the result.

The reference spheres are authored as explicit meshes rather than as `UsdGeom.Sphere` primitives. An implicit sphere is tessellated by Hydra at a refinement level this probe does not control, and that tessellation was measured to carry about 1.7 degrees of normal spread of its own: it broadened the narrowest reference lobe until the fitted width sat 27 per cent above the authored roughness squared and the fit residual reached 0.46, where the model is otherwise good to a few per cent. Authoring the mesh puts the tessellation under the probe's control and the shading normals on the exact surface, which took the same measurement to a residual of 0.010, and across the full set of spheres it holds the fitted width to the authored roughness squared to within a few per cent at a silhouette agreement of 0.9995 or better. The facet's residual normal error is then bounded against the narrowest width fitted, in the same form as the light's angular size.

The spheres are a grid of known authored roughness under a distant light small enough that what the frame carries is the specular lobe alone rather than the lobe convolved with the source. A mathematical delta light would be the ideal here, and this build was measured to render a `UsdLux` `DistantLight` authored at `angle` zero unreliably, returning an unlit frame, so the probe uses the smallest disc that is sampled and then bounds what that costs: the fit reports the source half-angle as a fraction of the narrowest lobe it fitted, and that fraction is gated. The camera, the light and the sphere geometry are all written into the record, which lets the notebook reconstruct the incident, view and half-vector at every pixel analytically and fit the lobe against the microfacet model rather than against a peak-width heuristic. That reconstruction is itself checked, against the renderer's own instance-id mask, before any fit is trusted, and so is the width in pixels of every lobe fitted, because a lobe thinner than the pixel grid would be a measurement of the sampling.

The probed roughness values are not written down. They are placed around the microfacet widths the recorded eccentricities were matched to in the previous section, widened by a margin, so the inversion that follows is always an interpolation inside measured ground.

No pass reads a fixed frame number. This build was measured to hand back an entirely empty buffer for the first frames after a lighting or render-setting change, and how many frames it withholds depends on the sample count, so a step count is not a readiness condition. Light in the frame is, because every pass authors a light that must reach the camera, so each pass steps until its product carries signal above the dark floor, takes one further accumulated frame, and records how many steps that took. The same budget bounds the dark frame, so illumination arriving late still counts against it.

A dark frame with every authored light at zero is taken between the specular pass and the plate passes, on both render products. It is taken there rather than first for a reason: by then the pipeline has already delivered a lit frame, so a black frame is evidence that the probe authored all the light there is, whereas a black frame at startup is equally consistent with a renderer that has not begun. A specular lobe fit is a fit to small numbers in a tail, so illumination the probe did not author would enter the result as signal. The measured peak with the lights off is carried in the record, and it is six orders of magnitude below the lit peak.

The test plate carries the other half: five patches whose tangent-space normal is a known tilt, read through the same texture scale and bias the authored materials use, lit from four directions in turn. Which patch brightens under which light is what tells the run whether the red channel drives the first texture coordinate, which sign the green channel carries, and whether the tangent frame is right-handed on this build; a sixth sinusoidally perturbed patch and a flat reference, both under a uniform dome, are the energy check. None of these are conventions this notebook is entitled to assume, because getting any of them wrong shifts the shading of every bump-mapped surface in the release stage.
'''

BRDF_PROBE_CODE = '''\
# Write the in-container BRDF probe. Two measurements share one Kit launch and one stage, kept far apart with a
# camera each: the reference-sphere grid for the specular response, and the convention plate for the normal-map
# tangent frame and energy behaviour. Lighting is switched per pass, so no pass is contaminated by another's light.
BRDF_PROBE = \'\'\'# BRDF probe: render reference spheres of known roughness under a distant light of negligible angular size,
# and a normal-map convention plate under four directional lights and one uniform dome. Every pass is preceded by a
# dark-frame pass that proves the probe is measuring only the light it authored. Defines no numeric defaults of its own.
import json
import math
import os
import time

spec = json.loads(open(os.environ["BRDF_SPEC"]).read())
for required in ("roughness_values", "sphere_res", "sphere_spp", "light_elev_deg", "sphere_frac", "grid_cols",
                 "plate_patches", "plate_res", "plate_spp", "plate_light_elev_deg", "plate_lights", "dome_intensity",
                 "probe_light_intensity", "light_angle_deg", "floor_max", "settle_max_steps", "sphere_segments",
                 "render_mode", "warmup_updates", "record_path", "buffer_dir", "seed"):
    assert required in spec, f"BRDF probe spec missing required key {required}; the probe carries no fallback values"
LIGHT_ANGLE = float(spec["light_angle_deg"])
FLOOR_MAX = float(spec["floor_max"])
SETTLE_MAX_STEPS = int(spec["settle_max_steps"])

# The application is deliberately started at one sample per pixel and the measurement sample count is set later,
# once, through the replicator setting. Measured on this build: when the value handed to SimulationApp equals the
# value later passed to set_render_pathtraced, the path-traced buffer for a second render product is never
# delivered and the annotator returns an all-zero frame with no error anywhere. Starting low leaves the sample
# count with a single owner and the write always a real change.
from isaacsim import SimulationApp
sim = SimulationApp({"headless": True, "width": int(spec["sphere_res"]), "height": int(spec["sphere_res"]),
                     "renderer": spec["render_mode"], "samples_per_pixel_per_frame": 1})

import numpy as np
import omni.replicator.core as rep
import omni.usd
from pxr import Gf, Sdf, UsdGeom, UsdLux, UsdShade, Vt

rep.set_global_seed(int(spec["seed"]))
rep.orchestrator.set_capture_on_play(False)
ctx = omni.usd.get_context()
ctx.new_stage()
stage = ctx.get_stage()
UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(stage, 1.0)
os.makedirs(spec["buffer_dir"], exist_ok=True)

def pure_specular(path, roughness):
    """A black dielectric whose only response is a white specular lobe of the given roughness. Diffuse is zero so
    nothing but the lobe reaches the camera, and the specular colour is one so the Fresnel term is unity at every
    angle and drops out of the fit entirely instead of being a second unknown."""
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(1, 1, 1))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(roughness))
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material

def mesh_sphere(path, centre, r, segments):
    """A closed sphere authored as an explicit mesh carrying the exact analytic unit normal at every vertex.

    A UsdGeom.Sphere is an implicit surface that Hydra tessellates at a refinement level this script does not
    control, and that tessellation was measured to add a normal spread of its own of roughly 1.7 degrees: it
    broadened the narrowest reference lobe enough to push the fitted width 27 percent above the authored roughness
    squared and left a fit residual of 0.46 where the model is otherwise good to a few percent. Authoring the sphere
    here puts the tessellation under the probe's control and its shading normals on the exact surface, which took
    the same measurement to a residual of 0.010 and a silhouette agreement of 0.9999."""
    rings = max(int(segments) // 2, 2)
    polar = np.linspace(0.0, math.pi, rings + 1)[1:-1]                      # pole rings collapse to one vertex each
    azim = np.linspace(0.0, 2.0 * math.pi, int(segments), endpoint=False)
    unit = np.concatenate([
        np.asarray([[0.0, 0.0, 1.0]]),
        np.stack([(np.sin(polar)[:, None] * np.cos(azim)[None, :]).ravel(),
                  (np.sin(polar)[:, None] * np.sin(azim)[None, :]).ravel(),
                  np.repeat(np.cos(polar), int(segments))], axis=1),
        np.asarray([[0.0, 0.0, -1.0]])])
    points = np.asarray(centre, dtype=np.float64)[None, :] + r * unit
    # Vertex indices: 0 is the north pole, the interior rings follow in polar order, the south pole is last. Faces
    # are wound so the geometric normal points outward, which is what keeps the path tracer on the lit side.
    interior = len(polar)
    j = np.arange(int(segments))
    jn = (j + 1) % int(segments)
    south = 1 + interior * int(segments)
    counts, indices = [], []
    counts.extend([3] * int(segments))
    indices.extend(np.stack([np.zeros_like(j), 1 + j, 1 + jn], axis=1).ravel().tolist())
    for i in range(interior - 1):
        a, b = 1 + i * int(segments), 1 + (i + 1) * int(segments)
        counts.extend([4] * int(segments))
        indices.extend(np.stack([a + j, b + j, b + jn, a + jn], axis=1).ravel().tolist())
    last = 1 + (interior - 1) * int(segments)
    counts.extend([3] * int(segments))
    indices.extend(np.stack([np.full_like(j, south), last + jn, last + j], axis=1).ravel().tolist())
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.asarray(counts, dtype=np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(indices, dtype=np.int32)))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(unit.astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    lo = [float(v) - r for v in centre]
    hi = [float(v) + r for v in centre]
    mesh.CreateExtentAttr([Gf.Vec3f(*lo), Gf.Vec3f(*hi)])
    return mesh

# Reference spheres on a square grid in the z = 0 plane, one authored roughness each, sized so neighbours never
# touch. The grid pitch and radius go into the record: the notebook reconstructs the same geometry to recover the
# half-angle at every pixel, and a mismatch between the two would be caught by the mask agreement check.
rough = [float(v) for v in spec["roughness_values"]]
cols = int(spec["grid_cols"])
rows = int(math.ceil(len(rough) / cols))
pitch = 2.0
radius = pitch * float(spec["sphere_frac"]) / 2.0
segments = int(spec["sphere_segments"])
sphere_records = []
for slot, value in enumerate(rough):
    cx = ((slot % cols) - (cols - 1) / 2.0) * pitch
    cz = ((rows - 1) / 2.0 - (slot // cols)) * pitch
    path = f"/World/Sphere_{slot}"
    prim = mesh_sphere(path, (cx, 0.0, cz), float(radius), segments).GetPrim()
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(pure_specular(f"/World/Looks/Spec_{slot}", value))
    sphere_records.append({"path": path, "roughness": value, "center": [cx, 0.0, cz], "radius": float(radius),
                           "segments": segments})

# Camera on -y looking at the grid centre, framed on the grid extent by solving the required distance from the
# authored aperture, so the framing is a computed consequence of the camera parameters and not a tuned number.
focal, aperture = 50.0, 20.955
half_extent = max((cols * pitch) / 2.0, (rows * pitch) / 2.0)
sphere_eye = [0.0, -half_extent / math.tan(math.atan(aperture / (2.0 * focal))), 0.0]
sphere_cam = UsdGeom.Camera.Define(stage, "/World/SphereCam")
sphere_cam.CreateFocalLengthAttr(focal)
sphere_cam.CreateHorizontalApertureAttr(aperture)
sphere_cam.CreateVerticalApertureAttr(aperture)
sphere_cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10000.0))
UsdGeom.Xformable(sphere_cam.GetPrim()).AddTransformOp().Set(
    Gf.Matrix4d().SetLookAt(Gf.Vec3d(*sphere_eye), Gf.Vec3d(0, 0, 0), Gf.Vec3d(0, 0, 1)).GetInverse())

# The probe light is a disc of the smallest angular size this build reliably samples, so the rendered lobe is the
# microfacet distribution and not the distribution convolved with an appreciable source. The notebook proves that
# claim numerically against the narrowest lobe it fits. The direction is elevated off the camera axis so the
# specular peak lands inside the silhouette rather than on the limb, where the projected area of the sphere collapses.
elev = math.radians(float(spec["light_elev_deg"]))
sphere_light_dir = [0.0, -math.cos(elev), math.sin(elev)]  # unit vector from a surface point toward the light
spec_light = UsdLux.DistantLight.Define(stage, "/World/SpecLight")
spec_light.CreateAngleAttr(LIGHT_ANGLE)
spec_intensity = spec_light.CreateIntensityAttr(0.0)
UsdGeom.Xformable(spec_light.GetPrim()).AddTransformOp().Set(
    Gf.Matrix4d().SetLookAt(Gf.Vec3d(0, 0, 0), Gf.Vec3d(*[-c for c in sphere_light_dir]), Gf.Vec3d(0, 0, 1)).GetInverse())

# Convention plate, far below the spheres so no path connects the two groups. Each patch is a quad with UVs
# authored so +u runs along world +x and +v along world +z, bound to a solid-colour tangent-space normal texture
# read through the same scale and bias the authored materials use.
plate_y = 0.0
plate_z0 = -400.0
patch_records = []
for slot, patch in enumerate(spec["plate_patches"]):
    cx = (slot - (len(spec["plate_patches"]) - 1) / 2.0) * 2.4
    path = f"/World/Patch_{slot}"
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePointsAttr([Gf.Vec3f(cx - 1, plate_y, plate_z0 - 1), Gf.Vec3f(cx + 1, plate_y, plate_z0 - 1),
                           Gf.Vec3f(cx + 1, plate_y, plate_z0 + 1), Gf.Vec3f(cx - 1, plate_y, plate_z0 + 1)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    mesh.CreateNormalsAttr([Gf.Vec3f(0, -1, 0)] * 4)
    mesh.SetNormalsInterpolation("faceVarying")
    mesh.CreateExtentAttr([Gf.Vec3f(cx - 1, plate_y, plate_z0 - 1), Gf.Vec3f(cx + 1, plate_y, plate_z0 + 1)])
    UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
        [Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
    material = UsdShade.Material.Define(stage, f"/World/Looks/Patch_{slot}")
    shader = UsdShade.Shader.Define(stage, f"/World/Looks/Patch_{slot}/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*patch["diffuse"]))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0, 0, 0))
    reader = UsdShade.Shader.Define(stage, f"/World/Looks/Patch_{slot}/StReader")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    texture = UsdShade.Shader.Define(stage, f"/World/Looks/Patch_{slot}/NormalTex")
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(patch["normal_map"]))
    texture.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
    texture.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
    texture.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2.0, 2.0, 2.0, 1.0))
    texture.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1.0, -1.0, -1.0, 0.0))
    texture.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    texture.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    shader.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    patch_records.append({"path": path, "name": patch["name"], "center": [cx, plate_y, plate_z0]})

plate_span = len(spec["plate_patches"]) * 2.4 / 2.0
plate_cam = UsdGeom.Camera.Define(stage, "/World/PlateCam")
plate_cam.CreateFocalLengthAttr(focal)
plate_cam.CreateHorizontalApertureAttr(aperture)
plate_cam.CreateVerticalApertureAttr(aperture)
plate_cam.CreateClippingRangeAttr(Gf.Vec2f(0.01, 10000.0))
UsdGeom.Xformable(plate_cam.GetPrim()).AddTransformOp().Set(
    Gf.Matrix4d().SetLookAt(Gf.Vec3d(0, plate_y - plate_span / math.tan(math.atan(aperture / (2.0 * focal))), plate_z0),
                            Gf.Vec3d(0, plate_y, plate_z0), Gf.Vec3d(0, 0, 1)).GetInverse())

# One directional light per convention axis plus a uniform dome for the energy pass, all authored dark and each
# switched on alone. Directions are given in the record in the same frame the notebook reasons in.
plate_light_attrs = {}
for entry in spec["plate_lights"]:
    light = UsdLux.DistantLight.Define(stage, f"/World/PlateLight_{entry['name']}")
    light.CreateAngleAttr(LIGHT_ANGLE)
    plate_light_attrs[entry["name"]] = light.CreateIntensityAttr(0.0)
    UsdGeom.Xformable(light.GetPrim()).AddTransformOp().Set(
        Gf.Matrix4d().SetLookAt(Gf.Vec3d(0, 0, 0), Gf.Vec3d(*[-c for c in entry["dir"]]), Gf.Vec3d(0, 0, 1)).GetInverse())
dome = UsdLux.DomeLight.Define(stage, "/World/PlateDome")
dome_intensity = dome.CreateIntensityAttr(0.0)

for _ in range(int(spec["warmup_updates"])):
    sim.update()
sphere_rp = rep.create.render_product("/World/SphereCam", (int(spec["sphere_res"]), int(spec["sphere_res"])))
plate_rp = rep.create.render_product("/World/PlateCam", (int(spec["plate_res"]), int(spec["plate_res"])))
sphere_hdr = rep.AnnotatorRegistry.get_annotator("HdrColor")
sphere_hdr.attach([sphere_rp])
sphere_seg = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation")
sphere_seg.attach([sphere_rp])
plate_hdr = rep.AnnotatorRegistry.get_annotator("HdrColor")
plate_hdr.attach([plate_rp])
plate_seg = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation")
plate_seg.attach([plate_rp])

def step():
    """Advance one fully accumulated frame across both render products."""
    rep.orchestrator.step(rt_subframes=1, delta_time=0.0, wait_for_render=True)
    rep.orchestrator.wait_until_complete()

def masks_of(seg_annotator, paths):
    """Instance-id mask per prim path from a segmentation annotator, keyed by path."""
    data = seg_annotator.get_data()
    ids = np.asarray(data["data"])
    labels = {int(k): v for k, v in data.get("info", {}).get("idToLabels", {}).items() if str(k).isdigit()}
    out = {}
    for path in paths:
        matching = [i for i, labelled in labels.items() if labelled == path]
        assert matching, f"prim {path} carries no instance-id identity in the rendered frame; it would have no pixels to measure"
        out[path] = np.isin(ids, matching)
    return out

settle_log = []

def hdr_of(annotator, res, label):
    """Scene-linear colour from one render product, with the shape the product was created at asserted. The two
    products differ in resolution, so a crossed annotator would be caught here instead of silently fitting the
    wrong frame."""
    frame = np.asarray(annotator.get_data())
    shaped = frame.ndim == 3 and frame.shape[0] == res and frame.shape[1] == res
    assert shaped, f"the {label} annotator returned a {frame.shape} buffer where its render product is {res}x{res}; the annotator is not reading the product it was attached to"
    return frame[..., :3].astype(np.float32)

def settle_lit(annotator, res, label):
    """Step until the product carries light, then take one further accumulated frame and return that one.

    This build was measured to hand back an entirely empty buffer for the first frames after a lighting change or a
    render-setting change, and the number of empty frames depends on the sample count, so a fixed step count is not
    a readiness condition. Light in the frame is, because every pass here authors a light that must reach the camera.
    The step count it took is recorded, which is what turns a renderer quirk into a logged property of the run."""
    for taken in range(1, SETTLE_MAX_STEPS + 1):
        step()
        if float(hdr_of(annotator, res, label).max()) > FLOOR_MAX:
            step()
            settle_log.append({"pass": label, "steps_to_first_light": taken})
            return hdr_of(annotator, res, label), taken
    raise AssertionError(f"the {label} product stayed black for {SETTLE_MAX_STEPS} consecutive frames with its light at intensity {spec['probe_light_intensity']} and angle {LIGHT_ANGLE} deg; the renderer never delivered a frame for this pass to measure")

# Pass A, specular: only the sphere light is on, and the pass runs first so that the dark frame below is taken
# against a pipeline already proven to deliver frames rather than one that might merely be empty. The sample count
# is set per pass, so the lobe fit and the patch means each get the count their measurement needs.
rep.settings.set_render_pathtraced(samples_per_pixel=int(spec["sphere_spp"]))
spec_intensity.Set(float(spec["probe_light_intensity"]))
t0 = time.time()
sphere_frame, sphere_settle = settle_lit(sphere_hdr, int(spec["sphere_res"]), "sphere")
print(f"specular pass reached light after {sphere_settle} frame(s), peak radiance {float(sphere_frame.max()):.4g}", flush=True)
sphere_masks = masks_of(sphere_seg, [r["path"] for r in sphere_records])
sphere_buffer = os.path.join(spec["buffer_dir"], "reference_spheres_hdr.npy")
np.save(sphere_buffer, sphere_frame)
sphere_mask_buffer = os.path.join(spec["buffer_dir"], "reference_spheres_mask.npy")
np.save(sphere_mask_buffer, np.stack([sphere_masks[r["path"]] for r in sphere_records]))
for record, mask in zip(sphere_records, [sphere_masks[r["path"]] for r in sphere_records]):
    record["pixels"] = int(mask.sum())
print(f"specular pass: {sphere_frame.shape[1]}x{sphere_frame.shape[0]} frame in {time.time() - t0:.1f}s, "
      f"sphere pixel counts {[r['pixels'] for r in sphere_records]}, peak radiance {float(sphere_frame.max()):.4g}", flush=True)
spec_intensity.Set(0.0)

# Dark frame, taken now rather than first: the pipeline has just been shown to deliver a lit frame, so a black
# frame here means the probe authored all the light there is. Anything else is illumination it did not author, and
# a specular fit reads that straight into the lobe. The budget matches the settle budget, so a late arrival counts.
dark_peaks = {"sphere": 0.0, "plate": 0.0}
for _ in range(SETTLE_MAX_STEPS):
    step()
    dark_peaks["sphere"] = max(dark_peaks["sphere"], float(hdr_of(sphere_hdr, int(spec["sphere_res"]), "sphere").max()))
    dark_peaks["plate"] = max(dark_peaks["plate"], float(hdr_of(plate_hdr, int(spec["plate_res"]), "plate").max()))
print(f"dark frame over {SETTLE_MAX_STEPS} frame(s): peak radiance {dark_peaks['sphere']:.3g} on the sphere product and {dark_peaks['plate']:.3g} on the plate product", flush=True)
assert max(dark_peaks.values()) <= FLOOR_MAX, f"with every authored light at zero intensity the probe frames still carry up to {max(dark_peaks.values()):.4g} radiance against the {FLOOR_MAX:.1g} floor; something is lighting this stage that the probe did not author, and it would be fitted as part of the specular lobe"

# Pass B, normal-map convention: one directional light at a time, then the uniform dome for the energy check.
rep.settings.set_render_pathtraced(samples_per_pixel=int(spec["plate_spp"]))
plate_paths = [r["path"] for r in patch_records]
plate_rows = []
for entry in spec["plate_lights"]:
    plate_light_attrs[entry["name"]].Set(float(spec["probe_light_intensity"]))
    frame, settled = settle_lit(plate_hdr, int(spec["plate_res"]), f"plate/{entry['name']}")
    masks = masks_of(plate_seg, plate_paths)
    for record in patch_records:
        patch = frame[masks[record["path"]]]
        plate_rows.append({"light": entry["name"], "light_dir": entry["dir"], "patch": record["name"],
                           "radiance": float(patch.mean(axis=0).mean()), "radiance_std": float(patch.mean(axis=1).std()),
                           "pixels": int(masks[record["path"]].sum())})
    plate_light_attrs[entry["name"]].Set(0.0)
    print(f"convention pass {entry['name']} after {settled} frame(s): " + ", ".join(f"{r['patch']}={r['radiance']:.5g}" for r in plate_rows if r["light"] == entry["name"]), flush=True)

dome_intensity.Set(float(spec["dome_intensity"]))
frame, dome_settled = settle_lit(plate_hdr, int(spec["plate_res"]), "plate/dome")
masks = masks_of(plate_seg, plate_paths)
for record in patch_records:
    patch = frame[masks[record["path"]]]
    plate_rows.append({"light": "dome", "light_dir": None, "patch": record["name"],
                       "radiance": float(patch.mean(axis=0).mean()), "radiance_std": float(patch.mean(axis=1).std()),
                       "pixels": int(masks[record["path"]].sum())})
dome_intensity.Set(0.0)
print(f"dome pass after {dome_settled} frame(s): " + ", ".join(f"{r['patch']}={r['radiance']:.5g}" for r in plate_rows if r["light"] == "dome"), flush=True)

record = {
    "spheres": sphere_records, "sphere_buffer": sphere_buffer, "sphere_mask_buffer": sphere_mask_buffer,
    "sphere_camera": {"eye": sphere_eye, "target": [0.0, 0.0, 0.0], "up": [0.0, 0.0, 1.0],
                      "focal_mm": focal, "horizontal_aperture_mm": aperture, "vertical_aperture_mm": aperture,
                      "res": int(spec["sphere_res"]), "projection": "perspective"},
    "sphere_light_dir": sphere_light_dir, "sphere_light_angle_deg": LIGHT_ANGLE, "dark_frame_peak": dark_peaks,
    "settle": {"max_steps": SETTLE_MAX_STEPS, "passes": settle_log},
    "probe_light_intensity": float(spec["probe_light_intensity"]), "spp": int(spec["sphere_spp"]),
    "plate_samples": plate_rows, "plate_patches": patch_records,
    "buffer": "HdrColor, scene-linear, float32",
    "fresnel_note": "the reference spheres author specularColor 1, so the Schlick term is unity at every angle and the fitted lobe carries no Fresnel unknown",
}
tmp = spec["record_path"] + ".tmp"
with open(tmp, "w") as f:
    json.dump(record, f, indent=2)
os.replace(tmp, spec["record_path"])
print(f"BRDF probe done: {len(sphere_records)} reference sphere(s), {len(plate_rows)} plate measurement(s), record {spec['record_path']}", flush=True)
sim.close()
\'\'\'
BRDF_PROBE_PATH = DIR_SRC / "brdf_probe.py"
write_container_script(BRDF_PROBE_PATH, BRDF_PROBE, "7.1.6 BRDF calibration", "in-container reference-sphere specular response and normal-map convention probe")
print(f"BRDF probe written to {BRDF_PROBE_PATH} ({BRDF_PROBE_PATH.stat().st_size} bytes); it will render {SPECULAR_PROBE_POINTS} reference sphere(s) at {SPECULAR_PROBE_RES}px and {SPECULAR_PROBE_SPP} spp plus the convention plate at {NORMAL_PROBE_RES}px")
'''

# --------------------------------------------------------- D. probe run + host-side lobe fit
BRDF_FIT_CODE = '''\
%%step_checkpoint brdf_calibration first
# Author the probe's normal-map textures, run the probe, and fit what came back. The convention textures are
# written here rather than in the container so the exact bytes the renderer read are registered artifacts.
mlflow_task_start("G1-01-brdf")
_tilt = math.radians(NORMAL_PROBE_TILT_DEG)
_probe_tex_dir = DIR_MATERIALS / "probe"
_probe_tex_dir.mkdir(parents=True, exist_ok=True)

def write_normal_patch(name, normal):
    """Write a small solid-colour tangent-space normal texture in the standard [0,1] encoding and register it."""
    unit = np.asarray(normal, dtype=np.float64) / np.linalg.norm(normal)
    encoded = np.tile(((unit + 1.0) / 2.0).astype(np.float32), (16, 16, 1))
    path = _probe_tex_dir / f"normal_{name}.png"
    buf = oiio.ImageBuf(oiio.ImageSpec(16, 16, 3, oiio.FLOAT))
    buf.set_pixels(oiio.ROI(0, 16, 0, 16), np.ascontiguousarray(encoded))
    assert buf.write(str(path)), f"cannot write the probe normal texture {path}: {buf.geterror()}"
    record_artifact(path, producer="7.1.6 BRDF calibration", note=f"probe normal texture encoding tangent-space normal {tuple(round(float(v), 4) for v in unit)}")
    return path, [float(v) for v in unit]

# Five patches of known tangent-space tilt plus a sinusoidal patch for the energy pass. The tilts are expressed in
# tangent space exactly as a normal map must be: the probe measures which world direction each of them turns out
# to face, which is the whole question.
_patch_normals = {
    "flat": (0.0, 0.0, 1.0),
    "tilt_pos_u": (math.sin(_tilt), 0.0, math.cos(_tilt)),
    "tilt_neg_u": (-math.sin(_tilt), 0.0, math.cos(_tilt)),
    "tilt_pos_v": (0.0, math.sin(_tilt), math.cos(_tilt)),
    "tilt_neg_v": (0.0, -math.sin(_tilt), math.cos(_tilt)),
}
_plate_patches = []
_patch_tangent_normals = {}
for name, normal in _patch_normals.items():
    path, unit = write_normal_patch(name, normal)
    _patch_tangent_normals[name] = unit
    _plate_patches.append({"name": name, "normal_map": str(path), "diffuse": [0.5, 0.5, 0.5]})

# The energy patch is a sinusoidal height field converted the same way the recovered bump maps are, so the pass
# measures the conversion path and not just a hand-written normal: equal areas of every slope, mean normal exactly
# along the geometric normal, and a peak slope set by knob.
_sine_res = 256
_u = np.arange(_sine_res, dtype=np.float64) / _sine_res * 2.0 * math.pi
_slope_u = NORMAL_PROBE_SINE_SLOPE * np.cos(_u)[None, :] * np.ones((_sine_res, 1))
_sine_nx, _sine_ny, _sine_nz = -_slope_u, np.zeros_like(_slope_u), np.ones_like(_slope_u)
_sine_norm = np.sqrt(_sine_nx ** 2 + _sine_ny ** 2 + _sine_nz ** 2)
_sine_encoded = np.stack([(_sine_nx / _sine_norm + 1) / 2, (_sine_ny / _sine_norm + 1) / 2, (_sine_nz / _sine_norm + 1) / 2], axis=2).astype(np.float32)
_sine_path = _probe_tex_dir / "normal_sine.png"
_sine_buf = oiio.ImageBuf(oiio.ImageSpec(_sine_res, _sine_res, 3, oiio.FLOAT))
_sine_buf.set_pixels(oiio.ROI(0, _sine_res, 0, _sine_res), np.ascontiguousarray(_sine_encoded))
assert _sine_buf.write(str(_sine_path)), f"cannot write the probe sine normal texture: {_sine_buf.geterror()}"
record_artifact(_sine_path, producer="7.1.6 BRDF calibration", note=f"sinusoidal tangent-space normal texture at peak slope {NORMAL_PROBE_SINE_SLOPE}, the energy-conservation reference")
_plate_patches.append({"name": "sine", "normal_map": str(_sine_path), "diffuse": [0.5, 0.5, 0.5]})

# Convention lights, in the world frame the plate lives in: the plate faces -y, its authored +u runs along world
# +x and its authored +v along world +z, so a light from +x and a light from +z separate the two tangent axes and
# their negatives separate the signs. Every direction is elevated off the plate normal by the same angle, so the
# four measurements differ in direction alone.
_pe = math.radians(NORMAL_PROBE_LIGHT_ELEV_DEG)
_plate_lights = [
    {"name": "world_pos_x", "dir": [math.sin(_pe), -math.cos(_pe), 0.0]},
    {"name": "world_neg_x", "dir": [-math.sin(_pe), -math.cos(_pe), 0.0]},
    {"name": "world_pos_z", "dir": [0.0, -math.cos(_pe), math.sin(_pe)]},
    {"name": "world_neg_z", "dir": [0.0, -math.cos(_pe), -math.sin(_pe)]},
]
# The probed roughness range is placed around the GGX widths the recorded eccentricities actually need, widened by
# the margin knob, and converted to a nominal roughness through the square law UsdPreviewSurface specifies. That
# law is the thing being measured, so it is used here only to choose where to put the spheres; the response the fit
# reads back is whatever the renderer produced, and the fit checks the law separately.
_alpha_needed = sorted(GGX_ALPHA_FOR_ECCENTRICITY.values())
_alpha_lo = _alpha_needed[0] / SPECULAR_PROBE_ALPHA_MARGIN
_alpha_hi = min(_alpha_needed[-1] * SPECULAR_PROBE_ALPHA_MARGIN, 1.0)
assert _alpha_hi > _alpha_lo, f"the recorded eccentricities need GGX widths from {_alpha_needed[0]:.4f} to {_alpha_needed[-1]:.4f}, which leaves no probeable range after the {SPECULAR_PROBE_ALPHA_MARGIN} margin is applied"
SPECULAR_PROBE_ROUGHNESS = [round(float(v), 4) for v in np.sqrt(np.geomspace(_alpha_lo, _alpha_hi, SPECULAR_PROBE_POINTS))]
note(f"reference-sphere roughness values derived from the matched widths, not chosen: GGX alpha {_alpha_lo:.4f} to {_alpha_hi:.4f} brackets the {len(_alpha_needed)} width(s) the recorded eccentricities need ({_alpha_needed[0]:.4f} to {_alpha_needed[-1]:.4f}) at margin {SPECULAR_PROBE_ALPHA_MARGIN}, giving authored roughness {SPECULAR_PROBE_ROUGHNESS[0]:.3f} to {SPECULAR_PROBE_ROUGHNESS[-1]:.3f}")
_brdf_buffer_dir = DIR_CAPTURE / "brdf_probe"
_brdf_spec = {
    "roughness_values": list(SPECULAR_PROBE_ROUGHNESS), "sphere_res": SPECULAR_PROBE_RES, "sphere_spp": SPECULAR_PROBE_SPP,
    "light_elev_deg": SPECULAR_PROBE_LIGHT_ELEV_DEG, "sphere_frac": SPECULAR_PROBE_SPHERE_FRAC,
    "grid_cols": int(math.ceil(math.sqrt(len(SPECULAR_PROBE_ROUGHNESS)))),
    "plate_patches": _plate_patches, "plate_res": NORMAL_PROBE_RES, "plate_spp": NORMAL_PROBE_SPP,
    "plate_light_elev_deg": NORMAL_PROBE_LIGHT_ELEV_DEG, "plate_lights": _plate_lights,
    "dome_intensity": 1000.0, "probe_light_intensity": 1000.0,
    "light_angle_deg": PROBE_LIGHT_ANGLE_DEG, "floor_max": PROBE_FLOOR_MAX, "settle_max_steps": PROBE_SETTLE_MAX_STEPS,
    "sphere_segments": SPECULAR_PROBE_SPHERE_SEGMENTS,
    "render_mode": RENDER_PT_MODE, "warmup_updates": CAPTURE_WARMUP_UPDATES, "seed": GLOBAL_SEED,
    "record_path": str(DIR_CAPTURE / "brdf_probe_raw.json"), "buffer_dir": str(_brdf_buffer_dir),
}
_brdf_spec_path = DIR_CAPTURE / "brdf_probe_spec.json"
atomic_write_text(_brdf_spec_path, json.dumps(_brdf_spec, indent=2))
_brdf_env = dict(os.environ)
_brdf_env["BRDF_SPEC"] = str(_brdf_spec_path)
_brdf_cmd = gpu_step_cmd(0, PROBE_CPUS, PROBE_MEM, SPECULAR_PROBE_TIME_LIMIT,
                         "/data:/data,/usr/share/nvidia/nvoptix.bin:/usr/share/nvidia/nvoptix.bin",
                         "BRDF_SPEC,ACCEPT_EULA=Y,PRIVACY_CONSENT=Y",
                         f'/isaac-sim/python.sh "{BRDF_PROBE_PATH}"', container_image=CAPTURE_CONTAINER)
note(f"BRDF calibration probe: one contained Kit launch rendering {len(SPECULAR_PROBE_ROUGHNESS)} reference spheres at {SPECULAR_PROBE_SPP} spp and {len(_plate_patches)} convention patches under {len(_plate_lights) + 1} lighting passes")
_t_brdf = time.time()
_brdf_code, _brdf_lines, _brdf_timeout = run_streamed(_brdf_cmd, RENDER_MAX_WALL_S, env=_brdf_env,
                                                      on_line=lambda line: logger.info(f"brdf-probe: {line[:200]}"), label="brdf_calibration")
assert not _brdf_timeout and _brdf_code == 0, f"the BRDF calibration probe failed (exit {_brdf_code}, timeout {_brdf_timeout}); last output:\\n" + "\\n".join(_brdf_lines[-25:])
brdf_raw = json.loads((DIR_CAPTURE / "brdf_probe_raw.json").read_text())
for _name in ("reference_spheres_hdr.npy", "reference_spheres_mask.npy"):
    record_artifact(_brdf_buffer_dir / _name, producer="7.1.6 BRDF calibration", sources=[BRDF_PROBE_PATH, _brdf_spec_path], note="raw scene-linear probe buffer, the primary evidence the specular fit is computed from")
print(f"BRDF probe finished in {time.time() - _t_brdf:.1f}s: {len(brdf_raw['spheres'])} reference sphere(s), {len(brdf_raw['plate_samples'])} plate measurement(s)")
'''

BRDF_LOBE_FIT_CODE = '''\
# Fit the rendered lobes. The per-pixel shading geometry is reconstructed analytically from the camera and sphere
# geometry the probe recorded, checked against the renderer's own instance-id mask before it is trusted, and then
# the GGX width each authored roughness actually produced is fitted against the microfacet model.
_cam = brdf_raw["sphere_camera"]
_res = int(_cam["res"])
_eye = cp.asarray(_cam["eye"], dtype=cp.float64)
_fwd = cp.asarray(_cam["target"], dtype=cp.float64) - _eye
_fwd /= cp.linalg.norm(_fwd)
_right = cp.cross(_fwd, cp.asarray(_cam["up"], dtype=cp.float64))
_right /= cp.linalg.norm(_right)
_up = cp.cross(_right, _fwd)
_px = (cp.arange(_res, dtype=cp.float64) + 0.5) / _res * 2.0 - 1.0
_ndc_x, _ndc_y = cp.meshgrid(_px, -_px)
_dirs = (_right.reshape(1, 1, 3) * (_ndc_x * _cam["horizontal_aperture_mm"] / 2.0)[..., None]
         + _up.reshape(1, 1, 3) * (_ndc_y * _cam["vertical_aperture_mm"] / 2.0)[..., None]
         + _fwd.reshape(1, 1, 3) * _cam["focal_mm"])
_dirs /= cp.linalg.norm(_dirs, axis=2, keepdims=True)
_light = cp.asarray(brdf_raw["sphere_light_dir"], dtype=cp.float64)
_light /= cp.linalg.norm(_light)
# The container gated its own dark frame; the same bound is re-asserted here from the record, so the released
# artifact carries the evidence rather than only the run log.
assert max(brdf_raw["dark_frame_peak"].values()) <= PROBE_FLOOR_MAX, f"the probe record reports a dark-frame peak of {max(brdf_raw['dark_frame_peak'].values()):.4g} against the {PROBE_FLOOR_MAX:.1g} floor; the frames the fit is about to read carry illumination the probe did not author"
_frame = cp.asarray(np.load(brdf_raw["sphere_buffer"]), dtype=cp.float64)
_rendered_masks = cp.asarray(np.load(brdf_raw["sphere_mask_buffer"]))
_radiance = _frame.mean(axis=2)

def sphere_geometry(center, radius):
    """Analytic ray-sphere intersection over the whole frame, returning the hit mask and the shading geometry."""
    oc = _eye - cp.asarray(center, dtype=cp.float64).reshape(1, 1, 3)
    b = (_dirs * oc).sum(axis=2)
    c = (oc * oc).sum(axis=2) - radius * radius
    disc = b * b - c
    hit = disc > 0.0
    t = -b - cp.sqrt(cp.where(hit, disc, 0.0))
    hit &= t > 0.0
    point = _eye.reshape(1, 1, 3) + _dirs * t[..., None]
    normal = (point - cp.asarray(center, dtype=cp.float64).reshape(1, 1, 3)) / radius
    view = -_dirs
    half = view + _light.reshape(1, 1, 3)
    half /= cp.clip(cp.linalg.norm(half, axis=2, keepdims=True), 1e-12, None)
    return (hit, cp.clip((normal * half).sum(axis=2), -1.0, 1.0),
            (normal * view).sum(axis=2), (normal * _light.reshape(1, 1, 3)).sum(axis=2))

def half_angle_per_pixel(theta_map, hit):
    """Median rate of change of the half-angle across one pixel, over the pixels nearest the specular peak. This is
    the scale that says whether a lobe is resolved by the frame at all: a lobe narrower than one pixel is being
    point-sampled by this host model where the renderer integrated it over the pixel footprint, and the fit would
    then be measuring the sampling."""
    d_row = cp.abs(cp.diff(theta_map, axis=0, append=theta_map[-1:, :]))
    d_col = cp.abs(cp.diff(theta_map, axis=1, append=theta_map[:, -1:]))
    grad = cp.sqrt(d_row ** 2 + d_col ** 2)
    near = hit & (theta_map <= cp.quantile(theta_map[hit], 0.05))
    return float(cp.median(grad[near])) if int(near.sum()) > 0 else float("inf")

def smith_g2(alpha, nv, nl):
    """Height-correlated Smith masking-shadowing for GGX, the pairing UsdPreviewSurface's specular lobe implies."""
    a2 = alpha * alpha
    lam_v = (-1.0 + cp.sqrt(1.0 + a2 * (1.0 - nv * nv) / cp.clip(nv * nv, 1e-12, None))) / 2.0
    lam_l = (-1.0 + cp.sqrt(1.0 + a2 * (1.0 - nl * nl) / cp.clip(nl * nl, 1e-12, None))) / 2.0
    return 1.0 / (1.0 + lam_v + lam_l)

_alpha_candidates = cp.logspace(math.log10(NDF_MATCH_ALPHA_MIN), math.log10(NDF_MATCH_ALPHA_MAX), NDF_MATCH_ALPHA_STEPS, dtype=cp.float64)
specular_rows = []
for slot, sphere in enumerate(brdf_raw["spheres"]):
    hit, cos_h, nv, nl = sphere_geometry(sphere["center"], sphere["radius"])
    rendered = _rendered_masks[slot]
    # The whole per-pixel half-angle reconstruction rests on the host reproducing the renderer's projection. The
    # two masks are compared before any fit runs, so a camera convention mismatch is a hard failure here instead
    # of a plausible-looking roughness later.
    inter = float((hit & rendered).sum())
    union = float((hit | rendered).sum())
    iou = inter / max(union, 1.0)
    lit = hit & rendered & (nv > 0.05) & (nl > 0.05)
    pixels = int(lit.sum())
    assert iou >= SPECULAR_FIT_MASK_IOU_MIN, f"reference sphere {sphere['path']} at roughness {sphere['roughness']}: the analytically predicted silhouette and the rendered instance mask agree to only {iou:.4f} against the {SPECULAR_FIT_MASK_IOU_MIN:.2f} bar, so the host-side camera reconstruction does not match the renderer's projection and every per-pixel half-angle derived from it would be wrong"
    assert pixels >= SPECULAR_FIT_MIN_PIXELS, f"reference sphere {sphere['path']} contributes only {pixels} usable pixel(s) against the {SPECULAR_FIT_MIN_PIXELS} floor; raise SPECULAR_PROBE_RES or SPECULAR_PROBE_SPHERE_FRAC"
    measured = _radiance[lit]
    cos_h_lit, nv_lit, nl_lit = cos_h[lit], nv[lit], nl[lit]
    theta_h = cp.arccos(cp.clip(cos_h_lit, -1.0, 1.0))
    best = (None, math.inf, math.nan)
    for alpha in [float(a) for a in _alpha_candidates]:
        a2 = alpha * alpha
        ndf = a2 / (math.pi * (cos_h_lit ** 2 * (a2 - 1.0) + 1.0) ** 2)
        model = ndf * smith_g2(alpha, nv_lit, nl_lit) / (4.0 * nv_lit)
        scale = float((model * measured).sum() / cp.clip((model * model).sum(), 1e-300, None))
        resid = float(cp.sqrt(((model * scale - measured) ** 2).sum() / cp.clip((measured ** 2).sum(), 1e-300, None)))
        if resid < best[1]:
            best = (alpha, resid, scale)
    fitted_alpha, fit_residual, fit_scale = best
    # Model-free companion: the half-angle at which the measured lobe falls to half its peak, binned so a single
    # bright sample cannot set it. This is the number a reader can check against the figure by eye.
    _bins = cp.linspace(0.0, float(theta_h.max()), 128)
    _idx = cp.clip(cp.digitize(theta_h, _bins) - 1, 0, 126)
    _sum = cp.bincount(_idx, weights=measured * 4.0 * nv_lit, minlength=127)
    _cnt = cp.bincount(_idx, minlength=127)
    _profile = cp.where(_cnt > 0, _sum / cp.clip(_cnt, 1, None), 0.0)
    _peak = float(_profile[:8].max())
    _below = cp.nonzero(_profile <= _peak / 2.0)[0]
    measured_hwhm = float(_bins[int(_below[0])]) if _below.size else float(_bins[-1])
    # Is this lobe resolved by the frame? The fitted width is converted to pixels through the measured half-angle
    # gradient near the peak, and a lobe thinner than the bar is a failure rather than a confident wrong number.
    fitted_hwhm = hwhm_of(ggx_ndf(fitted_alpha))
    theta_full = cp.arccos(cp.clip(cos_h, -1.0, 1.0))
    rad_per_px = half_angle_per_pixel(theta_full, hit & rendered)
    hwhm_px = fitted_hwhm / max(rad_per_px, 1e-12)
    assert hwhm_px >= SPECULAR_FIT_MIN_HWHM_PX, f"reference sphere {sphere['path']} at roughness {sphere['roughness']}: its fitted lobe spans only {hwhm_px:.2f} px at half maximum against the {SPECULAR_FIT_MIN_HWHM_PX:.1f} px bar, so the frame does not resolve it and the fitted width would describe the pixel grid rather than the material; raise SPECULAR_PROBE_RES or narrow the probed range"
    specular_rows.append({"roughness": float(sphere["roughness"]), "fitted_ggx_alpha": fitted_alpha,
                          "fit_residual": fit_residual, "fit_scale": fit_scale, "measured_hwhm_deg": math.degrees(measured_hwhm),
                          "fitted_hwhm_deg": math.degrees(fitted_hwhm), "hwhm_px": hwhm_px,
                          "mask_iou": iou, "pixels": pixels, "peak_radiance": float(measured.max())})
    print(f"  reference sphere roughness {sphere['roughness']:.3f}: fitted GGX alpha {fitted_alpha:.4f} (roughness squared {sphere['roughness'] ** 2:.4f}), residual {fit_residual:.3f}, lobe half-width {math.degrees(fitted_hwhm):.2f} deg fitted against {math.degrees(measured_hwhm):.2f} deg read off the profile, spanning {hwhm_px:.1f} px, silhouette agreement {iou:.4f} over {pixels} px")

specular_response_df = cudf.DataFrame(specular_rows)
worst_fit_residual = float(specular_response_df["fit_residual"].max())
assert worst_fit_residual <= SPECULAR_FIT_RESIDUAL_MAX, f"the worst rendered-lobe fit leaves a normalised RMS residual of {worst_fit_residual:.3f} against the {SPECULAR_FIT_RESIDUAL_MAX:.2f} bar; the microfacet model does not describe what this renderer drew, so a roughness derived by inverting it would not mean what it claims"

# The fit models the source as a delta. The probe light is a small disc instead, because a zero-angle distant light
# is not reliably sampled on this build, so the approximation is bounded here against the narrowest lobe fitted.
PROBE_LIGHT_HALF_ANGLE_RAD = math.radians(float(brdf_raw["sphere_light_angle_deg"])) / 2.0
_narrowest_alpha = float(specular_response_df["fitted_ggx_alpha"].min())
SPECULAR_LIGHT_ANGLE_FRAC = PROBE_LIGHT_HALF_ANGLE_RAD / max(_narrowest_alpha, 1e-12)
assert SPECULAR_LIGHT_ANGLE_FRAC <= SPECULAR_FIT_LIGHT_ANGLE_FRAC_MAX, f"the probe light's half-angle of {PROBE_LIGHT_HALF_ANGLE_RAD:.2e} rad is {SPECULAR_LIGHT_ANGLE_FRAC:.3f} of the narrowest fitted GGX width {_narrowest_alpha:.4f}, above the {SPECULAR_FIT_LIGHT_ANGLE_FRAC_MAX:.3f} bar; at that ratio the source disc is convolved into the lobe the fit reads as the material, and the fitted width would be too wide"

# The same bound for the geometry. A facet spanning angle d carries an interpolated shading normal whose worst
# departure from the exact surface normal is of order d squared over eight, and any such spread adds to the lobe
# the fit reads as the material. This is where the reference sphere's tessellation is proven fine enough to be
# invisible to the narrowest width fitted, rather than left as an assumption about an implicit surface.
_facet_rad = 2.0 * math.pi / float(brdf_raw["spheres"][0]["segments"])
SPECULAR_FACET_NORMAL_ERROR_RAD = _facet_rad ** 2 / 8.0
SPECULAR_FACET_FRAC = SPECULAR_FACET_NORMAL_ERROR_RAD / max(_narrowest_alpha, 1e-12)
assert SPECULAR_FACET_FRAC <= SPECULAR_PROBE_FACET_FRAC_MAX, f"each reference sphere facet spans {math.degrees(_facet_rad):.3f} deg, leaving up to {SPECULAR_FACET_NORMAL_ERROR_RAD:.2e} rad of shading-normal error, which is {SPECULAR_FACET_FRAC:.3f} of the narrowest fitted GGX width {_narrowest_alpha:.4f} against the {SPECULAR_PROBE_FACET_FRAC_MAX:.3f} bar; the sphere is contributing a lobe of its own, so raise SPECULAR_PROBE_SPHERE_SEGMENTS"

# UsdPreviewSurface specifies its specular lobe on alpha = roughness squared. Whether this build honours that is
# measured here rather than assumed, by regressing the fitted widths on that square through the origin.
_r = specular_response_df["roughness"].to_cupy()
_a = specular_response_df["fitted_ggx_alpha"].to_cupy()
_slope = float((_r ** 2 * _a).sum() / (_r ** 2 * _r ** 2).sum())
_ss_res = float(((_a - _slope * _r ** 2) ** 2).sum())
_ss_tot = float(((_a - _a.mean()) ** 2).sum())
SPECULAR_RESPONSE_SLOPE = _slope
SPECULAR_RESPONSE_R2 = 1.0 - _ss_res / max(_ss_tot, 1e-300)
assert SPECULAR_RESPONSE_R2 >= SPECULAR_RESPONSE_R2_MIN, f"the fitted GGX widths follow the square of the authored roughness to only R2 {SPECULAR_RESPONSE_R2:.4f} against the {SPECULAR_RESPONSE_R2_MIN:.3f} bar; this renderer build does not carry the UsdPreviewSurface roughness convention, and the inversion below would be built on the wrong curve"

# Invert the measured response to get the roughness each recorded eccentricity needs. The inversion is an
# interpolation inside the probed range, never an extrapolation outside it, so the mapping stays measured.
_probe_alpha = sorted(zip([float(v) for v in specular_response_df["fitted_ggx_alpha"].to_arrow().to_pylist()],
                          [float(v) for v in specular_response_df["roughness"].to_arrow().to_pylist()]))
_alpha_axis = np.asarray([a for a, _ in _probe_alpha])
_rough_axis = np.asarray([r for _, r in _probe_alpha])

def roughness_for_alpha(alpha_target):
    """UsdPreviewSurface roughness whose measured lobe width is alpha_target, by interpolating the probed response."""
    assert _alpha_axis[0] <= alpha_target <= _alpha_axis[-1], f"target GGX width {alpha_target:.4f} lies outside the probed range {_alpha_axis[0]:.4f} to {_alpha_axis[-1]:.4f}; widen SPECULAR_PROBE_ROUGHNESS rather than extrapolating a response that was never measured"
    return float(np.interp(alpha_target, _alpha_axis, _rough_axis))

BLINN_ROUGHNESS_FOR_ECCENTRICITY = {ecc: roughness_for_alpha(alpha) for ecc, alpha in GGX_ALPHA_FOR_ECCENTRICITY.items()}

def blinn_roughness(eccentricity):
    """UsdPreviewSurface roughness for one recorded Maya Blinn eccentricity, through the calibrated mapping."""
    key = round(float(eccentricity), 9)
    assert key in BLINN_ROUGHNESS_FOR_ECCENTRICITY, f"eccentricity {eccentricity} was not in the recovered set the calibration covered; the mapping is built from the record and cannot be asked for a value the record does not contain"
    return BLINN_ROUGHNESS_FOR_ECCENTRICITY[key]

for row in ndf_rows:
    row["calibrated_roughness"] = BLINN_ROUGHNESS_FOR_ECCENTRICITY[row["eccentricity"]]
    row["identity_roughness"] = row["eccentricity"]
ndf_match_df = cudf.DataFrame(ndf_rows)
roughness_calibration = {
    "model": BLINN_ECC_MODEL,
    "lobe_match": {"theta_samples": NDF_MATCH_THETA_SAMPLES, "alpha_steps": NDF_MATCH_ALPHA_STEPS,
                   "worst_residual": worst_lobe_residual, "residual_bar": NDF_MATCH_RESIDUAL_MAX, "rows": ndf_rows},
    "renderer_response": {"probe": str(BRDF_PROBE_PATH), "spp": SPECULAR_PROBE_SPP, "res": SPECULAR_PROBE_RES,
                          "probed_roughness": list(SPECULAR_PROBE_ROUGHNESS), "alpha_margin": SPECULAR_PROBE_ALPHA_MARGIN,
                          "light_angle_deg": brdf_raw["sphere_light_angle_deg"], "dark_frame_peak": brdf_raw["dark_frame_peak"],
                          "light_half_angle_over_narrowest_alpha": SPECULAR_LIGHT_ANGLE_FRAC,
                          "light_angle_frac_bar": SPECULAR_FIT_LIGHT_ANGLE_FRAC_MAX,
                          "sphere_segments": SPECULAR_PROBE_SPHERE_SEGMENTS,
                          "facet_normal_error_rad": SPECULAR_FACET_NORMAL_ERROR_RAD,
                          "facet_error_over_narrowest_alpha": SPECULAR_FACET_FRAC,
                          "facet_frac_bar": SPECULAR_PROBE_FACET_FRAC_MAX, "rows": specular_rows,
                          "alpha_vs_roughness_squared_slope": SPECULAR_RESPONSE_SLOPE, "r2": SPECULAR_RESPONSE_R2,
                          "worst_fit_residual": worst_fit_residual, "fit_residual_bar": SPECULAR_FIT_RESIDUAL_MAX},
    "mapping": {str(k): v for k, v in BLINN_ROUGHNESS_FOR_ECCENTRICITY.items()},
    "retired": "the identity multiply BLINN_ECC_TO_ROUGHNESS, which wrote the recorded eccentricity into roughness unchanged",
}
atomic_write_text(DIR_REPORTS / "roughness_calibration.json", json.dumps(roughness_calibration, indent=2, default=str),
                  producer="7.1.6 BRDF calibration", sources=[SHADING_NETWORK_JSON, BRDF_PROBE_PATH])
step_done("brdf_calibration", eccentricities=len(BLINN_ROUGHNESS_FOR_ECCENTRICITY), worst_lobe_residual=round(worst_lobe_residual, 4), response_r2=round(SPECULAR_RESPONSE_R2, 5))
print(f"renderer specular response measured over {len(specular_rows)} reference sphere(s): fitted GGX width tracks the square of the authored roughness with slope {SPECULAR_RESPONSE_SLOPE:.4f} and R2 {SPECULAR_RESPONSE_R2:.5f}, worst lobe-fit residual {worst_fit_residual:.3f}")
print("calibrated eccentricity-to-roughness mapping (superseding the identity multiply): " + ", ".join(f"{k:.4f}->{v:.4f}" for k, v in sorted(BLINN_ROUGHNESS_FOR_ECCENTRICITY.items())))
display(specular_response_df)
'''

BRDF_FIG_CODE = '''\
# Figure: the two calibration legs and the measured response, so the conversion can be checked rather than taken.
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.6))
_ax = axes[0]
_theta_deg = np.degrees(cp.asnumpy(_theta))
for ecc in sorted(GGX_ALPHA_FOR_ECCENTRICITY)[:4]:
    _b = cp.asnumpy(beckmann_ndf(ecc))
    _g = cp.asnumpy(ggx_ndf(GGX_ALPHA_FOR_ECCENTRICITY[ecc])).ravel()
    line, = _ax.semilogy(_theta_deg, _b / _b[0], lw=1.6, label=f"Blinn ecc {ecc:.3f}")
    _ax.semilogy(_theta_deg, _g / _g[0], lw=1.1, ls="--", color=line.get_color())
_ax.set(xlim=(0, 30), ylim=(1e-3, 1.4), xlabel="half-angle (deg)", ylabel="lobe, peak-normalised",
        title="leg 1: Blinn (solid) matched by GGX (dashed)")
_ax.legend(fontsize=7, frameon=False)
_ax.grid(alpha=0.3, which="both")

_ax = axes[1]
_rr = np.asarray([r["roughness"] for r in specular_rows])
_aa = np.asarray([r["fitted_ggx_alpha"] for r in specular_rows])
_ax.plot(_rr ** 2, _aa, "o", ms=6, color="#76b900", label="fitted from the rendered lobe")
_grid = np.linspace(0.0, float((_rr ** 2).max()) * 1.05, 64)
_ax.plot(_grid, SPECULAR_RESPONSE_SLOPE * _grid, "-", lw=1.4, color="#333333", label=f"slope {SPECULAR_RESPONSE_SLOPE:.3f}, R2 {SPECULAR_RESPONSE_R2:.4f}")
_ax.plot(_grid, _grid, ":", lw=1.2, color="#999999", label="UsdPreviewSurface square law")
_ax.set(xlabel="authored roughness squared", ylabel="fitted GGX width", title="leg 2: measured renderer response")
_ax.legend(fontsize=7, frameon=False)
_ax.grid(alpha=0.3)

_ax = axes[2]
_eccs = np.asarray(sorted(BLINN_ROUGHNESS_FOR_ECCENTRICITY))
_ax.plot(_eccs, [BLINN_ROUGHNESS_FOR_ECCENTRICITY[e] for e in _eccs], "o-", lw=1.6, color="#76b900", label="calibrated")
_ax.plot(_eccs, _eccs, "s--", lw=1.2, color="#c04040", label="retired identity multiply")
for ecc in _eccs:
    _ax.annotate(f"{sum(1 for r in ndf_rows if r['eccentricity'] == ecc and True) and [r['materials'] for r in ndf_rows if r['eccentricity'] == ecc][0]} mat",
                 (ecc, BLINN_ROUGHNESS_FOR_ECCENTRICITY[ecc]), fontsize=6, xytext=(3, -9), textcoords="offset points")
_ax.set(xlabel="recorded Maya Blinn eccentricity", ylabel="authored UsdPreviewSurface roughness",
        title="conversion: recorded to authored")
_ax.legend(fontsize=7, frameon=False)
_ax.grid(alpha=0.3)
fig.suptitle("Blinn eccentricity to microfacet roughness: analytic lobe match, measured renderer response, resulting conversion", y=1.03)
fig.tight_layout()
save_fig(fig, "roughness_calibration.png", data=roughness_calibration, sources=[BRDF_PROBE_PATH, SHADING_NETWORK_JSON])
plt.show()
print(f"roughness calibration figure written; the calibrated mapping moves the recorded eccentricities to {min(BLINN_ROUGHNESS_FOR_ECCENTRICITY.values()):.3f}-{max(BLINN_ROUGHNESS_FOR_ECCENTRICITY.values()):.3f} roughness against {min(_eccs):.3f}-{max(_eccs):.3f} under the retired identity multiply")
'''


# --------------------------------------------------------- E. normal-map convention, resolved from the probe
CONVENTION_MD = '''\
<a id="sec7-1-7"></a>
### 7.1.7 Normal Map Convention & Bump Amplitude

A tangent-space normal map only means something once three conventions are fixed: which texture channel drives which tangent axis, which sign the second channel carries, and whether the frame the renderer builds from the UVs is the one the map was written for. This notebook was choosing all three by assumption. They are resolved here from the test plate the probe rendered, whose patches carry known tangent-space tilts and whose UVs are authored so the first texture axis runs along world +x and the second along world +z. Which patch brightens under which light is the answer, and the answer is checked against the radiance the resolved convention predicts before it is used.

The amplitude is the other missing quantity. A height map is dimensionless and a slope is not, so the conversion needs the height amplitude and the surface distance a texel spans. The amplitude comes from the authoring scene: the `bumpDepth` of the bump2d node each recorded chain runs through, read from the same Maya binary the shading-network recovery hashed, so the two agree by construction. The surface distance comes from the delivered mesh: the UV-to-world Jacobian of the faces that actually bind the material, measured per face and taken at its median, which also yields the tangent lengths and the mapping's anisotropy. Only with both is the height gradient a slope rather than a difference between neighbouring pixel values.

Both of those are lengths, and they are not lengths in the same unit. `bumpDepth` is a length in the authoring scene's current linear working unit and the Jacobian is a length in stage units, and nothing in either file states the ratio between them: the stage declares `metresPerUnit` and the Maya scene declares its unit in the `LUNI` chunk of its header. Both are read and the conversion is applied. This is not a hypothetical tidy-up. The root-mean-square slope bar below was written as a unit check and it immediately failed, at a slope of 7.35 against a bar of 2, which is exactly the factor of a hundred between the scene's centimetres and the stage's metres; converted, the same map carries a root-mean-square slope of about 0.07, which is what a brushed metal panel should carry. A conversion that had skipped the units would have shipped normals a hundred times too steep on every bump-mapped material in the asset.
'''

CONVENTION_CODE = '''\
# Resolve the normal-map conventions from the rendered convention plate. Every claim below is a comparison
# between measured patch radiances, and the resolved convention is then required to predict all of them.
_plate = {(r["light"], r["patch"]): r for r in brdf_raw["plate_samples"]}
_plate_lights_measured = sorted({r["light"] for r in brdf_raw["plate_samples"] if r["light"] != "dome"})
_flat_ref = {light: _plate[(light, "flat")]["radiance"] for light in _plate_lights_measured}

def separation(light, bright_patch, dark_patch):
    """Relative radiance separation between two patches under one light, normalised on the flat reference."""
    ref = max(_flat_ref[light], 1e-12)
    return (_plate[(light, bright_patch)]["radiance"] - _plate[(light, dark_patch)]["radiance"]) / ref

# The plate's authored UVs put +u along world +x and +v along world +z, and its authored geometric normal is
# -y, which is exactly the cross product of those two: the authored frame is right-handed. So a light from
# world +x separates the two u-tilted patches if and only if the red channel drives +u, and a light from
# world +z separates the two v-tilted patches if and only if the green channel drives +v.
_red_sep = separation("world_pos_x", "tilt_pos_u", "tilt_neg_u")
_green_sep = separation("world_pos_z", "tilt_pos_v", "tilt_neg_v")
_red_sep_neg = separation("world_neg_x", "tilt_neg_u", "tilt_pos_u")
_green_sep_neg = separation("world_neg_z", "tilt_neg_v", "tilt_pos_v")
# Cross terms: a u-tilt must not respond to the sign of a light along the other tangent axis, and vice versa.
# A frame with its axes swapped or rotated shows up here and nowhere else.
_cross_u = abs(separation("world_pos_z", "tilt_pos_u", "tilt_neg_u"))
_cross_v = abs(separation("world_pos_x", "tilt_pos_v", "tilt_neg_v"))
assert abs(_red_sep) >= NORMAL_PROBE_MARGIN, f"the two u-tilted patches differ by only {_red_sep:+.4f} of the flat reference under a light along world +x, below the {NORMAL_PROBE_MARGIN} margin; the frame cannot say which tangent axis the red channel drives and the run stops rather than assuming one"
assert abs(_green_sep) >= NORMAL_PROBE_MARGIN, f"the two v-tilted patches differ by only {_green_sep:+.4f} of the flat reference under a light along world +z, below the {NORMAL_PROBE_MARGIN} margin; the green-channel sign is unresolved"
assert _cross_u <= abs(_red_sep) / 2.0 and _cross_v <= abs(_green_sep) / 2.0, f"a tilt along one tangent axis responds to a light along the other almost as strongly as to its own ({_cross_u:.4f} and {_cross_v:.4f} against {abs(_red_sep):.4f} and {abs(_green_sep):.4f}); the tangent frame this build derives from the authored UVs is not the axis-aligned right-handed frame the plate authored, and no channel assignment would be correct"
assert (_red_sep > 0) == (_red_sep_neg > 0) and (_green_sep > 0) == (_green_sep_neg > 0), f"reversing a light reversed which patch is brighter inconsistently (red {_red_sep:+.4f}/{_red_sep_neg:+.4f}, green {_green_sep:+.4f}/{_green_sep_neg:+.4f}); the two measurements of one convention disagree and neither can be trusted"
NORMAL_RED_SIGN = 1.0 if _red_sep > 0 else -1.0
NORMAL_GREEN_SIGN = 1.0 if _green_sep > 0 else -1.0
NORMAL_CONVENTION = ("opengl (+y up, green drives +v)" if NORMAL_GREEN_SIGN > 0 else "directx (-y down, green drives -v)")

# Predict every measured patch radiance from the resolved convention and report the agreement. A Lambertian
# patch under a delta light is proportional to the clamped cosine, so the whole plate is one prediction with
# one free scale per light, and its residual is the evidence the convention is right rather than merely consistent.
_tangent, _bitangent, _geo_normal = np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])
_convention_rows = []
for light in _plate_lights_measured:
    _dir = np.asarray(_plate[(light, "flat")]["light_dir"], dtype=np.float64)
    _dir /= np.linalg.norm(_dir)
    _pred, _meas = [], []
    for name, unit in _patch_tangent_normals.items():
        world = (_tangent * unit[0] * NORMAL_RED_SIGN + _bitangent * unit[1] * NORMAL_GREEN_SIGN + _geo_normal * unit[2])
        world /= np.linalg.norm(world)
        _pred.append(max(float(world @ _dir), 0.0))
        _meas.append(_plate[(light, name)]["radiance"])
    _pred_a, _meas_a = np.asarray(_pred), np.asarray(_meas)
    _scale = float((_pred_a * _meas_a).sum() / max((_pred_a * _pred_a).sum(), 1e-30))
    _resid = float(np.sqrt(((_pred_a * _scale - _meas_a) ** 2).mean()) / max(abs(_meas_a).mean(), 1e-30))
    for name, predicted, measured in zip(_patch_tangent_normals, _pred_a * _scale, _meas_a):
        _convention_rows.append({"light": light, "patch": name, "predicted_radiance": float(predicted),
                                 "measured_radiance": float(measured), "light_residual": _resid})
    print(f"  convention prediction under {light}: normalised residual {_resid:.4f} over {len(_patch_tangent_normals)} patch(es)")
NORMAL_CONVENTION_RESIDUAL = max(row["light_residual"] for row in _convention_rows)
assert NORMAL_CONVENTION_RESIDUAL <= 4.0 * NORMAL_PROBE_MARGIN, f"the resolved convention predicts the plate radiances to only {NORMAL_CONVENTION_RESIDUAL:.4f} normalised residual; the channel assignment reproduces the ordering but not the magnitudes, so something else in the tangent-frame or texture path is also different from what this notebook assumes"

# Energy: under a uniform dome a normal perturbation redistributes radiance between texels without changing the
# mean. The sinusoidal patch is the test because its slope distribution is symmetric by construction.
_dome_flat = _plate[("dome", "flat")]["radiance"]
_dome_sine = _plate[("dome", "sine")]["radiance"]
NORMAL_ENERGY_DELTA = (_dome_sine - _dome_flat) / max(_dome_flat, 1e-12)
assert abs(NORMAL_ENERGY_DELTA) <= NORMAL_PROBE_ENERGY_TOL, f"under a uniform dome the sinusoidally perturbed patch is {NORMAL_ENERGY_DELTA:+.4f} of the flat patch's mean radiance against the {NORMAL_PROBE_ENERGY_TOL} tolerance; the normal-map path is adding or removing energy, so every bump-mapped surface in the release stage would be biased brighter or darker than its albedo"
normal_convention = {
    "red_channel_drives": ("+u (first texture axis)" if NORMAL_RED_SIGN > 0 else "-u"),
    "green_channel_drives": ("+v (second texture axis)" if NORMAL_GREEN_SIGN > 0 else "-v"),
    "convention": NORMAL_CONVENTION, "red_sign": NORMAL_RED_SIGN, "green_sign": NORMAL_GREEN_SIGN,
    "tangent_frame": "right-handed: the plate's authored +u along world +x, +v along world +z, geometric normal -y, which is their cross product",
    "separations": {"red_pos_light": _red_sep, "red_neg_light": _red_sep_neg, "green_pos_light": _green_sep,
                    "green_neg_light": _green_sep_neg, "cross_u": _cross_u, "cross_v": _cross_v, "margin": NORMAL_PROBE_MARGIN},
    "prediction_residual": NORMAL_CONVENTION_RESIDUAL, "predictions": _convention_rows,
    "energy": {"dome_flat_radiance": _dome_flat, "dome_perturbed_radiance": _dome_sine,
               "relative_delta": NORMAL_ENERGY_DELTA, "tolerance": NORMAL_PROBE_ENERGY_TOL,
               "perturbation_peak_slope": NORMAL_PROBE_SINE_SLOPE},
    "retired": "the assumed OpenGL-style encoding with an unvalidated tangent frame",
}
convention_df = cudf.DataFrame(_convention_rows)
note(f"normal-map convention resolved from the test plate: {NORMAL_CONVENTION}, prediction residual {NORMAL_CONVENTION_RESIDUAL:.4f}, dome energy delta {NORMAL_ENERGY_DELTA:+.4f}")
print(f"normal-map convention measured, not assumed: red drives {normal_convention['red_channel_drives']}, green drives {normal_convention['green_channel_drives']}, so this build is {NORMAL_CONVENTION}")
print(f"tangent frame: cross-axis response {_cross_u:.4f} and {_cross_v:.4f} against own-axis {abs(_red_sep):.4f} and {abs(_green_sep):.4f}, so the frame is the axis-aligned right-handed one the plate authored")
print(f"energy behaviour: a peak slope of {NORMAL_PROBE_SINE_SLOPE} changes the dome-lit mean radiance by {NORMAL_ENERGY_DELTA * 100:+.2f}% against a {NORMAL_PROBE_ENERGY_TOL * 100:.0f}% tolerance")
display(convention_df)
'''

BUMP_AMPLITUDE_CODE = '''\
# Recover the bump amplitude from the authoring scene and measure the texel scale on the delivered mesh. The
# Maya binary is an IFF container: group chunks carry a four-character form type, CREA names the node, and each
# typed leaf chunk carries one attribute. Only the bump2d form and its double-typed attributes are collected
# here; the full walk that recovered the shading network is the shared tool this mirrors, and the scene is the
# same bytes, verified against the digest that recovery recorded before anything is read out of it.
_mb_digest = sha256_cached(SOURCE_SCENE_ARCHIVED)
assert _mb_digest == shading_network["source"]["sha256"], f"the archived authoring scene now hashes to {_mb_digest[:16]} against the {shading_network['source']['sha256'][:16]} the shading-network recovery recorded; the bump amplitudes below would come from different bytes than the chains they belong to"

def maya_bump_depths(path):
    """Bump amplitude per bump2d node name, and the scene's own linear unit, read from the Maya binary.

    The unit is not incidental. Maya's bumpDepth is a length in the scene's current linear working unit, and the
    slope this notebook derives from it is that length divided by a distance measured on the delivered stage in
    stage units. If the two units differ, every derived normal is wrong by their ratio, and nothing in either
    file states the ratio: the stage declares metresPerUnit and the authoring scene declares its unit in the
    LUNI chunk of its header, so both are read and the conversion is done rather than assumed. The RMS-slope bar
    further down is what found this, at exactly the factor of a hundred between centimetres and metres."""
    data = path.read_bytes()
    groups = (b"FOR4", b"CAT4", b"LIS4", b"PROP")
    depths, current, units = {}, None, {}
    def walk(off, end, node_name):
        nonlocal current
        while off + 8 <= end:
            tag = data[off:off + 4]
            size = struct.unpack_from(">I", data, off + 4)[0]
            body = off + 8
            if tag in groups:
                form = data[body:body + 4].decode("ascii", "replace")
                walk(body + 4, min(body + size, end), form)
            else:
                chunk = data[body:body + size]
                try:
                    if tag in (b"LUNI", b"AUNI", b"TUNI"):
                        units[tag.decode()] = chunk.split(b"\\x00")[0].decode("ascii", "replace")
                    elif tag == b"CREA":
                        parts = [p for p in chunk.split(b"\\x00") if p]
                        current = parts[0].decode("ascii", "replace").lstrip("\\x01\\x02\\x03\\x04\\x05") if parts else None
                        if current is not None and node_name == MAYA_BUMP_FORM:
                            depths.setdefault(current, None)
                    elif tag == b"DBLE" and current is not None and node_name == MAYA_BUMP_FORM:
                        attr = chunk[:chunk.index(b"\\x00")].decode("ascii", "replace")
                        if attr == MAYA_BUMP_DEPTH_PLUG:
                            depths[current] = struct.unpack_from(">d", chunk, chunk.index(b"\\x00") + 2)[0]
                except (ValueError, struct.error, IndexError):
                    pass
            off = body + size + (size % 4 and 4 - size % 4)
    walk(0, len(data), None)
    return depths, units

_t_mb = time.time()
bump_depth_by_node, MAYA_SCENE_UNITS = maya_bump_depths(SOURCE_SCENE_ARCHIVED)
MAYA_LINEAR_UNIT = MAYA_SCENE_UNITS.get("LUNI", "")
assert MAYA_LINEAR_UNIT in MAYA_LINEAR_UNIT_METRES, f"the authoring scene declares its linear working unit as {MAYA_LINEAR_UNIT!r}, which is not one of the units this conversion knows how to express in metres ({sorted(MAYA_LINEAR_UNIT_METRES)}); the recovered bump amplitude is a length in that unit and could not be brought into stage units"
STAGE_METRES_PER_UNIT = float(audit_stage.GetMetadata("metersPerUnit") or 1.0)
MAYA_TO_STAGE_LENGTH = MAYA_LINEAR_UNIT_METRES[MAYA_LINEAR_UNIT] / STAGE_METRES_PER_UNIT
_recorded_bump_chains = [(mat, chain) for mat, rec in record_by_material.items() for chain in rec["textures"] if chain["role"] == "bump"]
bump_depth_by_material = {}
for mat, chain in _recorded_bump_chains:
    node = chain["chain"].split(" <- ")[0].split(".")[0]
    assert node in bump_depth_by_node, f"the recorded bump chain of {mat} runs through node {node}, which carries no {MAYA_BUMP_FORM} amplitude in the authoring scene; the chain and the scene disagree"
    bump_depth_by_material[mat] = float(bump_depth_by_node[node] or 0.0) * MAYA_TO_STAGE_LENGTH
print(f"bump amplitudes recovered from {SOURCE_SCENE_ARCHIVED.name} ({SOURCE_SCENE_ARCHIVED.stat().st_size / 1024 ** 2:.0f} MB) in {time.time() - _t_mb:.1f}s: {len(bump_depth_by_node)} {MAYA_BUMP_FORM} node(s), {len(bump_depth_by_material)} of them reached by a recorded bump chain")
print(f"  authoring scene linear unit {MAYA_LINEAR_UNIT!r} ({MAYA_LINEAR_UNIT_METRES[MAYA_LINEAR_UNIT]} m), delivered stage metresPerUnit {STAGE_METRES_PER_UNIT}, so a Maya length is {MAYA_TO_STAGE_LENGTH:g} stage unit(s); amplitudes {min(bump_depth_by_material.values()):+.5f} to {max(bump_depth_by_material.values()):+.5f} in stage units (angles {MAYA_SCENE_UNITS.get('AUNI', 'unstated')!r}, time {MAYA_SCENE_UNITS.get('TUNI', 'unstated')!r})")
print(f"  {sum(1 for v in bump_depth_by_material.values() if v == 0.0)} recorded bump chain(s) carry a zero amplitude, which is the authoring scene switching the perturbation off; those maps stay unbound rather than being converted into a flat normal map that costs texture memory for nothing")
print(f"  {sum(1 for v in bump_depth_by_material.values() if v < 0.0)} carry a negative amplitude, which inverts the height field, and the conversion below carries the sign rather than taking its magnitude")

# Texel density from the delivered mesh: the UV-to-world Jacobian per face gives the world distance one unit of
# each texture axis spans, and the texture resolution turns that into texels per unit length. Measured on the
# faces that actually bind the material, so a material mapped at two scales reports its own spread.
_stage_meshes_by_material = collections.defaultdict(list)
for prim in audit_stage.Traverse():
    if not prim.IsA(UsdGeom.Mesh):
        continue
    bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
    if bound:
        _stage_meshes_by_material[bound.GetPrim().GetName()].append(prim)

def uv_jacobian_lengths(prim):
    """Per-face world lengths of one unit of each texture axis on a mesh, as two arrays, or None without UVs."""
    mesh = UsdGeom.Mesh(prim)
    primvars = UsdGeom.PrimvarsAPI(prim)
    st = next((primvars.GetPrimvar(n) for n in UV_PRIMVAR_NAMES if primvars.HasPrimvar(n)), None)
    if st is None or not st.HasValue():
        return None
    points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
    counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
    # ComputeFlattened, not Get: a primvar may be authored indexed, in which case Get returns only the distinct
    # values and every lookup has to go through the primvar's own index array. Reading the raw values and indexing
    # them by vertex or by corner is then an out-of-range read on exactly the meshes that share UVs between
    # corners, which is most of a delivered asset. Flattening resolves the indirection once, here.
    uvs = np.asarray(st.ComputeFlattened(), dtype=np.float64)
    interpolation = st.GetInterpolation()
    if points.size == 0 or uvs.size == 0 or counts.size < TEXEL_DENSITY_MIN_FACES:
        return None
    if interpolation == UsdGeom.Tokens.faceVarying:
        expected = int(indices.size)
    elif interpolation in (UsdGeom.Tokens.vertex, UsdGeom.Tokens.varying):
        expected = int(points.shape[0])
    else:
        # constant or uniform UVs carry no gradient across a face, so there is no texture scale to measure here.
        return None
    if uvs.shape[0] != expected:
        return None
    if indices.size == 0 or int(indices.max()) >= int(points.shape[0]):
        return None
    xform = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()), dtype=np.float64)
    world = points @ xform[:3, :3] + xform[3, :3]
    # First corner triangle of each face is enough for a Jacobian, and taking one per face keeps the walk linear.
    keep = min(int(counts.size), TEXEL_DENSITY_MAX_FACES)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])[:keep]
    tri = counts[:keep] >= 3
    starts = starts[tri]
    if starts.size == 0:
        return None
    corner = np.stack([starts, starts + 1, starts + 2])
    vertex = indices[corner]
    p = world[vertex]
    uv = uvs[corner] if interpolation == UsdGeom.Tokens.faceVarying else uvs[vertex]
    e1, e2 = p[1] - p[0], p[2] - p[0]
    d1, d2 = uv[1] - uv[0], uv[2] - uv[0]
    det = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]
    good = np.abs(det) > 1e-12
    if not good.any():
        return None
    det = det[good][:, None]
    dpdu = (e1[good] * d2[good][:, 1:2] - e2[good] * d1[good][:, 1:2]) / det
    dpdv = (e2[good] * d1[good][:, 0:1] - e1[good] * d2[good][:, 0:1]) / det
    return np.linalg.norm(dpdu, axis=1), np.linalg.norm(dpdv, axis=1)

texel_rows = []
texel_scale_by_material = {}
for mat in tqdm(sorted({m for m, _ in _recorded_bump_chains}), desc="measuring texel density on the bound meshes", unit="material", file=sys.stdout, ascii=True, ncols=110):
    lengths_u, lengths_v, meshes_used = [], [], 0
    for prim in _stage_meshes_by_material.get(mat, [])[:TEXEL_DENSITY_MAX_MESHES]:
        measured = uv_jacobian_lengths(prim)
        if measured is None:
            continue
        lengths_u.append(measured[0])
        lengths_v.append(measured[1])
        meshes_used += 1
    if not lengths_u:
        texel_rows.append({"material": mat, "meshes_measured": 0, "faces_measured": 0, "world_per_uv_u": math.nan,
                           "world_per_uv_v": math.nan, "anisotropy": math.nan,
                           "reason": "no bound mesh on the delivered stage carries usable UVs, so no texel scale can be measured"})
        continue
    _lu = cp.asarray(np.concatenate(lengths_u))
    _lv = cp.asarray(np.concatenate(lengths_v))
    world_u = float(cp.quantile(_lu, TEXEL_DENSITY_QUANTILE))
    world_v = float(cp.quantile(_lv, TEXEL_DENSITY_QUANTILE))
    aniso = max(world_u, world_v) / max(min(world_u, world_v), 1e-30)
    texel_scale_by_material[mat] = (world_u, world_v)
    texel_rows.append({"material": mat, "meshes_measured": meshes_used, "faces_measured": int(_lu.size),
                       "world_per_uv_u": world_u, "world_per_uv_v": world_v, "anisotropy": aniso,
                       "reason": ("measured" if aniso <= TEXEL_ANISOTROPY_MAX else f"measured, anisotropic beyond the {TEXEL_ANISOTROPY_MAX} bar: one amplitude describes this mapping only approximately")})
texel_density_df = cudf.DataFrame(texel_rows)
_measured_materials = [r for r in texel_rows if r["meshes_measured"] > 0]
assert _measured_materials, "no material with a recorded bump chain has a UV-carrying mesh on the delivered stage, so no bump map can be normalised; data first, this is a defect in the delivered UVs and not something to paper over with a nominal texel scale"
print(f"texel density measured on the delivered stage (metersPerUnit {audit_stage.GetMetadata('metersPerUnit')}): {len(_measured_materials)} of {len(texel_rows)} bump-mapped material(s), world distance per unit of texture coordinate {min(r['world_per_uv_u'] for r in _measured_materials):.3f} to {max(r['world_per_uv_u'] for r in _measured_materials):.3f} stage unit(s) along the first axis")
print(f"  {sum(1 for r in _measured_materials if r['anisotropy'] > TEXEL_ANISOTROPY_MAX)} material(s) map anisotropically beyond the {TEXEL_ANISOTROPY_MAX} bar and carry that note in the binding audit; the conversion uses each axis's own density rather than one averaged scale, so the derived slope is still right on both")
display(texel_density_df)
'''

# --------------------------------------------------------- F. lighting-vs-BRDF factorial
FACTORIAL_MD = '''\
<a id="sec9-4-5"></a>
### 9.4.5 Lighting Versus BRDF Attribution

The frames this pipeline first produced were dark, and two independent changes were made to fix that: the illumination was rederived from measured spectra and the ephemeris, and the Blinn-to-microfacet conversion was replaced with a calibrated one. Reporting both and claiming the result is not an attribution. This section measures which one mattered.

Four two-level factors are crossed completely: the illumination (the rig that shipped, against the derived physical one), the roughness conversion (the identity multiply, against the calibrated mapping), the specular colour (the recorded colour alone, against the same colour weighted by the recorded rolloff so it is a Fresnel reflectance), and the normal maps (absent, against the texel-normalised ones). Every one of the sixteen cells is the same camera, the same target, the same sample count, and the same masked metrics, so the only thing that varies between two frames is the factors that separate them.

The response is the calibrated median log-luminance of the subject, with the highlight and shadow fractions carried beside it. A main-effects-and-pairwise model fitted on the GPU turns those sixteen numbers into an effect per factor, which is the sentence the report needs: how many stops of the original darkness were the lighting, and how many were the BRDF conversion.
'''

FACTORIAL_CODE = '''\
%%step_checkpoint brdf_factorial first
# Cross the four factors completely and render every cell from one camera in one contained launch. Each cell is
# a thin override layer over the composed validation stage: sublayered above it, so the geometry, the semantics
# and the framing target are bit-identical between cells and only the material attributes differ.
TEL.set_phase("9.4 material attribution")
mlflow_task_start("G1-06-factorial")
assert FACTORIAL_ENABLED, "the attribution factorial is disabled; the darkness finding then has no measured cause and the report cannot claim one"
_factorial_dir = DIR_USD / "factorial"
_factorial_dir.mkdir(parents=True, exist_ok=True)
_base_stage_path = CHECK_STAGES["scene_check_model_a"]
_base_stage = Usd.Stage.Open(str(_base_stage_path))
# Locate the authored surfaces in the composed stage, so the overrides land on the paths the renderer resolves
# rather than on the pre-reference paths they were authored at.
_composed_surfaces = {}
for prim in _base_stage.Traverse():
    if not prim.IsA(UsdShade.Shader) or UsdShade.Shader(prim).GetIdAttr().Get() != PREVIEW_SURFACE_ID:
        continue
    _material_name = prim.GetParent().GetName()
    if _material_name in record_by_material:
        _composed_surfaces[_material_name] = prim.GetPath()
assert _composed_surfaces, f"no recorded material resolves to a {PREVIEW_SURFACE_ID} shader in the composed validation stage, so the factorial would render sixteen identical frames"

def author_factorial_variant(name, roughness_level, specular_level, normal_level):
    """Author one override layer plus its wrapper stage for a single BRDF cell of the factorial."""
    override_path = _factorial_dir / f"variant_{name}.usda"
    stage = Usd.Stage.CreateNew(str(override_path))
    stage.GetRootLayer().subLayerPaths = [os.path.relpath(_base_stage_path, _factorial_dir)]
    stage.SetDefaultPrim(stage.OverridePrim(_base_stage.GetDefaultPrim().GetPath()))
    changed = collections.Counter()
    for material_name, surface_path in _composed_surfaces.items():
        params = record_by_material[material_name].get("shader_parameters", {})
        shader = UsdShade.Shader(stage.OverridePrim(surface_path))
        if "ec" in params:
            ecc = round(float(params["ec"][0]), 9)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(
                float(ecc * BLINN_ECC_TO_ROUGHNESS) if roughness_level == "identity" else float(blinn_roughness(ecc)))
            changed["roughness"] += 1
        if "sc" in params and len(params["sc"]) == 3:
            weight = 1.0 if specular_level == "recorded_colour" else float(params.get("sro", [1.0])[0])
            shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(v) * weight for v in params["sc"]]))
            changed["specularColor"] += 1
        if normal_level == "absent":
            normal_input = shader.GetInput("normal")
            if normal_input:
                # Blocking the connection is what removes the perturbation: clearing the value would leave the
                # texture wired in and the renderer would keep reading it.
                normal_input.DisconnectSource()
                normal_input.GetAttr().Block()
                changed["normal_blocked"] += 1
    stage.GetRootLayer().Save()
    wrapper_path = _factorial_dir / f"stage_{name}.usda"
    wrapper = Usd.Stage.CreateNew(str(wrapper_path))
    wrapper.GetRootLayer().subLayerPaths = [os.path.relpath(override_path, _factorial_dir)]
    wrapper.SetDefaultPrim(wrapper.OverridePrim(_base_stage.GetDefaultPrim().GetPath()))
    wrapper.GetRootLayer().Save()
    record_artifact(override_path, producer="9.4.5 attribution", sources=[_base_stage_path, SHADING_NETWORK_JSON],
                    note=f"factorial BRDF override: roughness {roughness_level}, specular {specular_level}, normal {normal_level}; {dict(changed)}")
    record_artifact(wrapper_path, producer="9.4.5 attribution", sources=[override_path], note="factorial cell stage")
    return wrapper_path, dict(changed)

_legacy_sun_dir = [float(v) for v in (Gf.Rotation(Gf.Vec3d(1, 0, 0), FACTORIAL_LEGACY_SUN_ROTATE_XYZ_DEG[0])
                                      * Gf.Rotation(Gf.Vec3d(0, 1, 0), FACTORIAL_LEGACY_SUN_ROTATE_XYZ_DEG[1])
                                      * Gf.Rotation(Gf.Vec3d(0, 0, 1), FACTORIAL_LEGACY_SUN_ROTATE_XYZ_DEG[2])).TransformDir(Gf.Vec3d(0, 0, 1))]
_lighting_levels = {
    "shipped_rig": {"sun_intensity": FACTORIAL_LEGACY_SUN_INTENSITY, "sun_dir": _legacy_sun_dir, "sun_angle_deg": 0.53,
                    "dome_intensity": 0.0, "earthshine_intensity": 0.0, "exposure_scale": 1.0},
    "derived_physical": {k: LIGHTING_SPEC[k] for k in ("sun_intensity", "sun_dir", "sun_angle_deg", "dome_intensity", "earthshine_intensity", "exposure_scale")},
}
_factorial_levels = [("lighting", ["shipped_rig", "derived_physical"]), ("roughness", ["identity", "calibrated"]),
                     ("specular", ["recorded_colour", "rolloff_weighted"]), ("normal", ["absent", "texel_normalised"])]
factorial_cells = []
_variant_cache = {}
for _lighting in _factorial_levels[0][1]:
    for _roughness in _factorial_levels[1][1]:
        for _specular in _factorial_levels[2][1]:
            for _normal in _factorial_levels[3][1]:
                _brdf_key = f"{_roughness}_{_specular}_{_normal}"
                if _brdf_key not in _variant_cache:
                    _variant_cache[_brdf_key] = author_factorial_variant(_brdf_key, _roughness, _specular, _normal)
                _stage_path, _changed = _variant_cache[_brdf_key]
                factorial_cells.append({"cell": f"{_lighting}__{_brdf_key}", "lighting": _lighting, "roughness": _roughness,
                                        "specular": _specular, "normal": _normal, "stage": str(_stage_path), "overrides": _changed})
print(f"factorial design: {len(factorial_cells)} cell(s) over {len(_variant_cache)} BRDF override layer(s) and {len(_lighting_levels)} lighting regime(s), every cell the same camera, target and {FACTORIAL_SPP} spp")

factorial_jobs = []
for cell in factorial_cells:
    job = {"name": f"factorial_{cell['cell']}", "view": "scientific_validation", "stage": cell["stage"], "mode": "pt",
           "width": FACTORIAL_W, "height": FACTORIAL_H, "spp": FACTORIAL_SPP, "frames": 1,
           "camera": {"orbit_start_deg": HERO_AZ_DEG, "orbit_span_deg": 0, "elev_deg": 20}, "frame_margin": FRAME_MARGIN,
           "annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False,
           "phase_angle_deg": VIEW_PHASE_ANGLE_DEG, "min_mean": 0.0}
    job.update(_lighting_levels[cell["lighting"]])
    factorial_jobs.append(job)
_factorial_code, _factorial_lines = run_capture_lane("factorial", factorial_jobs, resume=False,
                                                    timings_name="capture_timings_factorial.json", timeout_s=FACTORIAL_TIMEOUT_S)
assert _factorial_code == 0, f"the factorial lane failed (exit {_factorial_code}); last output:\\n" + "\\n".join(_factorial_lines[-25:])
factorial_timings = json.loads((DIR_CAPTURE / "capture_timings_factorial.json").read_text())
print(f"factorial lane finished: {len(factorial_timings.get('jobs', factorial_timings) if isinstance(factorial_timings, dict) else factorial_timings)} rendered cell(s) recorded in the lane timings")
'''

FACTORIAL_FIT_CODE = '''\
# Score every cell on the same calibrated metrics and decompose the response. The design is orthogonal and
# balanced, so a main-effects-and-pairwise fit is well conditioned and each coefficient is half the change that
# factor produces on its own, in log2 units of subject luminance.
_score_rows = []
for cell in factorial_cells:
    _cell_dir = DIR_CAPTURE / f"factorial_{cell['cell']}"
    _pngs = sorted(_cell_dir.glob("rgb_f*.png"))
    assert _pngs, f"factorial cell {cell['cell']} produced no display frame in {_cell_dir}; its metrics cannot be scored"
    _hdrs = sorted(_cell_dir.glob("HdrColor_f*.npy"))
    _segs = sorted(_cell_dir.glob("instance_id_segmentation_f*.npy"))
    _metrics = calibrated_frame_metrics(_pngs[0], hdr_path=_hdrs[0] if _hdrs else None,
                                        segmentation_path=_segs[0] if _segs else None)
    _score_rows.append({**{k: cell[k] for k in ("cell", "lighting", "roughness", "specular", "normal")}, **_metrics})
factorial_df = cudf.DataFrame(_score_rows)
_response_name = "subject_display_log2_p50"
_y = factorial_df[_response_name].to_cupy()

# Coded design: each factor at -1 and +1, so a coefficient is the half-effect and the intercept is the centre of
# the design rather than one corner of it.
_factor_names = [name for name, _ in _factorial_levels]
_codes = cp.stack([cp.asarray([1.0 if row[name] == levels[1] else -1.0 for row in _score_rows])
                   for name, levels in _factorial_levels])
_pairs = [(i, j) for i in range(len(_factor_names)) for j in range(i + 1, len(_factor_names))]
_design = cp.concatenate([cp.ones((1, len(_score_rows))), _codes,
                          cp.stack([_codes[i] * _codes[j] for i, j in _pairs])]).T
_terms = ["intercept"] + _factor_names + [f"{_factor_names[i]} x {_factor_names[j]}" for i, j in _pairs]
_coef = cp.linalg.lstsq(_design, _y, rcond=None)[0]
_fitted = _design @ _coef
_ss_res = float(((_y - _fitted) ** 2).sum())
_ss_tot = float(((_y - _y.mean()) ** 2).sum())
FACTORIAL_R2 = 1.0 - _ss_res / max(_ss_tot, 1e-300)
assert FACTORIAL_R2 >= FACTORIAL_ATTRIBUTION_R2_MIN, f"the main-effects-and-pairwise model explains only R2 {FACTORIAL_R2:.4f} of the factorial response against the {FACTORIAL_ATTRIBUTION_R2_MIN} bar; the four factors do not account for the frame and no attribution built on them would be sound"
# Each factor's share of the explained variation, from its own sum of squares in the balanced design.
_effects = []
for index, term in enumerate(_terms):
    if term == "intercept":
        continue
    _column = _design[:, index]
    _ss = float((_coef[index] ** 2) * (_column ** 2).sum())
    _effects.append({"term": term, "half_effect_log2": float(_coef[index]), "full_effect_log2": float(2.0 * _coef[index]),
                     "full_effect_stops": float(2.0 * _coef[index]), "sum_of_squares": _ss,
                     "share_of_variation": _ss / max(_ss_tot, 1e-300),
                     "kind": "main effect" if term in _factor_names else "interaction"})
_effects.sort(key=lambda row: -abs(row["half_effect_log2"]))
factorial_effects_df = cudf.DataFrame(_effects)
_lighting_effect = next(row for row in _effects if row["term"] == "lighting")
_brdf_effects = [row for row in _effects if row["term"] in ("roughness", "specular", "normal")]
_brdf_share = sum(row["share_of_variation"] for row in _brdf_effects)
_darkest = min(_score_rows, key=lambda row: row[_response_name])
_brightest = max(_score_rows, key=lambda row: row[_response_name])
brdf_attribution = {
    "response": _response_name, "response_units": "log2 of the masked median subject luminance, so a unit is one photographic stop",
    "design": {name: levels for name, levels in _factorial_levels}, "cells": _score_rows,
    "model": {"terms": _terms, "coefficients": [float(v) for v in _coef], "r2": FACTORIAL_R2, "r2_bar": FACTORIAL_ATTRIBUTION_R2_MIN},
    "effects": _effects,
    "span": {"darkest_cell": _darkest["cell"], "darkest_response": _darkest[_response_name],
             "brightest_cell": _brightest["cell"], "brightest_response": _brightest[_response_name],
             "stops": _brightest[_response_name] - _darkest[_response_name]},
    "attribution": {"lighting_stops": _lighting_effect["full_effect_log2"], "lighting_share": _lighting_effect["share_of_variation"],
                    "brdf_stops": sum(row["full_effect_log2"] for row in _brdf_effects), "brdf_share": _brdf_share,
                    "per_brdf_factor": {row["term"]: row["full_effect_log2"] for row in _brdf_effects},
                    "interaction_share": sum(row["share_of_variation"] for row in _effects if row["kind"] == "interaction")},
}
atomic_write_text(DIR_REPORTS / "brdf_attribution.json", json.dumps(brdf_attribution, indent=2, default=str),
                  producer="9.4.5 attribution", sources=[DIR_REPORTS / "roughness_calibration.json", DIR_REPORTS / "lighting_model.json"])
step_done("brdf_factorial", cells=len(_score_rows), r2=round(FACTORIAL_R2, 4),
          lighting_stops=round(_lighting_effect["full_effect_log2"], 3), brdf_stops=round(brdf_attribution["attribution"]["brdf_stops"], 3))
note(f"darkness attribution: the illumination change is worth {_lighting_effect['full_effect_log2']:+.2f} stop(s) and {_lighting_effect['share_of_variation'] * 100:.0f}% of the variation, the three BRDF-conversion factors {brdf_attribution['attribution']['brdf_stops']:+.2f} stop(s) and {_brdf_share * 100:.0f}% together")
print(f"factorial fitted on {len(_score_rows)} cell(s) with R2 {FACTORIAL_R2:.4f}; the design spans {brdf_attribution['span']['stops']:.2f} stop(s) from {_darkest['cell']} to {_brightest['cell']}")
print(f"attribution of the original darkness: illumination {_lighting_effect['full_effect_log2']:+.2f} stop(s) ({_lighting_effect['share_of_variation'] * 100:.1f}% of the variation); BRDF conversion {brdf_attribution['attribution']['brdf_stops']:+.2f} stop(s) ({_brdf_share * 100:.1f}%), of which " + ", ".join(f"{row['term']} {row['full_effect_log2']:+.2f}" for row in _brdf_effects))
print(f"interactions carry {brdf_attribution['attribution']['interaction_share'] * 100:.1f}% of the variation, so the two causes are {'largely separable' if brdf_attribution['attribution']['interaction_share'] < 0.1 else 'not separable and the single-factor numbers above are conditional on the other levels'}")
display(factorial_effects_df)
'''

FACTORIAL_FIG_CODE = '''\
# Figure: the design's response surface and the decomposition, beside the two extreme cells themselves.
fig = plt.figure(figsize=(15.5, 8.4))
gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.34, wspace=0.26)
_ax = fig.add_subplot(gs[0, 0])
_order = sorted(_score_rows, key=lambda row: row[_response_name])
_colors = ["#c04040" if row["lighting"] == "shipped_rig" else "#76b900" for row in _order]
_ax.barh(range(len(_order)), [row[_response_name] for row in _order], color=_colors, height=0.72)
_ax.set_yticks(range(len(_order)))
_ax.set_yticklabels([row["cell"].replace("__", " / ").replace("_", " ") for row in _order], fontsize=5.6)
_ax.set(xlabel="masked median subject luminance (log2, stops)", title="every factorial cell, shipped rig in red")
_ax.grid(alpha=0.3, axis="x")

_ax = fig.add_subplot(gs[0, 1])
_main = [row for row in _effects if row["kind"] == "main effect"]
_ax.barh([row["term"] for row in _main], [row["full_effect_log2"] for row in _main], color="#76b900", height=0.6)
for index, row in enumerate(_main):
    _ax.annotate(f"{row['full_effect_log2']:+.2f} stops, {row['share_of_variation'] * 100:.0f}%",
                 (row["full_effect_log2"], index), fontsize=7, va="center",
                 xytext=(6 if row["full_effect_log2"] >= 0 else -6, 0), textcoords="offset points",
                 ha="left" if row["full_effect_log2"] >= 0 else "right")
_ax.axvline(0, color="#333333", lw=0.8)
_ax.set(xlabel="effect on subject luminance (stops)", title="main effects: what each change is worth")
_ax.grid(alpha=0.3, axis="x")

_ax = fig.add_subplot(gs[0, 2])
_shares = [("illumination", _lighting_effect["share_of_variation"]), ("BRDF conversion", _brdf_share),
           ("interactions", brdf_attribution["attribution"]["interaction_share"])]
_shares.append(("unexplained", max(0.0, 1.0 - sum(v for _, v in _shares))))
_ax.pie([v for _, v in _shares], labels=[f"{k}\\n{v * 100:.1f}%" for k, v in _shares],
        colors=["#76b900", "#005f8f", "#c9a227", "#bbbbbb"], textprops={"fontsize": 7.5}, startangle=110)
_ax.set(title="share of the frame's luminance variation")

for column, row in enumerate((_darkest, _brightest)):
    _ax = fig.add_subplot(gs[1, column])
    _png = sorted((DIR_CAPTURE / f"factorial_{row['cell']}").glob("rgb*.png"))[0]
    _ax.imshow(plt.imread(str(_png)))
    _label = row["cell"].replace("__", " / ").replace("_", " ")
    _clip_pct = row["subject_shadow_clip_frac"] * 100.0
    _ax.set(xticks=[], yticks=[], title=f"{'darkest' if column == 0 else 'brightest'}: {_label}\\nmedian {row[_response_name]:+.2f} stops, shadow-clipped {_clip_pct:.1f}%")
_ax = fig.add_subplot(gs[1, 2])
_ax.axis("off")
_ax.text(0.0, 1.0, (f"The design spans {brdf_attribution['span']['stops']:.2f} stops. Deriving the illumination from the TSIS-1 spectrum, "
                    f"the ephemeris range and the measured radiometric response is worth {_lighting_effect['full_effect_log2']:+.2f} stops on its own and "
                    f"{_lighting_effect['share_of_variation'] * 100:.0f}% of the variation across the design. The three BRDF-conversion factors together are worth "
                    f"{brdf_attribution['attribution']['brdf_stops']:+.2f} stops and {_brdf_share * 100:.0f}%, split "
                    + ", ".join(f"{row['term']} {row['full_effect_log2']:+.2f}" for row in _brdf_effects) + ". "
                    f"Interactions carry {brdf_attribution['attribution']['interaction_share'] * 100:.0f}%, so the two causes are "
                    f"{'largely separable and each number above stands on its own' if brdf_attribution['attribution']['interaction_share'] < 0.1 else 'entangled, and each single-factor number is conditional on where the others sit'}. "
                    f"The model accounts for R2 {FACTORIAL_R2:.3f} of the response."),
         transform=_ax.transAxes, va="top", ha="left", fontsize=8.4, wrap=True)
fig.suptitle("Lighting versus BRDF conversion: a complete four-factor attribution of the frame's luminance", y=0.98)
save_fig(fig, "brdf_attribution.png", data=brdf_attribution, sources=[DIR_REPORTS / "roughness_calibration.json"])
plt.show()
print("attribution figure written; the darkness finding now carries a measured cause per factor instead of two simultaneous changes and a brighter result")
'''


def _imports(nbk):
    # The Maya binary walk and the per-material grouping below both need these; the imports cell is the one place
    # this notebook takes a dependency, so they are declared there with the reason they exist.
    nbk.sub("import itertools                                   # grouping the persistent render frames by stage and device",
            "import itertools                                   # grouping the persistent render frames by stage and device\n"
            "import collections                                 # counters and per-key grouping in the material, geometry, and attribution audits\n"
            "import struct                                      # big-endian record unpacking for the Maya binary bump-amplitude recovery")


def _pipeline_steps(nbk):
    nbk.sub('"lighting_model", "radiometric_calibration"', '"lighting_model", "radiometric_calibration", "brdf_calibration"')
    nbk.sub('"tex_gallery", "material_library",', '"tex_gallery", "material_library", "mdl_tier",')
    nbk.sub('"class_visibility", "mosaic_panels",', '"class_visibility", "mosaic_panels", "mdl_pair", "brdf_factorial",')
    # The checkpoint contract for the two guarded regions this workstream adds, derived by ckpt_provides.py: the
    # fitted roughness ladder and the raw probe record for the calibration, the scored cells for the factorial.
    nbk.sub('''    "physics_smoke": [''',
            '''    "brdf_calibration": [
        "SPECULAR_PROBE_ROUGHNESS",
        "brdf_raw"
    ],
    "brdf_factorial": [
        "factorial_cells"
    ],
    "physics_smoke": [''')


def _contents(nbk):
    nbk.sub("    - [7.1.6 Authored Material Library](#sec7-1-6)",
            "    - [7.1.6 Blinn Eccentricity To Microfacet Roughness](#sec7-1-6)\n"
            "    - [7.1.7 Normal Map Convention & Bump Amplitude](#sec7-1-7)\n"
            "    - [7.1.8 Authored Material Library](#sec7-1-8)\n"
            "    - [7.1.9 MDL Tier For The Gold-Mirror And Kapton Regimes](#sec7-1-9)")
    nbk.sub("  - [9.5 Hero & Turntable Media](#sec9-5)",
            "    - [9.4.5 MDL Against Preview Surface](#sec9-4-5)\n"
            "    - [9.4.6 Lighting Versus BRDF Attribution](#sec9-4-6)\n"
            "  - [9.5 Hero & Turntable Media](#sec9-5)")
    nbk.sub("  - [4.4 Contract Bars, Component Spec & Reference Knobs](#sec4-4)",
            "    - [4.3.1 BRDF Calibration & Factorial Knobs](#sec4-3-1)\n"
            "  - [4.4 Contract Bars, Component Spec & Reference Knobs](#sec4-4)")


def apply(nbk):
    """Apply the W3 material and BRDF calibration rework to the notebook."""
    _imports(nbk)
    _pipeline_steps(nbk)
    _contents(nbk)
    _knobs(nbk)
    _container_script_guard(nbk)
    _metrics_helper(nbk)
    _roughness_calibration(nbk)
    _convention_and_bump(nbk)
    _material_library(nbk)
    _mdl_tier(nbk)
    _factorial(nbk)


def _knobs(nbk):
    nbk.insert_after('print("4.3 Texture & Material Knobs: "',
                     [("markdown", BRDF_KNOBS_MD),
                      ("code", BRDF_KNOBS + 'print("4.3.1 BRDF Calibration & Factorial Knobs: " + ", ".join(f"{_n}={str(globals()[_n])[:44]}" for _n in ["BLINN_ECC_MODEL", "SPECULAR_PROBE_POINTS", "MAYA_BUMP_FORM", "MDL_MODULE", "FACTORIAL_ENABLED"]) + " (and 30 more binding(s))")\n')])
    # The identity multiply is retired in place, so the knob table still carries the row that explains what
    # replaced it instead of silently dropping a parameter the earlier reports cite.
    nbk.sub('BLINN_ECC_TO_ROUGHNESS = knob("BLINN_ECC_TO_ROUGHNESS", 1.0, float, source_note="multiplier mapping the recorded Maya Blinn eccentricity onto UsdPreviewSurface roughness; eccentricity is Maya\'s Blinn highlight-width parameter and maps monotonically onto microfacet roughness, recorded as an approximation in every binding-audit row it produces")',
            'BLINN_ECC_TO_ROUGHNESS = knob("BLINN_ECC_TO_ROUGHNESS", 1.0, float, source_note="retired: the identity multiply that wrote the recorded eccentricity into roughness unchanged. Superseded by section 7.1.6, which matches the recorded Blinn lobe to a microfacet lobe and inverts the renderer\'s own measured roughness response; this row survives only as the low level of the roughness factor in the section 9.4.6 attribution factorial, which is what makes the original conversion error measurable")')
    nbk.sub('BUMP_NORMAL_STRENGTH = knob("BUMP_NORMAL_STRENGTH", 1.0, float, units="gradient scale", source_note="height-gradient scale used when a recorded bump map is converted to the tangent-space normal map UsdPreviewSurface consumes; the conversion is recorded per row in the binding audit")',
            'BUMP_NORMAL_STRENGTH = knob("BUMP_NORMAL_STRENGTH", 1.0, float, units="gradient scale", source_note="dimensionless multiplier on the fully normalised bump slope, held at one so the shipped normal maps carry the recovered amplitude and the measured texel scale and nothing else; it exists as an override for a deliberate exaggeration, and section 7.1.7 records the measured slope it would scale")')


# ------------------------------------------------------------------- shared calibrated frame metrics
CALIBRATED_METRICS = '''\
def calibrated_frame_metrics(png_path, hdr_path=None, segmentation_path=None, subject_mask=None):
    """Score one rendered frame on the mask-aware statistics every image study in this run shares, so the
    samples-per-pixel study and the material attribution factorial are scored on one definition rather than two.

    The subject is the rendered instance mask when the frame carries one, because a luminance threshold over the
    whole frame measures how much black sky is in shot as much as it measures the target. Display-referred
    statistics are read from the encoded frame, since clipping is a property of the encoding; scene-linear
    statistics come from the HdrColor buffer when the job saved one. Both are reported in log2, where one unit is
    one photographic stop, which is the scale a lighting or BRDF change actually acts on."""
    display = cp.asarray(plt.imread(str(png_path)))
    display_rgb = display[..., :3].astype(cp.float32)
    if display_rgb.max() > 1.5:
        display_rgb = display_rgb / 255.0
    display_lum = display_rgb.max(axis=2)
    if subject_mask is not None:
        subject = cp.asarray(subject_mask).astype(bool)
        subject_source = "caller-supplied mask"
    elif segmentation_path is not None and Path(segmentation_path).exists():
        ids = cp.asarray(np.load(str(segmentation_path)))
        subject = (ids.reshape(ids.shape[0], ids.shape[1], -1)[..., 0] if ids.ndim > 2 else ids) > 0
        subject_source = "rendered instance-id mask"
    else:
        subject = display_lum > BLACK_LEVEL / 255.0
        subject_source = "non-background display luminance (this job saved no instance mask)"
    if not bool(subject.any()):
        subject = cp.ones_like(display_lum, dtype=bool)
        subject_source += "; empty, so the whole frame was scored"
    _floor = 1.0 / 255.0
    _lum = cp.clip(display_lum[subject], _floor, None)
    metrics = {
        "subject_source": subject_source, "subject_pixel_frac": float(subject.mean()), "subject_pixels": int(subject.sum()),
        "subject_display_p50": float(cp.percentile(display_lum[subject], 50)),
        "subject_display_log2_p05": float(cp.log2(cp.percentile(_lum, 5))),
        "subject_display_log2_p50": float(cp.log2(cp.percentile(_lum, 50))),
        "subject_display_log2_p95": float(cp.log2(cp.percentile(_lum, 95))),
        "subject_shadow_clip_frac": float((display_lum[subject] <= BLACK_LEVEL / 255.0).mean()),
        "subject_highlight_sat_frac": float((display_lum[subject] >= SAT_LEVEL / 255.0).mean()),
        "subject_display_contrast": float(display_lum[subject].std()),
    }
    metrics["subject_display_log2_iqr"] = metrics["subject_display_log2_p95"] - metrics["subject_display_log2_p05"]
    if hdr_path is not None and Path(hdr_path).exists():
        linear = cp.asarray(np.load(str(hdr_path)))[..., :3].astype(cp.float32).mean(axis=2)
        lit = linear[subject]
        finite = lit[cp.isfinite(lit)]
        tiny = 1e-9
        metrics.update({
            "subject_linear_p50": float(cp.percentile(finite, 50)), "subject_linear_mean": float(finite.mean()),
            "subject_linear_log2_p50": float(cp.log2(cp.clip(cp.percentile(finite, 50), tiny, None))),
            "subject_linear_log2_p95": float(cp.log2(cp.clip(cp.percentile(finite, 95), tiny, None))),
            "subject_linear_dynamic_range_stops": float(cp.log2(cp.clip(cp.percentile(finite, 99.9), tiny, None) / cp.clip(cp.percentile(finite, 1), tiny, None))),
            "linear_source": str(Path(hdr_path).name), "linear_floor": tiny,
        })
    else:
        metrics["linear_source"] = "none: this job saved no scene-linear buffer, so only display-referred statistics are reported"
    return metrics

'''


CONTAINER_SCRIPT_WRITER = '''\
def write_container_script(path, text, producer, note):
    """Write one of the scripts a contained Kit launch runs, refusing any name that shadows a standard-library module.

    Python puts the directory of the script it is given at the front of the import path, so a file in this run's
    source directory named after a standard-library module is imported in its place by anything the interpreter
    loads afterwards. That is not a hypothetical: a helper left beside a probe under the name of a profiling module
    was imported by the standard library's own profiler, which is imported by Warp, which every Omniverse extension
    that touches geometry depends on. The launch then failed thirty seconds later with an attribute error inside an
    unrelated robotics extension and rendered nothing, and no part of that chain named the file responsible. The
    names are checked here, once, where the script is written."""
    name = Path(path).stem
    assert name not in sys.stdlib_module_names, f"the contained script {path} is named after the standard-library module {name!r}. Python places its directory first on the import path, so this file would be imported in place of that module by anything the container loads afterwards, and the failure surfaces as an unrelated error inside whichever extension imports it first"
    atomic_write_text(path, text, producer=producer, note=note)
    return Path(path)

'''


def _container_script_guard(nbk):
    # The guard lives beside atomic_write_text because that is the helper every generated script goes through, and
    # the check has to happen at the moment a name is chosen rather than when a container later fails to explain it.
    nbk.sub('print("5.1 Seeds, Logger & Artifact Registry: "',
            CONTAINER_SCRIPT_WRITER + 'print("5.1 Seeds, Logger & Artifact Registry: "')
    nbk.sub("for _n in ['LOG_PATH', 'logger', 'ARTIFACT_REGISTRY', 'REGISTRY_PATH']",
            "for _n in ['LOG_PATH', 'logger', 'ARTIFACT_REGISTRY', 'REGISTRY_PATH', 'write_container_script']")


def _metrics_helper(nbk):
    nbk.sub("def image_content_metrics(png_path):", CALIBRATED_METRICS + "def image_content_metrics(png_path):")
    nbk.sub('print("8.3.3 Image Metrics & Capture Mask Helpers: defined encode_display_host, image_content_metrics',
            'print("8.3.3 Image Metrics & Capture Mask Helpers: defined encode_display_host, calibrated_frame_metrics, image_content_metrics')


def _roughness_calibration(nbk):
    nbk.insert_before("### 7.1.6 Authored Material Library",
                      [("markdown", NDF_MD), ("code", NDF_CODE),
                       ("markdown", BRDF_PROBE_MD), ("code", BRDF_PROBE_CODE),
                       ("code", BRDF_FIT_CODE), ("code", BRDF_LOBE_FIT_CODE), ("code", BRDF_FIG_CODE)])


def _convention_and_bump(nbk):
    nbk.insert_before("### 7.1.6 Authored Material Library",
                      [("markdown", CONVENTION_MD), ("code", CONVENTION_CODE), ("code", BUMP_AMPLITUDE_CODE)])
    # The authored library moves down the numbering the two new calibration sections take.
    nbk.sub('<a id="sec7-1-6"></a>\n### 7.1.6 Authored Material Library',
            '<a id="sec7-1-8"></a>\n### 7.1.8 Authored Material Library')


BUMP_TO_NORMAL = '''def bump_to_normal(conv_row, material_name):
    """Convert one recorded bump-height map into the tangent-space normal map UsdPreviewSurface consumes, in real
    surface slope rather than in pixel differences.

    Three measured quantities make the conversion dimensional. The height field is the map's Maya luminance, which
    is what the recorded chain reads; the amplitude that turns it into a length is the bump2d node's recovered
    bumpDepth; and the surface distance one texel spans comes from the UV-to-world Jacobian measured on the meshes
    that bind this material, per texture axis, so an anisotropic mapping stays anisotropic. The output file name
    carries the hash of every one of those inputs, which is what makes the cache safe: a resume can only reuse a
    map that was derived from exactly the same bytes and the same measured scale."""
    src = DIR_MATERIALS / conv_row["dst"]
    depth = bump_depth_by_material[material_name]
    world_u, world_v = texel_scale_by_material[material_name]
    height = cp.asarray(oiio.ImageBuf(str(src)).get_pixels(oiio.FLOAT))
    weights = cp.asarray(BUMP_LUMINANCE_WEIGHTS, dtype=cp.float32)
    gray = (height[..., :3] * weights).sum(axis=2) if height.ndim == 3 and height.shape[2] >= 3 else (height if height.ndim == 2 else height[..., 0])
    rows, cols = int(gray.shape[0]), int(gray.shape[1])
    # Texels per stage unit along each texture axis: the map's own resolution divided by the world distance one
    # unit of that texture coordinate spans on the mesh.
    texels_per_unit_u = cols / max(world_u, 1e-30)
    texels_per_unit_v = rows / max(world_v, 1e-30)
    d_row, d_col = cp.gradient(gray.astype(cp.float32))
    # The renderer samples the second texture axis upward while the image is stored downward, so the row gradient
    # enters with a sign; both gradients are per texel and are converted to per unit length here.
    slope_u = depth * d_col * texels_per_unit_u * BUMP_NORMAL_STRENGTH
    slope_v = -depth * d_row * texels_per_unit_v * BUMP_NORMAL_STRENGTH
    rms_slope = float(cp.sqrt((slope_u ** 2 + slope_v ** 2).mean()))
    slope_u = cp.clip(slope_u, -BUMP_SLOPE_CLAMP, BUMP_SLOPE_CLAMP)
    slope_v = cp.clip(slope_v, -BUMP_SLOPE_CLAMP, BUMP_SLOPE_CLAMP)
    clamped_frac = float(((cp.abs(slope_u) >= BUMP_SLOPE_CLAMP) | (cp.abs(slope_v) >= BUMP_SLOPE_CLAMP)).mean())
    nx, ny, nz = -slope_u, -slope_v, cp.ones_like(slope_u)
    norm = cp.sqrt(nx * nx + ny * ny + nz * nz)
    nx, ny, nz = nx / norm, ny / norm, nz / norm
    # Mean tilt is the energy check on the derived map itself: a perturbation whose mean normal is not the
    # geometric normal biases every shading result on the surface, which is what the probe's dome pass measured
    # on a controlled slope distribution and what this measures on the real one.
    mean_normal = cp.asarray([nx.mean(), ny.mean(), nz.mean()])
    mean_tilt_deg = math.degrees(float(cp.arccos(cp.clip(mean_normal[2] / cp.linalg.norm(mean_normal), -1.0, 1.0))))
    assert rms_slope <= BUMP_RMS_SLOPE_MAX, f"the recovered bump map {conv_row['src']} on {material_name} implies an RMS surface slope of {rms_slope:.2f} against the {BUMP_RMS_SLOPE_MAX} bar; the amplitude {depth:+.6f} stage units (bumpDepth in the authoring scene's {MAYA_LINEAR_UNIT!r} converted at {MAYA_TO_STAGE_LENGTH:g} stage units per {MAYA_LINEAR_UNIT}) and the measured texel scale ({world_u:.4f} and {world_v:.4f} stage units per texture unit) do not produce a physical slope, and the derived normals would be wrong by whatever the discrepancy is"
    assert mean_tilt_deg <= NORMAL_MEAN_TILT_MAX_DEG, f"the normals derived from {conv_row['src']} on {material_name} tilt {mean_tilt_deg:.2f} deg away from the geometric normal on average, past the {NORMAL_MEAN_TILT_MAX_DEG} deg bar; the map carries a net gradient rather than texture and would shade the whole surface as if it were turned"
    encoded = cp.stack([(nx * NORMAL_RED_SIGN + 1) / 2, (ny * NORMAL_GREEN_SIGN + 1) / 2, (nz + 1) / 2], axis=2)
    fingerprint = hashlib.sha256(json.dumps({
        "source_sha256": sha256_cached(src), "bump_depth": depth, "world_per_uv": [world_u, world_v],
        "resolution": [cols, rows], "luminance_weights": BUMP_LUMINANCE_WEIGHTS, "strength": BUMP_NORMAL_STRENGTH,
        "slope_clamp": BUMP_SLOPE_CLAMP, "red_sign": NORMAL_RED_SIGN, "green_sign": NORMAL_GREEN_SIGN,
    }, sort_keys=True).encode()).hexdigest()[:12]
    dst = DIR_MATERIALS / f"{Path(conv_row['dst']).stem}_normal_{fingerprint}.png"
    stats = {"map": dst.name, "source": conv_row["src"], "material": material_name, "bump_depth": depth,
             "world_per_uv_u": world_u, "world_per_uv_v": world_v, "texels_per_unit_u": texels_per_unit_u,
             "texels_per_unit_v": texels_per_unit_v, "rms_slope": rms_slope, "clamped_texel_frac": clamped_frac,
             "mean_tilt_deg": mean_tilt_deg, "resolution": [cols, rows], "input_fingerprint": fingerprint}
    normal_map_stats[dst.name] = stats
    if dst.exists():
        print(f"normal map {dst.name} already derived from these exact inputs (fingerprint {fingerprint}); reused")
        return dst.name
    spec = oiio.ImageSpec(cols, rows, 3, oiio.FLOAT)
    buf = oiio.ImageBuf(spec)
    buf.set_pixels(oiio.ROI(0, cols, 0, rows), np.ascontiguousarray(cp.asnumpy(encoded).astype(np.float32)))
    assert buf.write(str(dst)), f"cannot write the derived normal map {dst}: {buf.geterror()}"
    record_artifact(dst, producer="7.1 textures", sources=[src, SOURCE_SCENE_ARCHIVED], note=f"tangent-space normal map derived from the recorded bump map {conv_row['src']} at the recovered amplitude {depth:+.4f} and the measured texel density {texels_per_unit_u:.1f} by {texels_per_unit_v:.1f} texels per stage unit, encoded {NORMAL_CONVENTION}")
    print(f"derived normal map {dst.name} from {conv_row['src']} ({cols}x{rows}): amplitude {depth:+.4f}, texel density {texels_per_unit_u:.1f}/{texels_per_unit_v:.1f} per stage unit, RMS slope {rms_slope:.3f}, {clamped_frac * 100:.3f}% of texels slope-clamped, mean tilt {mean_tilt_deg:.2f} deg")
    return dst.name
'''


def _material_library(nbk):
    marker = "# Author the material library from the recovered record."
    nbk.edit(marker,
             'note(f"material authoring: {len(record_by_material)} recorded shading groups against {len(stage_materials)} delivered materials; roles map {ROLE_INPUT_MAP}; eccentricity-to-roughness scale {BLINN_ECC_TO_ROUGHNESS}")',
             'note(f"material authoring: {len(record_by_material)} recorded shading groups against {len(stage_materials)} delivered materials; roles map {ROLE_INPUT_MAP}; roughness through the calibrated mapping {\', \'.join(f\'{k:.3f}->{v:.3f}\' for k, v in sorted(BLINN_ROUGHNESS_FOR_ECCENTRICITY.items()))}")\n'
             'normal_map_stats = {}')
    # The whole bump conversion is replaced: dimensional slope, measured inputs, hash-bound output name.
    old_bump = nbk.nb.cells[nbk.find(marker)].source
    start = old_bump.index("def bump_to_normal(conv_row):")
    end = old_bump.index("material_layer_path = DIR_MATERIALS")
    nbk.edit(marker, old_bump[start:end], BUMP_TO_NORMAL + "\n")
    nbk.edit(marker,
             '        surface_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(params["ec"][0]) * BLINN_ECC_TO_ROUGHNESS)\n'
             '        authored_params.append(f"roughness={float(params[\'ec\'][0]) * BLINN_ECC_TO_ROUGHNESS:.3f} (recorded eccentricity {float(params[\'ec\'][0]):.3f})")',
             '        _authored_roughness = blinn_roughness(params["ec"][0])\n'
             '        surface_shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(_authored_roughness))\n'
             '        authored_params.append(f"roughness={_authored_roughness:.3f} (recorded eccentricity {float(params[\'ec\'][0]):.3f} through the calibrated microfacet mapping, GGX width {GGX_ALPHA_FOR_ECCENTRICITY[round(float(params[\'ec\'][0]), 9)]:.4f})")')
    # Maya's Blinn weights its specular colour by the specular rolloff, which is the reflectance at normal
    # incidence; UsdPreviewSurface's specular workflow takes exactly that quantity, so the recorded rolloff stops
    # being a dropped parameter and becomes the Fresnel term it always was.
    nbk.edit(marker,
             '        surface_shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(v) for v in params["sc"]]))\n'
             '        authored_params.append(f"specularColor=({\',\'.join(f\'{float(v):.2f}\' for v in params[\'sc\'])})")',
             '        _rolloff = float(params.get("sro", [1.0])[0])\n'
             '        surface_shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(v) * _rolloff for v in params["sc"]]))\n'
             '        authored_params.append(f"specularColor=({\',\'.join(f\'{float(v) * _rolloff:.2f}\' for v in params[\'sc\'])}) (recorded colour weighted by the recorded specular rolloff {_rolloff:.2f}, which is the normal-incidence reflectance the specular workflow takes)")')
    # A recorded bump chain whose authoring-scene amplitude is zero is the scene switching the perturbation off.
    nbk.edit(marker,
             '        if target == "normal":\n            map_file = bump_to_normal(conv)\n            colorspace, out_type, in_type = "raw", "rgb", Sdf.ValueTypeNames.Normal3f',
             '        if target == "normal" and bump_depth_by_material.get(mat_name, 0.0) == 0.0:\n'
             '            audit_rows.append({"material": mat_name, "shading_group": rec["shading_group"], "role": chain["role"], "image": chain["image"], "map": "", "shader_input": "", "colorspace": "", "bound": False, "reason": "the authoring scene records a zero bump amplitude for this chain, so the perturbation is switched off at the source; converting it would ship a flat normal map and pay for a texture fetch that changes nothing", "recorded_meshes": rec["mesh_count"]})\n'
             '            continue\n'
             '        if target == "normal" and mat_name not in texel_scale_by_material:\n'
             '            audit_rows.append({"material": mat_name, "shading_group": rec["shading_group"], "role": chain["role"], "image": chain["image"], "map": "", "shader_input": "", "colorspace": "", "bound": False, "reason": "no mesh bound to this material carries usable UVs on the delivered stage, so the texel scale the conversion needs cannot be measured; the map stays unbound and the missing UVs go to the week 3 rebuild queue", "recorded_meshes": rec["mesh_count"]})\n'
             '            continue\n'
             '        if target == "normal":\n            map_file = bump_to_normal(conv, mat_name)\n            colorspace, out_type, in_type = "raw", "rgb", Sdf.ValueTypeNames.Normal3f')
    nbk.edit(marker,
             '    "eccentricity_to_roughness_scale": BLINN_ECC_TO_ROUGHNESS, "role_input_map": ROLE_INPUT_MAP,',
             '    "roughness_conversion": {"model": BLINN_ECC_MODEL, "mapping": {str(k): v for k, v in BLINN_ROUGHNESS_FOR_ECCENTRICITY.items()},\n'
             '                             "retired_identity_scale": BLINN_ECC_TO_ROUGHNESS, "report": "reports/roughness_calibration.json"},\n'
             '    "specular_conversion": "recorded specular colour weighted by the recorded specular rolloff, which is the normal-incidence reflectance UsdPreviewSurface\'s specular workflow takes",\n'
             '    "normal_conversion": {"convention": NORMAL_CONVENTION, "red_sign": NORMAL_RED_SIGN, "green_sign": NORMAL_GREEN_SIGN,\n'
             '                          "amplitude_source": f"bump2d bumpDepth recovered from {SOURCE_SCENE_ARCHIVED.name}",\n'
             '                          "length_units": {"authoring_scene_linear_unit": MAYA_LINEAR_UNIT,\n'
             '                                           "authoring_scene_unit_metres": MAYA_LINEAR_UNIT_METRES[MAYA_LINEAR_UNIT],\n'
             '                                           "stage_metres_per_unit": STAGE_METRES_PER_UNIT,\n'
             '                                           "maya_length_in_stage_units": MAYA_TO_STAGE_LENGTH,\n'
             '                                           "declared_by": "LUNI chunk of the Maya binary header and the metersPerUnit metadata of the delivered stage",\n'
             '                                           "note": "bumpDepth is a length in the authoring unit and the texel scale is a length in stage units; without this factor the derived slope is wrong by it, which the RMS-slope bar caught at exactly one hundred"},\n'
             '                          "maps": normal_map_stats},\n'
             '    "role_input_map": ROLE_INPUT_MAP,')
    nbk.edit(marker,
             'print(f"authored material library {material_layer_path.name} from the recovered record: {records_applied} of {len(record_by_material)} recorded shading groups applied',
             'print(f"normal maps derived: {len(normal_map_stats)} map(s), RMS surface slope {min((s[\'rms_slope\'] for s in normal_map_stats.values()), default=0):.3f} to {max((s[\'rms_slope\'] for s in normal_map_stats.values()), default=0):.3f}, encoded {NORMAL_CONVENTION}, each named by the hash of its own inputs so a resume cannot reuse a stale map")\n'
             'print(f"authored material library {material_layer_path.name} from the recovered record: {records_applied} of {len(record_by_material)} recorded shading groups applied')


# ------------------------------------------------------------------------------------ MDL tier
MDL_MD = '''\
<a id="sec7-1-9"></a>
### 7.1.9 MDL Tier For The Gold-Mirror And Kapton Regimes

MDL is the material language the RTX renderer and the wider Omniverse stack are built on, and the north-star scene depends on it, but every surface this run has authored so far is `UsdPreviewSurface`. That is the right interchange tier and the wrong one to draw conclusions about appearance from, because it is a simplified model that the path tracer approximates rather than the one it evaluates natively.

So the two regimes the phase actually depends on, the gold-coated mirrors and the kapton sunshield, get an MDL tier: an `OmniPBR` shader carrying the same recovered parameters and the same derived maps, authored into its own layer and onto its own pair of test plates. It is a separate layer on purpose. A material that carries both an MDL and a preview surface output lets the renderer silently pick the MDL one, which would change every other measurement in this run without saying so; keeping the tier separate makes the comparison an explicit pair of renders, which is the only form in which it is evidence.
'''

MDL_CODE = '''\
# Author the MDL tier for the two regimes the phase depends on, into its own layer, plus a four-plate pair stage
# that renders the MDL and preview-surface versions of each regime side by side under one identical light.
TEL.set_phase("7.1 textures")
_gold_keys = [s.strip().lower() for s in MDL_GOLD_MATCH.split(",")]
_kapton_keys = [s.strip().lower() for s in MDL_KAPTON_MATCH.split(",")]

def mdl_regime_of(record):
    """Regime a recorded material belongs to, from its own recorded shader name, or None when it is neither."""
    name = (record.get("shader") or "").lower()
    if any(key in name for key in _gold_keys):
        return "gold_mirror"
    if any(key in name for key in _kapton_keys):
        return "kapton_sunshield"
    return None

mdl_regime_members = collections.defaultdict(list)
for _mat_name, _rec in record_by_material.items():
    _regime = mdl_regime_of(_rec)
    if _regime is not None:
        mdl_regime_members[_regime].append(_mat_name)
for _regime in MDL_REGIME_ROLES:
    assert mdl_regime_members.get(_regime), f"no recorded material name places it in the {_regime} regime under the recorded-name match {MDL_GOLD_MATCH if _regime == 'gold_mirror' else MDL_KAPTON_MATCH}; the MDL tier would cover nothing, and the match belongs in the knob table rather than being widened silently here"

def author_omnipbr(stage, path, diffuse, roughness, metallic, diffuse_texture=None, normal_texture=None):
    """Author one OmniPBR MDL shader with the recovered parameters and return its material."""
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.SetSourceAsset(Sdf.AssetPath(MDL_MODULE), "mdl")
    shader.SetSourceAssetSubIdentifier(MDL_SUBIDENTIFIER, "mdl")
    shader.CreateInput("diffuse_color_constant", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[float(v) for v in diffuse]))
    shader.CreateInput("reflection_roughness_constant", Sdf.ValueTypeNames.Float).Set(float(roughness))
    shader.CreateInput("metallic_constant", Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput("reflection_roughness_texture_influence", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateInput("metallic_texture_influence", Sdf.ValueTypeNames.Float).Set(0.0)
    if diffuse_texture is not None:
        shader.CreateInput("diffuse_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(diffuse_texture)))
    if normal_texture is not None:
        shader.CreateInput("normalmap_texture", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(normal_texture)))
        shader.CreateInput("bump_factor", Sdf.ValueTypeNames.Float).Set(1.0)
    # The MDL surface output is a distinct terminal from the preview-surface one, which is what lets a consumer
    # choose a tier instead of being handed whichever this notebook wrote last.
    material.CreateSurfaceOutput("mdl").ConnectToSource(shader.ConnectableAPI(), "out")
    return material

mdl_layer_path = DIR_MATERIALS / "model_a_materials_mdl.usda"
mdl_stage = Usd.Stage.CreateNew(str(mdl_layer_path)) if not mdl_layer_path.exists() else Usd.Stage.Open(str(mdl_layer_path))
mdl_stage.GetRootLayer().subLayerPaths = [os.path.relpath(material_layer_path, mdl_layer_path.parent)]
mdl_stage.SetDefaultPrim(mdl_stage.OverridePrim(overlay_root_prim.GetPath()))
mdl_rows = []
_bound_maps = {r["material"]: r for r in audit_rows if r["bound"]}
for _regime, _members in sorted(mdl_regime_members.items()):
    for _mat_name in sorted(_members):
        _prim = stage_material_by_name.get(_mat_name)
        if _prim is None:
            continue
        _rec = record_by_material[_mat_name]
        _params = _rec.get("shader_parameters", {})
        _diffuse = [float(v) for v in _params.get("c", _params.get("dc", [0.5, 0.5, 0.5]))]
        _roughness = blinn_roughness(_params["ec"][0]) if "ec" in _params else MAT_ROUGHNESS
        _metallic = 1.0 if _regime == "gold_mirror" else 0.0
        _bound = _bound_maps.get(_mat_name)
        _material = author_omnipbr(mdl_stage, str(_prim.GetPath()) + "_mdl", _diffuse, _roughness, _metallic,
                                   diffuse_texture=("./" + _bound["map"]) if _bound and _bound["shader_input"] == "diffuseColor" else None,
                                   normal_texture=("./" + _bound["map"]) if _bound and _bound["shader_input"] == "normal" else None)
        mdl_rows.append({"regime": _regime, "material": _mat_name, "mdl_material": str(_material.GetPath()),
                         "diffuse": _diffuse, "roughness": _roughness, "metallic": _metallic,
                         "module": MDL_MODULE, "definition": MDL_SUBIDENTIFIER})
_uncovered = [r for r in MDL_REGIME_ROLES if not any(row["regime"] == r for row in mdl_rows)]
assert not _uncovered, f"the recorded materials name the {_uncovered} regime(s) but none of their members resolves to a material prim on this stage, so the tier would carry no surface for them: recorded members {dict((k, sorted(v)) for k, v in mdl_regime_members.items())} against {len(stage_material_by_name)} stage material(s)"
mdl_stage.GetRootLayer().Save()
record_artifact(mdl_layer_path, producer="7.1.9 MDL tier", sources=[material_layer_path, SHADING_NETWORK_JSON],
                note=f"MDL tier: {len(mdl_rows)} OmniPBR material(s) over the {len(mdl_regime_members)} regime(s) the phase depends on, carrying the same recovered parameters and derived maps as the preview-surface tier")
_mdl_diagnostics = []
with usd_diagnostic_capture(_mdl_diagnostics):
    _mdl_composed = Usd.Stage.Open(str(mdl_layer_path))
    _, _mdl_assets, _mdl_unresolved = UsdUtils.ComputeAllDependencies(Sdf.AssetPath(str(mdl_layer_path)))
# OpenUSD cannot resolve the MDL module and is not supposed to: an MDL source asset is resolved by the renderer's
# own MDL search path at render time, not by the asset resolver, so the module name is expected here and anything
# else is a genuine missing file. The pair render is what proves the renderer does resolve it.
_mdl_expected_unresolved = [str(u) for u in _mdl_unresolved if os.path.basename(str(u)) == MDL_MODULE]
_mdl_real_unresolved = [str(u) for u in _mdl_unresolved if os.path.basename(str(u)) != MDL_MODULE]
assert not _mdl_real_unresolved, f"the MDL layer leaves {len(_mdl_real_unresolved)} unresolved dependency that is not the MDL module itself: {_mdl_real_unresolved}"
assert _mdl_expected_unresolved, f"{MDL_MODULE} resolved as a USD asset, which means the layer is pointing at a file on disk rather than at the module the renderer resolves through its MDL search path; the tier would work here and nowhere else"
_mdl_shaders = [p for p in _mdl_composed.Traverse() if p.IsA(UsdShade.Shader) and UsdShade.Shader(p).GetSourceAssetSubIdentifier("mdl") == MDL_SUBIDENTIFIER]
assert len(_mdl_shaders) == len(mdl_rows), f"the composed MDL layer resolves {len(_mdl_shaders)} MDL shader(s) against the {len(mdl_rows)} authored; the layer does not compose to what it was written as"

# The pair stage: one plate per regime per tier, identical geometry and UVs, so the only difference between the
# two plates of a regime is which shading language evaluates it.
mdl_pair_path = DIR_USD / "mdl_pair_check.usda"
_pair_stage = Usd.Stage.CreateNew(str(mdl_pair_path))
UsdGeom.SetStageUpAxis(_pair_stage, UsdGeom.Tokens.z)
UsdGeom.SetStageMetersPerUnit(_pair_stage, METERS_PER_UNIT_REQUIRED)
_pair_world = UsdGeom.Xform.Define(_pair_stage, "/World")
_pair_stage.SetDefaultPrim(_pair_world.GetPrim())
UsdGeom.Scope.Define(_pair_stage, "/World/Materials")
mdl_pair_plates = []
for _slot, (_regime, _map_stem) in enumerate(zip(MDL_REGIME_ROLES, [s.strip() for s in SPOT_CHECK_MAPS])):
    _map_file = sorted(DIR_MATERIALS.glob(_map_stem + ".*"))[0]
    _representative = next(r for r in mdl_rows if r["regime"] == _regime)
    for _tier in ("preview", "mdl"):
        _name = f"{_regime}_{_tier}"
        _cx = (len(mdl_pair_plates) - 1.5) * 2.4
        _mesh = UsdGeom.Mesh.Define(_pair_stage, f"/World/Plate_{_name}")
        _mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        _mesh.CreatePointsAttr([Gf.Vec3f(_cx - 1, 0, -1), Gf.Vec3f(_cx + 1, 0, -1), Gf.Vec3f(_cx + 1, 0, 1), Gf.Vec3f(_cx - 1, 0, 1)])
        _mesh.CreateFaceVertexCountsAttr([4])
        _mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
        _mesh.CreateNormalsAttr([Gf.Vec3f(0, -1, 0)] * 4)
        _mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        _mesh.CreateExtentAttr([Gf.Vec3f(_cx - 1, 0, -1), Gf.Vec3f(_cx + 1, 0, 1)])
        UsdGeom.PrimvarsAPI(_mesh.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex).Set(
            [Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
        if _tier == "mdl":
            _material = author_omnipbr(_pair_stage, f"/World/Materials/{_name}", _representative["diffuse"],
                                       _representative["roughness"], _representative["metallic"], diffuse_texture=_map_file)
        else:
            _material = UsdShade.Material.Define(_pair_stage, f"/World/Materials/{_name}")
            _pbr = UsdShade.Shader.Define(_pair_stage, f"/World/Materials/{_name}/pbr")
            _pbr.CreateIdAttr(PREVIEW_SURFACE_ID)
            _pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(_representative["roughness"]))
            _pbr.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(float(_representative["metallic"]))
            _reader = UsdShade.Shader.Define(_pair_stage, f"/World/Materials/{_name}/stReader")
            _reader.CreateIdAttr("UsdPrimvarReader_float2")
            _reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            _reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
            _tex = UsdShade.Shader.Define(_pair_stage, f"/World/Materials/{_name}/tex")
            _tex.CreateIdAttr(UV_TEXTURE_ID)
            _tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(os.path.relpath(_map_file, mdl_pair_path.parent)))
            _tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(_reader.ConnectableAPI(), "result")
            _tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            _pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(_tex.ConnectableAPI(), "rgb")
            _material.CreateSurfaceOutput().ConnectToSource(_pbr.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(_mesh.GetPrim()).Bind(_material)
        _mesh.GetPrim().CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(f"material_plate_{_name}")
        mdl_pair_plates.append({"plate": f"/World/Plate_{_name}", "regime": _regime, "tier": _tier,
                                "map": _map_file.name, "roughness": _representative["roughness"], "metallic": _representative["metallic"]})
_pair_stage.Save()
record_artifact(mdl_pair_path, producer="7.1.9 MDL tier", sources=[mdl_layer_path], note="MDL against preview-surface pair stage: one plate per regime per shading tier, identical geometry and UVs")
mdl_tier = {"module": MDL_MODULE, "definition": MDL_SUBIDENTIFIER, "layer": str(mdl_layer_path),
            "regimes": {k: sorted(v) for k, v in mdl_regime_members.items()}, "materials": mdl_rows,
            "pair_stage": str(mdl_pair_path), "pair_plates": mdl_pair_plates,
            "composition": {"resolved_assets": [str(a) for a in _mdl_assets], "diagnostics": _mdl_diagnostics},
            "why_separate_layer": "a material carrying both an MDL and a preview-surface terminal lets the renderer pick the MDL one silently, which would change every other render in this run without saying so"}
atomic_write_text(DIR_REPORTS / "mdl_tier.json", json.dumps(mdl_tier, indent=2, default=str), producer="7.1.9 MDL tier", sources=[mdl_layer_path, mdl_pair_path])
mdl_tier_df = cudf.DataFrame(mdl_rows)
step_done("mdl_tier", materials=len(mdl_rows), regimes=len(mdl_regime_members), plates=len(mdl_pair_plates))
print(f"MDL tier authored into {mdl_layer_path.name}: {len(mdl_rows)} {MDL_SUBIDENTIFIER} material(s) from {MDL_MODULE} over " + ", ".join(f"{k} ({len(v)} material(s))" for k, v in sorted(mdl_regime_members.items())))
print(f"the tier composes cleanly ({len(_mdl_assets)} resolved asset(s), {len(_mdl_diagnostics)} diagnostic(s)) and stays out of the release stage; the {len(mdl_pair_plates)}-plate pair stage {mdl_pair_path.name} is where the two tiers are compared under one light")
display(mdl_tier_df)
'''

MDL_PAIR_MD = '''\
<a id="sec9-4-5"></a>
### 9.4.5 MDL Against Preview Surface

The pair stage renders both shading tiers of both regimes in one frame under one light, so the comparison carries no difference in illumination, exposure, geometry or sample count. Each plate is measured on its own instance mask in scene-linear radiance, and the pair is reported as the ratio between tiers per regime.

The number is not a defect either way: an `OmniPBR` MDL surface and a `UsdPreviewSurface` are different models, and the point of measuring the gap is to know how large it is before the phase's appearance conclusions are carried into a scene where MDL is what actually evaluates.
'''

MDL_PAIR_CODE = '''\
# Measure the two tiers against each other on the pair frame. Both plates of a regime are the same geometry under
# the same light, so the ratio between their scene-linear radiances is the whole difference between the tiers.
_pair_dir = DIR_CAPTURE / "mdl_pair"
_pair_hdr = sorted(_pair_dir.glob("HdrColor_f*.npy"))
_pair_seg = sorted(_pair_dir.glob("instance_id_segmentation_f*.npy"))
_pair_png = sorted(_pair_dir.glob("rgb_f*.png"))
assert _pair_hdr and _pair_seg and _pair_png, f"the MDL pair job produced no scene-linear buffer, instance mask and display frame in {_pair_dir}; the tiers cannot be compared on measured radiance"
_pair_linear = cp.asarray(np.load(str(_pair_hdr[0])))[..., :3].astype(cp.float32).mean(axis=2)
_pair_ids = np.load(str(_pair_seg[0]))
_pair_ids = _pair_ids[..., 0] if _pair_ids.ndim > 2 else _pair_ids
_pair_labels = json.loads((_pair_dir / "instance_id_segmentation_f000_labels.json").read_text()) if (_pair_dir / "instance_id_segmentation_f000_labels.json").exists() else {}
mdl_pair_rows = []
for _plate in mdl_pair_plates:
    _ids = [int(k) for k, v in _pair_labels.items() if str(v) == _plate["plate"]] if _pair_labels else []
    _mask = cp.asarray(np.isin(_pair_ids, _ids)) if _ids else None
    if _mask is None or not bool(_mask.any()):
        # Without a label sidecar the plates are located by their known layout instead, which the stage authored
        # deterministically: four equal columns, in the order the plates were written.
        _cols = _pair_linear.shape[1] // len(mdl_pair_plates)
        _index = mdl_pair_plates.index(_plate)
        _mask = cp.zeros_like(_pair_linear, dtype=bool)
        _mask[_pair_linear.shape[0] // 4: 3 * _pair_linear.shape[0] // 4,
              _index * _cols + _cols // 4: _index * _cols + 3 * _cols // 4] = True
        _located = "known plate layout (the frame carried no instance-label sidecar)"
    else:
        _located = "instance-id mask"
    _values = _pair_linear[_mask]
    mdl_pair_rows.append({**_plate, "located_by": _located, "pixels": int(_mask.sum()),
                          "linear_mean": float(_values.mean()), "linear_p50": float(cp.percentile(_values, 50)),
                          "linear_p95": float(cp.percentile(_values, 95)), "linear_std": float(_values.std())})
mdl_pair_df = cudf.DataFrame(mdl_pair_rows)
mdl_pair_report = {"frame": str(_pair_png[0]), "buffer": str(_pair_hdr[0]), "plates": mdl_pair_rows, "pairs": []}
for _regime in MDL_REGIME_ROLES:
    _preview = next(r for r in mdl_pair_rows if r["regime"] == _regime and r["tier"] == "preview")
    _mdl = next(r for r in mdl_pair_rows if r["regime"] == _regime and r["tier"] == "mdl")
    _ratio = _mdl["linear_p50"] / max(_preview["linear_p50"], 1e-12)
    mdl_pair_report["pairs"].append({"regime": _regime, "preview_linear_p50": _preview["linear_p50"],
                                     "mdl_linear_p50": _mdl["linear_p50"], "mdl_over_preview": _ratio,
                                     "stops": math.log2(max(_ratio, 1e-12)),
                                     "roughness": _preview["roughness"], "metallic": _preview["metallic"]})
    print(f"  {_regime}: preview surface {_preview['linear_p50']:.5g}, {MDL_SUBIDENTIFIER} MDL {_mdl['linear_p50']:.5g} W/m2/sr, ratio {_ratio:.3f} ({math.log2(max(_ratio, 1e-12)):+.2f} stop(s)) at roughness {_preview['roughness']:.3f} and metallic {_preview['metallic']:.1f}")
atomic_write_text(DIR_REPORTS / "mdl_pair.json", json.dumps(mdl_pair_report, indent=2, default=str),
                  producer="9.4.5 MDL pair", sources=[mdl_pair_path, DIR_REPORTS / "mdl_tier.json"])
fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.4), gridspec_kw={"width_ratios": [1.5, 1.0]})
axes[0].imshow(plt.imread(str(_pair_png[0])))
axes[0].set(xticks=[], yticks=[], title="pair frame: " + ", ".join(f"{p['regime'].replace('_', ' ')} {p['tier']}" for p in mdl_pair_plates))
_x = np.arange(len(mdl_pair_report["pairs"]))
axes[1].bar(_x - 0.18, [p["preview_linear_p50"] for p in mdl_pair_report["pairs"]], 0.34, label="UsdPreviewSurface", color="#005f8f")
axes[1].bar(_x + 0.18, [p["mdl_linear_p50"] for p in mdl_pair_report["pairs"]], 0.34, label=f"{MDL_SUBIDENTIFIER} MDL", color="#76b900")
for _i, _pair in enumerate(mdl_pair_report["pairs"]):
    axes[1].annotate(f"{_pair['stops']:+.2f} stops", (_i, max(_pair['preview_linear_p50'], _pair['mdl_linear_p50'])),
                     ha="center", va="bottom", fontsize=7.5)
axes[1].set_xticks(_x)
axes[1].set_xticklabels([p["regime"].replace("_", "\\n") for p in mdl_pair_report["pairs"]], fontsize=8)
axes[1].set(ylabel="median plate radiance (W/m2/sr)", title="measured gap between the two shading tiers")
axes[1].legend(fontsize=7.5, frameon=False)
axes[1].grid(alpha=0.3, axis="y")
fig.suptitle("MDL against UsdPreviewSurface on identical plates under one light", y=1.02)
fig.tight_layout()
save_fig(fig, "mdl_pair.png", data=mdl_pair_report, sources=[mdl_pair_path])
plt.show()
step_done("mdl_pair", regimes=len(mdl_pair_report["pairs"]), worst_stops=round(max(abs(p["stops"]) for p in mdl_pair_report["pairs"]), 3))
note("MDL against preview surface measured on identical plates: " + ", ".join(f"{p['regime']} {p['stops']:+.2f} stop(s)" for p in mdl_pair_report["pairs"]))
print(f"MDL pair reported for {len(mdl_pair_report['pairs'])} regime(s); the largest gap between the tiers is {max(abs(p['stops']) for p in mdl_pair_report['pairs']):.2f} stop(s), which is the number to carry into any scene where MDL is what evaluates")
display(mdl_pair_df)
'''


def _mdl_tier(nbk):
    nbk.insert_after("# Compose and prove the result with the resolver: the flattened release stage must resolve every dependency",
                     [("markdown", MDL_MD), ("code", MDL_CODE)])
    # One capture job renders the pair stage, in the lane that already renders the other material checks.
    nbk.sub('''    {"name": "semantic_view", "view": "semantic_debug", "stage": str(CHECK_STAGES["semantic_colors_model_a"]), "mode": "pt",''',
            '''    {"name": "mdl_pair", "view": "scientific_validation", "stage": str(mdl_pair_path), "mode": "pt", "width": RENDER_W, "height": RENDER_H, "spp": RENDER_SPP,
     "frames": 1, "camera": {"orbit_start_deg": 0, "orbit_span_deg": 0, "elev_deg": 0}, "frame_margin": FRAME_MARGIN, "frame_on": "/World",
     "annotators": ["rgb", "instance_id_segmentation", "HdrColor"], "apply_semantics": False, "phase_angle_deg": 0.0, "min_mean": 0.0},
    {"name": "semantic_view", "view": "semantic_debug", "stage": str(CHECK_STAGES["semantic_colors_model_a"]), "mode": "pt",''')
    nbk.insert_after('save_fig(fig_cu, "semantic_closeups.png"',
                     [("markdown", MDL_PAIR_MD), ("code", MDL_PAIR_CODE)])


def _factorial(nbk):
    nbk.insert_after("print(f\"MDL pair reported for {len(mdl_pair_report['pairs'])} regime(s)",
                     [("markdown", FACTORIAL_MD.replace('<a id="sec9-4-5"></a>\n### 9.4.5 Lighting Versus BRDF Attribution',
                                                        '<a id="sec9-4-6"></a>\n### 9.4.6 Lighting Versus BRDF Attribution')),
                      ("code", FACTORIAL_CODE), ("code", FACTORIAL_FIT_CODE), ("code", FACTORIAL_FIG_CODE)])
