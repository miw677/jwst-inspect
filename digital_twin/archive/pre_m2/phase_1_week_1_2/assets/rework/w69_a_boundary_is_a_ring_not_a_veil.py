"""w69: the keep-out boundaries are drawn as rings at their radii instead of as enclosing translucent shells.

The safety view failed three of its checks and all three are the same object: three nested spheres enclosing
the subject, each bound to a UsdPreviewSurface at opacity 0.015. In a path tracer a surface with an opacity
below one and no thin-wall treatment is a dielectric with an index of refraction, so every one of the six
crossings between the camera and the observatory tints, refracts and scatters. The measured result is a frame
that is olive from corner to corner: the subject's contrast falls to 2.3 against a floor of 4, its edge density
to zero, and 95.6 percent of the subject's pixels differ from the unoccluded reference by more than the
overlay-difference floor, against a cap of 60. Two rounds of this notebook have already lowered the opacity and
the emission to hold this back, from 0.04 and 0.015, and the veil is still there, because opacity is not the
mechanism.

A boundary at a radius is a radius. It is drawn as three orthogonal great circles at that radius, in segments
of the same slender cylinder the axes triad and the camera frustum are already drawn with, so it occupies the
band of pixels a line occupies and cannot veil what it encloses. The shells' semantic class travels with the
rings, so the segmentation still reports them as zone geometry and the overlay-occlusion cap still has
something to measure; what it will measure is a few tenths of a percent of the subject rather than all of it.

The zone radii, their names and everything downstream of them are unchanged: this is the same three boundaries
at the same three distances, drawn as what they are.
"""

OLD = '''# Thin translucent zone shells at the authored radii; displayOpacity is only a rasterizer hint, so the shells get a real translucent UsdPreviewSurface binding. Emission stays near zero because nested shells accumulate it and would otherwise wash out the target.
UsdGeom.Scope.Define(overlay_stage, "/World/Overlay/Materials")
shell_mat = UsdShade.Material.Define(overlay_stage, "/World/Overlay/Materials/ShellMat")
shell_pbr = UsdShade.Shader.Define(overlay_stage, "/World/Overlay/Materials/ShellMat/pbr")
shell_pbr.CreateIdAttr("UsdPreviewSurface")
shell_pbr.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.2, 0.35, 0.0))
shell_pbr.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(OVERLAY_EMISSIVE, OVERLAY_EMISSIVE * 1.5, 0.0))
shell_pbr.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
shell_pbr.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(OVERLAY_OPACITY)
shell_pbr.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(0.0)
shell_mat.CreateSurfaceOutput().ConnectToSource(shell_pbr.ConnectableAPI(), "surface")
zone_shell_specs = [(cls.title().replace("_", ""), radius, cls) for cls, radius in zone_radii_units.items()]
for name, radius, cls in zone_shell_specs:
    shell = UsdGeom.Sphere.Define(overlay_stage, f"/World/Overlay/Shell{name}")
    shell.CreateRadiusAttr(float(radius))
    shell.CreateDisplayColorAttr([Gf.Vec3f(0.46, 0.72, 0.0)])
    shell.CreateDisplayOpacityAttr([OVERLAY_OPACITY])
    UsdShade.MaterialBindingAPI.Apply(shell.GetPrim()).Bind(shell_mat)
    shell.GetPrim().CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(f"annotation_{cls}")'''

NEW = '''# The keep-out boundaries, drawn at their radii as three orthogonal great circles apiece. They were enclosing
# translucent spheres, and a surface at an opacity below one is a dielectric to a path tracer rather than a
# window: six crossings between the camera and the subject tinted the safety view corner to corner, took the
# subject's contrast to 2.3 and its edge density to zero, and counted 96 percent of it as hidden behind drawn
# overlay. Lowering the opacity twice did not reach it, because the mechanism is refraction and not coverage.
# A ring occupies the pixels a line occupies, so it annotates a boundary without standing in front of one.
zone_shell_specs = [(cls.title().replace("_", ""), radius, cls) for cls, radius in zone_radii_units.items()]
ring_segments = int(ZONE_RING_SEGMENTS)
ring_planes = ((0, 1), (1, 2), (0, 2))  # the three orthogonal great circles that read as a sphere at this radius
for name, radius, cls in zone_shell_specs:
    for plane_index, (axis_a, axis_b) in enumerate(ring_planes):
        for seg_index in range(ring_segments):
            corners = []
            for step in (seg_index, seg_index + 1):
                # Around the stage origin, where the shells stood and where the axes triad stands: the zone radii
                # are authored from there, and this module changes how a boundary is drawn and nothing about where.
                angle = 2.0 * math.pi * step / ring_segments
                point = [0.0, 0.0, 0.0]
                point[axis_a] = float(radius) * math.cos(angle)
                point[axis_b] = float(radius) * math.sin(angle)
                corners.append(point)
            ring_seg = author_line(overlay_stage, f"/World/Overlay/Zone{name}Ring{plane_index}Seg{seg_index}",
                                   corners[0], corners[1], axis_len * ZONE_RING_RADIUS_FRAC, (0.46, 0.72, 0.0))
            ring_seg.GetPrim().CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(f"annotation_{cls}")
print(f"zone boundaries drawn as {len(zone_shell_specs) * len(ring_planes)} great circle(s) of {ring_segments} segment(s) at radii "
      + ", ".join(f"{radius:.1f}" for _n, radius, _c in zone_shell_specs) + " stage units, rather than as enclosing surfaces")'''

# The shells were the only consumer of these two, and a knob that decides nothing is a knob that misleads.
KNOB_OLD = '''OVERLAY_OPACITY = knob("OVERLAY_OPACITY", 0.015, float, source_note="at 0.04 the abort shell's face-on tint alone counted as drawn overlay across 43 percent of the safety subject (run 20260803T041455Z_test attributed every occluding'''
KNOB_NEW = '''ZONE_RING_SEGMENTS = knob("ZONE_RING_SEGMENTS", 96, int, units="segments per great circle", source_note="how many slender cylinders make one zone boundary ring. At 96 the chord sags 0.05 percent of the radius, which is under a pixel at the safety view's framing, so the ring reads as a circle rather than as a polygon")
ZONE_RING_RADIUS_FRAC = knob("ZONE_RING_RADIUS_FRAC", 0.004, float, units="fraction of the axes triad length", source_note="thickness of a zone boundary ring, the same as the camera frustum lines it is drawn beside")
OVERLAY_OPACITY = knob("OVERLAY_OPACITY", 0.015, float, source_note="unused since W69, when the enclosing zone shells this governed became rings: at 0.04 the abort shell's face-on tint alone counted as drawn overlay across 43 percent of the safety subject (run 20260803T041455Z_test attributed every occluding'''

PRINT_OLD = '''print(f"annotation overlay: {len(overlay_annotation_prims)} prim(s) marked as casting no shadow, so the {len(zone_shell_specs)} zone shells enclosing the subject annotate it instead of shading it'''
PRINT_NEW = '''print(f"annotation overlay: {len(overlay_annotation_prims)} prim(s) marked as casting no shadow, so the {len(zone_shell_specs)} zone boundary rings around the subject annotate it instead of shading it'''

STEP_OLD = '''step_done("check_stages", stages=len(CHECK_STAGES), zone_shells=len(zone_shell_specs))'''
STEP_NEW = '''step_done("check_stages", stages=len(CHECK_STAGES), zone_boundaries=len(zone_shell_specs))'''

SUMMARY_OLD = '''overlay carries {len(zone_shell_specs)} zone shells at the authored radii plus the hero frustum'''
SUMMARY_NEW = '''overlay carries {len(zone_shell_specs)} zone boundaries drawn as rings at the authored radii plus the hero frustum'''


def apply(nbk):
    nbk.sub(KNOB_OLD, KNOB_NEW)
    nbk.sub(OLD, NEW)
    nbk.sub(PRINT_OLD, PRINT_NEW)
    nbk.sub(STEP_OLD, STEP_NEW)
    nbk.sub(SUMMARY_OLD, SUMMARY_NEW)
