"""w51: the annotation overlay stops casting shadows on the thing it annotates.

The safety-zone overlay draws each zone as a `UsdGeom.Sphere` at that zone's radius, centred on the model. The
spacecraft is therefore inside three closed spheres, and a path tracer treats a closed surface between a light
and a subject as exactly what it looks like. Every ray from the Sun crossed three of them, so `annotated_view`
came back with no pixel anywhere above the sunlit floor, and `turntable_annotated` was rendering the same dark
frames without anyone noticing because both jobs carried the `"min_mean": 0.0` exemption that w50 removed.

Measured with `assets/render_aov_diag.sh` on this run's own annotated stage, in the container, twice, changing
only this one attribute:

    as authored          path-traced brightest    0.9375 W/m2/sr      real time 4.74
    not casting shadows  path-traced brightest  236.375  W/m2/sr      real time 432

against a sunlit floor of 4.0057. A factor of 252, from one boolean.

The overlay is an annotation of the scene rather than part of it, so nothing in it should shadow, and the fix is
the whole overlay rather than the three spheres: the axis triad, the hero frustum and the sun vector are
occluders on the same principle and were only getting away with it by being thin. What the overlay may still do
is be seen, which is the point of drawing it, so the prims stay visible and translucent and only their shadows
go. `primvars:doNotCastShadows` is the RTX renderer's attribute for exactly this.
"""

SHADOW_OLD = '''overlay_stage.GetRootLayer().documentation = f"Annotation overlay authored by run {RUN_ID}'''
SHADOW_NEW = '''# An annotation of a scene is not a part of it, and a closed surface drawn around a subject is a shadow around
# that subject. The three zone shells enclose the spacecraft at the authored radii, so before this every ray
# from the Sun crossed all three of them and the annotated view path-traced to nothing: measured on this stage
# with assets/render_aov_diag.sh, brightest 0.9375 W/m2/sr against a 4.0057 floor as authored, and 236.375 with
# only this attribute changed. It is set over the whole overlay rather than the shells alone because the axis
# triad, the hero frustum and the sun vector occlude on the same principle and were only escaping it by being
# thin. They stay visible: what is switched off is the shadow, not the drawing.
overlay_annotation_prims = [p for p in overlay_stage.Traverse()
                            if p.GetTypeName() in ("Sphere", "Cylinder", "Mesh") and p.GetPath().HasPrefix(Sdf.Path("/World/Overlay"))]
for _annotation in overlay_annotation_prims:
    _annotation.CreateAttribute("primvars:doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
assert overlay_annotation_prims, "the overlay layer holds no drawable annotation prims, so the shells it is built from are not where this expects them"
print(f"annotation overlay: {len(overlay_annotation_prims)} prim(s) marked as casting no shadow, so the {len(zone_shell_specs)} zone shells enclosing the subject annotate it instead of shading it "
      f"(measured on this stage: path-traced brightest 0.94 W/m2/sr as authored against 236.4 with this attribute, on a {LIT_RADIANCE_FLOOR:.3f} sunlit floor)")

overlay_stage.GetRootLayer().documentation = f"Annotation overlay authored by run {RUN_ID}'''


def apply(nbk):
    nbk.sub(SHADOW_OLD, SHADOW_NEW)
