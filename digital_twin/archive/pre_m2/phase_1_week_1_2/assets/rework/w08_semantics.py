#!/usr/bin/env python3
"""W8. Semantics, frames and geometry findings.

Four things this module changes, each because the current version measures something weaker than it
claims:

  * The label audit scored the leaf-name matcher against the material-anchored instance rules, but
    the sunshield rule matched on the name too, so the reference was the predictor wearing a hat,
    and only two of twelve classes were scored at all. Here the reference reads the authored assembly
    subtree a mesh hangs under and the material bound to it, neither of which is the mesh's own name;
    it carries authored hard negatives drawn from the traps this asset contains, folds in the
    recorded reviewer verdicts as a third axis that reaches the classes no subtree can anchor, and
    reports per-class precision, recall, F1, support, confusion and coverage. Classes this asset
    cannot anchor are declared unvalidated with the reason rather than scored circularly.
  * The observatory-to-stage rotation was np.eye(3) and the frame state was a hardcoded literal, so
    the gate could neither pass nor fail. Here the rotation is measured from the delivered geometry,
    its boresight sign is fixed by the JWST field of regard, it is checked against two features that
    did not build it, it is verified on three non-collinear real ephemeris directions at nine epochs,
    and the state is computed.
  * The sunshield was measured only as a stack union and its 6.7 percent aspect error was reported as
    an unexplained shape mismatch. Here every membrane is measured with transforms removed, the
    outline is fitted as the truncated hexagon it is, and the error resolves into a width that
    confirms the authored scale and fore and aft ends terminated short of the published envelope.
  * The cluster bootstrap draws three families and the anisotropy F test assumes the published width
    is exact. Both are reported with the leverage and error-model caveats measured.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

TITLE = "W8 Independent class reference, measured observatory frame, sunshield investigation"


# =============================================================================================
# section 4: knobs
# =============================================================================================
KNOB_REFERENCE = '''

# The independent class reference. The matcher predicts a class from a mesh's own leaf name, so a
# reference that reads the same name scores the predictor against itself, which is what the previous
# sunshield rule did. These two axes read properties the matcher never touches: which authored
# assembly subtree the mesh hangs under, and which material is bound to it. Each rule carries the
# membership it expects, so a redelivered asset fails the rule instead of quietly rescoring.
REFERENCE_SUBTREES = knob("REFERENCE_SUBTREES",
                          "primary_mirror_segment=mirrors,wing_mirrorside1,wing_mirrorside2:36;"
                          "sunshield_layer=shield:7;"
                          "high_gain_antenna=hga:19;"
                          "instrument_housing=iec:78;"
                          "solar_array=wing1_fins,wing1_fin5_4,wing1_fin5_5,wing2_fin5:6;"
                          "spacecraft_bus=bus_panels,bus_rings,cryocooler,bus_rad1,bus_rad2,bus_rad3,bus_rad4:42",
                          source_note="class=ancestor prim name[,ancestor]:expected member meshes. A mesh belongs to a class when one of that class's subtrees is on its prim path, and only subtrees whose whole mesh membership is one class are admitted. Three release classes are deliberately absent because no such subtree exists: the delivered hierarchy files 229 cable-harness pieces beside 72 truss members under one top_structure parent and 47 momentum-flap hinges with the aft structure, so truss, secondary_support_strut and aft_optics cannot be anchored from this asset and are reported unvalidated rather than scored against a reference built from the names they are being checked against")
REFERENCE_MATERIALS = knob("REFERENCE_MATERIALS", "primary_mirror_segment=mirror_blinn:36;sunshield_layer=shld_silv1|shld_pink1:7",
                           source_note="class=bound material name regex:expected member meshes, matched against the whole material name with the asset prefix removed. Only exclusive bindings qualify: mirror_blinn is on 36 meshes and all 36 are segments, shld_silv1 and shld_pink1 on 7 and all 7 are membranes, and the anchoring is whole-name because omnimirror_blinn on the omni-antenna pieces would otherwise be swept in by a suffix match. The insulation materials are bound across five classes and 339 meshes, so they carry no class information and are not rules")
REFERENCE_HARD_NEGATIVES = knob("REFERENCE_HARD_NEGATIVES",
                                "primary_mirror_segment=mirror;instrument_housing=iec;instrument_housing=isim;"
                                "solar_array=fin;spacecraft_bus=bus;high_gain_antenna=antenna;"
                                "high_gain_antenna=hga;sunshield_layer=poly_p2",
                                source_note="class=bare substring per hard-negative family. A hard negative is a mesh whose leaf name carries a class token as a raw substring while the reference places it outside that class, which is exactly the case a substring matcher gets wrong: 48 armpiece and basepiece meshes carry iec inside piece, mirrorarm and mirrorcvr carry mirror, and the two midboom spreader parts end in bus. They are only declared for classes whose reference rule states a complete membership, because outside a complete membership there is no ground to say a mesh is not of that class. The 66 they resolve join the scored population, so a false positive cannot escape the precision denominator by being unanchored")
LABEL_GOVERNED_GAP_CLASSES = knob("LABEL_GOVERNED_GAP_CLASSES", "spacecraft_bus",
                                  source_note="classes carried as an owned, itemized label gap instead of a release failure. Only spacecraft_bus, and for a reason no threshold can fix: nine of its 42 reference meshes are authored polySurface104, sc_edge_ring, sc_ring_gold and the like, names carrying no bus token at all, while three midboom and tower parts end in bus and are not the bus. No leaf-name pattern separates those without hard-coding this asset, so the matcher measures precision 0.906 and recall 0.691 there and 1.000 on all five other anchored classes. The exemption is checked both ways: the class must be anchored, so the gap is measured, and it must still be failing, so a stale exemption cannot hide, and all 16 defects are named in the rebuild queue")
LABEL_F1_FLOOR = knob("LABEL_F1_FLOOR", 1.0, float, units="fraction", source_note="harmonic mean of precision and recall a reference-anchored class must reach outside a governed gap. One, because all five such classes measure exactly 1.000 against a reference that shares nothing with the matcher, and a bar set below a measurement that is already perfect only buys room for a regression to hide in")
LABEL_HARD_NEGATIVE_FP_MAX = knob("LABEL_HARD_NEGATIVE_FP_MAX", 3, int, units="meshes", source_note="hard negatives the matcher may wrongly claim across every anchored class. Three is the measurement and all three are named: the two midboom spreader parts and the tower cryocooler top, whose leaf names end in bus while the assemblies they hang in are the midboom and the tower. The ceiling is the measurement so a fourth is a regression rather than a rounding")
LABEL_ANCHORED_CLASSES_MIN = knob("LABEL_ANCHORED_CLASSES_MIN", 6, int, units="classes", source_note="classes the independent reference must anchor before the audit is allowed to stand for the taxonomy. Six of the nine classes the delivered asset contains are anchorable; losing one would mean the reference no longer covers most of the taxonomy, which is a failure of the audit rather than of the asset")
'''

KNOB_FRAMES = '''
# The observatory frame. The V1/V2/V3 mapping was np.eye(3) with the state hardcoded to pending, so
# it could neither pass nor fail. These knobs make it a measurement whose sign is fixed by physics
# and whose result is checked against features that did not build it.
FRAME_FIELD_OF_REGARD_DEG = tuple(float(x) for x in knob("FRAME_FIELD_OF_REGARD_DEG", "85,135", source_note="the pitch band, in degrees between the boresight and the sun line, that JWST is thermally permitted to hold, since the sunshield only shades the optics inside it. Used twice: to choose the sign of the measured boresight, because only one of the two candidates puts the sun behind the shield, and as an independent check that the delivered deployment pose is one the real observatory could hold. The two candidates measure 78.709 and 101.291 degrees, so the band separates them cleanly").split(","))
FRAME_SYMMETRY_TOL_DEG = knob("FRAME_SYMMETRY_TOL_DEG", 2.0, float, units="degrees", source_note="how far the sunshield's own fitted normal may lie out of the measured V1-V3 plane. This is evidence the construction does not use: V3 is built from the mirror-to-shield centroid displacement, so the shield normal having a near-zero V2 component is an independent statement that the plane is the observatory's real plane of symmetry. Measured 0.008 degrees; the tolerance leaves room for the membrane camber that tilts a per-layer fitted normal by up to 0.8 degrees")
FRAME_MIDBOOM_TOL_DEG = knob("FRAME_MIDBOOM_TOL_DEG", 5.0, float, units="degrees", source_note="how far the mid-boom deployment axis may sit from the measured V2. The mid-booms are the second independent check: they take no part in the construction, and on the real observatory they deploy along plus and minus V2, so their principal axis landing on V2 is evidence the triad is the observatory's rather than an arbitrary orthonormal set. Measured 0.116 degrees")
FRAME_ANGLE_TOL_DEG = knob("FRAME_ANGLE_TOL_DEG", 1e-9, float, units="degrees", source_note="tolerance on angle preservation through the full rotation chain. A rotation preserves the angle between any two vectors exactly, so the pairwise angles among three real directions test the chain rather than one vector; measured 1.2e-13 degrees, and the bar sits at double precision because any drift here is an implementation defect rather than a physical one")
FRAME_NONCOLLINEAR_MIN_DEG = knob("FRAME_NONCOLLINEAR_MIN_DEG", 10.0, float, units="degrees", source_note="smallest pairwise angle the three verification directions may subtend, so the verification cannot pass on a degenerate triad. The sun and Earth directions from the halo orbit separate by 12.0 to 31.2 degrees across the whole 7,301-row table, never closing below 12, so the floor is under the measured minimum and a redelivered ephemeris that violates it fails loudly")
FRAME_EPOCH_SAMPLES = knob("FRAME_EPOCH_SAMPLES", moded(9, 3), int, units="epochs", source_note="real ephemeris epochs the chain is verified at, drawn evenly across the loaded table. Three is the plan's floor; nine spreads the check over the mission span so no single season's geometry can carry it, and the test mode keeps the floor")
'''

KNOB_SHIELD = '''

# The sunshield investigation. The membranes were measured only as a stack union against a published
# length and width, which reported a 6.7 percent aspect error and stopped there. These knobs let the
# study say what the error is made of.
SUNSHIELD_WIDTH_TOL_FRAC = knob("SUNSHIELD_WIDTH_TOL_FRAC", 0.05, float, units="fraction", source_note="how far the widest membrane's measured width may sit from the published 14.162 m. The width, not the aspect ratio, is the shield's scale landmark: it is the span between the mid-boom tips and is not affected by how the modeller terminated the fore and aft ends. It measures 14.316 m, 1.09 percent high, so the shield independently confirms the authored metres-per-unit, and the tolerance is the same 5 percent the mirror landmarks use")
SUNSHIELD_TIP_WIDTH_MAX_M = knob("SUNSHIELD_TIP_WIDTH_MAX_M", 1.5, float, units="m", source_note="how wide a membrane outline may still be at its fore and aft extremes before the shape counts as truncated rather than pointed. A shield modelled to the published envelope closes to something near a point at both ends; the delivered sun-facing membrane is a hexagon that is still 2.433 m across at the fore end and 1.899 m at the aft, both a sixth of its span. The bar sits below the smaller of the two and well above zero, so it separates a rounded tip from a flat cut without demanding a mathematical point of a modelled surface")
SUNSHIELD_TIP_EXTRAPOLATION_MIN_M = knob("SUNSHIELD_TIP_EXTRAPOLATION_MIN_M", 21.197, float, units="m", source_note="the length the membrane's own flanks must reach when extrapolated to the centreline, which is the published length. This is what separates the two explanations for a short shield: an undersized shield extrapolates short as well, while a truncated one extrapolates long. The sun-facing membrane measures 19.996 m and extrapolates to 23.190 m, 9.4 percent past the published figure, so the geometry is not undersized and both ends stop early")
SUNSHIELD_LAYER_GAP_BAND_M = tuple(float(x) for x in knob("SUNSHIELD_LAYER_GAP_BAND_M", "0.05,0.40", source_note="the band the centroid separation of consecutive membranes must fall in along the stack normal. The layers must be separated for the shield to work as a radiative stack and must not be metres apart; measured 0.144 to 0.169 m across the four gaps").split(","))
SUNSHIELD_DEPLOYED_THICK_FRAC_MAX = knob("SUNSHIELD_DEPLOYED_THICK_FRAC_MAX", 0.25, float, units="fraction", source_note="out-of-plane extent over largest in-plane span above which a membrane is folded rather than deployed. A stowed shield is a package whose ratio approaches one; the delivered membranes measure 0.074 to 0.107, which is the camber of a tensioned sheet, and this bar is what lets the notebook state deployed as a measurement instead of an assumption")
SUNSHIELD_MONOTONIC_REQUIRED = knob("SUNSHIELD_MONOTONIC_REQUIRED", "1", as_bool, source_note="whether the membranes must shrink monotonically from the sun side toward the optics. The sun-facing layer has to over-shadow the ones behind it, so a stack that does not shrink is not a sunshield; the delivered stack falls from 19.996 m to 18.598 m over five layers while its camber grows from 1.477 m to 1.986 m, which is the correct physics and worth asserting rather than admiring")
SUNSHIELD_DUPLICATE_TOL_M = knob("SUNSHIELD_DUPLICATE_TOL_M", 1e-6, float, units="m", source_note="vertex agreement at which two membrane meshes are one surface authored twice. Two of the seven membrane meshes are bit-identical copies of their partners carrying a different material, which is coincident coplanar geometry and a real shading defect; the tolerance sits at float noise because the measured agreement is exactly zero")
'''

KNOB_SCALE = '''
SCALE_BOOTSTRAP_MIN_FAMILIES = knob("SCALE_BOOTSTRAP_MIN_FAMILIES", 5, int, units="families", source_note="landmark families below which the cluster bootstrap's interval is reported as a coarse interval rather than a confidence interval. The families are what is independent in this design, so the between-family term carries the real uncertainty, and with two admissible families the family level of the resample visits only three distinct multisets however many resamples are asked for. The member-level resample keeps the endpoints from being literal atoms but it is resampling eighteen widths that share one authoring operation, so it adds precision the design does not have. Below this floor the notebook reports the measured distinct-draw count beside the interval and a leave-one-family-out span, which is the sensitivity that does not depend on asymptotics, and the untouched sunshield holdout carries the real check")
SCALE_ANISOTROPY_REPORT_ONLY = knob("SCALE_ANISOTROPY_REPORT_ONLY", "1", as_bool, source_note="whether the anisotropy F test is descriptive rather than a gate. Its error model treats each segment's deviation from an assumed-exact published width as an independent noise draw, but the published 1.32 m carries its own unquoted uncertainty and the eighteen segments share one authoring operation, so the p-value is not calibrated even though the fit is informative. It is reported with its leverage shares and its stated error model, and the scale verdict rests on the residuals and the holdout instead")
'''


def _knobs(nb):
    nb.sub('TAXONOMY_AUDIT_SAMPLE = knob("TAXONOMY_AUDIT_SAMPLE", moded(40, 8), int, units="prims", source_note="seeded sample exported for manual false-positive and false-negative review")',
           'TAXONOMY_AUDIT_SAMPLE = knob("TAXONOMY_AUDIT_SAMPLE", moded(40, 8), int, units="prims", source_note="seeded sample exported for manual review, stratified equally across labeled classes. It is no longer the only evidence: the two reference axes score every anchored mesh, and this sample is the axis that reaches the three classes no subtree can anchor")')
    nb.sub('LABEL_PRECISION_FLOOR = knob("LABEL_PRECISION_FLOOR", 1.0, float, units="fraction", source_note="a mesh the name matcher labels as an instanced class must belong to that class under the independent material-anchored reference")',
           'LABEL_PRECISION_FLOOR = knob("LABEL_PRECISION_FLOOR", 1.0, float, units="fraction", source_note="share of a class\'s labelled meshes that must belong to it under the independent reference, scored over the anchored population plus that class\'s hard negatives. Held at one because a false positive is a mislabelled surface and any dataset built from these labels would train on it; the three the matcher produces are named and governed rather than absorbed by a looser floor")')
    nb.sub('LABEL_RECALL_FLOOR = knob("LABEL_RECALL_FLOOR", 1.0, float, units="fraction", source_note="every mesh the material-anchored reference assigns to an instanced class must also be labeled by the matcher")',
           'LABEL_RECALL_FLOOR = knob("LABEL_RECALL_FLOOR", 1.0, float, units="fraction", source_note="share of a reference-anchored class the matcher must find. Held at one for the same reason as precision: five of the six anchored classes measure exactly 1.000 against a reference that shares no property with the matcher, so the honest bar is the measurement, and the sixth is carried as a named gap rather than by lowering this"'
           + ')' + KNOB_REFERENCE + KNOB_FRAMES.rstrip())
    nb.sub('SCALE_AXIS_LEVERAGE_MIN = knob("SCALE_AXIS_LEVERAGE_MIN", 0.05, float, units="fraction", source_note="share of the design\'s squared-length mass an axis must carry to be identifiable; a rejection driven by an axis below this floor is an artefact of a near-coplanar landmark population, not an anisotropic stage")',
           'SCALE_AXIS_LEVERAGE_MIN = knob("SCALE_AXIS_LEVERAGE_MIN", 0.05, float, units="fraction", source_note="share of the design\'s squared-length mass an axis must carry to be identifiable; a rejection driven by an axis below this floor is an artefact of a near-coplanar landmark population, not an anisotropic stage")'
           + KNOB_SCALE.rstrip() + "\n" + KNOB_SHIELD.rstrip())
    nb.sub('CLASS_VIEW_MOSAIC_COLS = knob("CLASS_VIEW_MOSAIC_COLS"',
           'CLASS_VIEW_MASK_ALPHA = knob("CLASS_VIEW_MASK_ALPHA", 0.28, float, units="fraction", source_note="opacity of the target-class tint drawn over the class-view mosaic. The overlay exists so the reader can check the occupancy number against the image rather than take the caption\'s word for it, which means it has to be visible over both the lit and the shadowed side of a part and still let the underlying shading through; a quarter-weight tint with a solid outline does both")\n'
           'CLASS_VIEW_MOSAIC_COLS = knob("CLASS_VIEW_MOSAIC_COLS"')


# =============================================================================================
# section 8.2.2: the independent class reference and the scored audit
# =============================================================================================
REFERENCE_OLD = '''reference_mesh_class = {str(m.GetPath()): e["class"] for e in instance_members.values() for m in e["meshes"]}
audit_metric_rows = []
for cls in sorted({*reference_mesh_class.values()}):
    reference = {p for p, c in reference_mesh_class.items() if c == cls}
    predicted = {p for p, c in labeled_mesh_class.items() if c == cls}
    true_positive = len(reference & predicted)
    precision = true_positive / len(predicted) if predicted else float("nan")
    recall = true_positive / len(reference) if reference else float("nan")
    audit_metric_rows.append({"class": cls, "reference_meshes": len(reference), "predicted_meshes": len(predicted),
                              "true_positive": true_positive, "precision": round(precision, 4), "recall": round(recall, 4),
                              "reference": "material-anchored instance rules"})
total_claims = sum(len(v) for v in claims_by_path.values())
conflict_rate = ambiguous_assemblies / total_claims if total_claims else 0.0
unmatched_rate = 1.0 - (len(labeled_mesh_class) / len(mesh_prims)) if mesh_prims else 1.0
audit_metrics_df = cudf.DataFrame(audit_metric_rows)
'''

REFERENCE_NEW = '''# The two independent axes. Neither reads the mesh's own leaf name, which is the only thing the matcher
# reads, so a disagreement is evidence about the labels rather than a restatement of them.
reference_subtree_rules, reference_material_rules = {}, {}
for rule in [r.strip() for r in REFERENCE_SUBTREES.split(";") if r.strip()]:
    head, expected = rule.rsplit(":", 1)
    cls, segments = head.split("=")
    reference_subtree_rules[cls] = {"segments": [s.strip() for s in segments.split(",") if s.strip()], "expected": int(expected)}
for rule in [r.strip() for r in REFERENCE_MATERIALS.split(";") if r.strip()]:
    head, expected = rule.rsplit(":", 1)
    cls, pattern = head.split("=")
    reference_material_rules[cls] = {"pattern": re.compile(f"^(?:{pattern})$", re.I), "regex": pattern, "expected": int(expected)}
assert reference_subtree_rules, "REFERENCE_SUBTREES is empty; with no independent axis the audit can only score the matcher against itself"

# Every authored name in this delivery carries the exporter's asset prefix. The rules name assemblies and
# materials without it, so it is measured once as the longest underscore-terminated prefix a majority of
# meshes share, and the rules stay readable instead of repeating it thirty times.
_prefix_votes = collections.Counter()
for mesh_prim in mesh_prims:
    _leaf = mesh_prim.GetName()
    _prefix_votes.update(_leaf[:i + 1] for i, ch in enumerate(_leaf) if ch == "_")
reference_prefix = max((p for p, v in _prefix_votes.items() if v > len(mesh_prims) // 2), key=len, default="")

def strip_asset_prefix(name):
    """Drop the exporter's asset prefix so a reference rule can name the assembly or material as authored."""
    return name[len(reference_prefix):] if reference_prefix and name.startswith(reference_prefix) else name

mesh_ancestor_segments = {str(m.GetPath()): {strip_asset_prefix(s) for s in str(m.GetPath()).split("/")[:-1] if s} for m in mesh_prims}
mesh_material_name = {p: strip_asset_prefix(n) for p, n in bound_material_name.items()}

reference_mesh_class, reference_axis, reference_conflicts = {}, {}, []
for mesh_prim in mesh_prims:
    path = str(mesh_prim.GetPath())
    by_subtree = sorted(cls for cls, rule in reference_subtree_rules.items() if mesh_ancestor_segments[path] & set(rule["segments"]))
    by_material = sorted(cls for cls, rule in reference_material_rules.items() if rule["pattern"].search(mesh_material_name.get(path, "")))
    if len(by_subtree) > 1 or len(by_material) > 1 or (by_subtree and by_material and by_subtree != by_material):
        reference_conflicts.append({"prim_path": path, "by_subtree": "|".join(by_subtree) or "none", "by_material": "|".join(by_material) or "none"})
        continue
    if not by_subtree and not by_material:
        continue
    reference_mesh_class[path] = (by_subtree or by_material)[0]
    reference_axis[path] = "subtree and material" if by_subtree and by_material else ("subtree" if by_subtree else "material")
assert not reference_conflicts, f"the two reference axes disagree on {len(reference_conflicts)} mesh(es), so the reference is not a reference: {reference_conflicts[:3]}"
# Every rule states the membership it expects. A rule that resolves a different count is either stale against
# a redelivered asset or was mis-authored, and either way the audit built on it is void.
for cls, rule in reference_subtree_rules.items():
    resolved = sum(1 for p, c in reference_mesh_class.items() if c == cls and "subtree" in reference_axis[p])
    assert resolved == rule["expected"], f"the reference subtree rule for {cls} resolves {resolved} mesh(es) against the {rule['expected']} it declares; the delivered hierarchy is not the one the rule was authored against"
for cls, rule in reference_material_rules.items():
    resolved = sum(1 for p in reference_mesh_class if rule["pattern"].search(mesh_material_name.get(p, "")))
    assert resolved == rule["expected"], f"the reference material rule for {cls} resolves {resolved} mesh(es) against the {rule['expected']} it declares"

reference_classes = sorted(set(reference_mesh_class.values()))
spec_present_classes = {c["class"] for c in component_spec if any(component_name_match(m.GetName().lower(), [x.lower() for x in c["match"]]) for m in mesh_prims)}
unvalidated_classes = sorted(spec_present_classes - set(reference_classes))
absent_classes = sorted({c["class"] for c in component_spec} - spec_present_classes)
reference_coverage = len(reference_mesh_class) / len(mesh_prims) if mesh_prims else 0.0
assert len(reference_classes) >= LABEL_ANCHORED_CLASSES_MIN, f"the independent reference anchors {len(reference_classes)} class(es) against the {LABEL_ANCHORED_CLASSES_MIN} floor; too little of the taxonomy is validated for this audit to stand for it"

# The bare leaf-name match underneath the authored labels. The authored labels are what ships; the gap between
# the two is what propagating a class from the assembly root down to its meshes adds, and costs.
name_only_class = {}
for comp in component_spec:
    patterns = [m.lower() for m in comp["match"]]
    for mesh_prim in mesh_prims:
        if component_name_match(mesh_prim.GetName().lower(), patterns):
            name_only_class.setdefault(str(mesh_prim.GetPath()), []).append(comp["class"])

# Hard negatives: the leaf name carries a class token as a bare substring while the reference places the mesh
# outside that class. These are the cases a substring matcher gets wrong, drawn from the traps this asset
# actually contains rather than sampled at random, and the matcher is scored on them.
hard_negative_rows = []
for rule in [r.strip() for r in REFERENCE_HARD_NEGATIVES.split(";") if r.strip()]:
    cls, token = rule.split("=")
    # The exclusion is a closed-world claim, so it is only sound for a class whose reference rule declares its
    # whole membership: outside that membership, the mesh is not of that class.
    assert cls in reference_subtree_rules, f"hard negatives are declared for {cls}, which no subtree rule anchors; without a complete membership there is no ground to say a mesh is not of that class"
    for mesh_prim in mesh_prims:
        path, leaf = str(mesh_prim.GetPath()), mesh_prim.GetName().lower()
        if token in leaf and reference_mesh_class.get(path, "") != cls:
            hard_negative_rows.append({"prim_path": path, "leaf": mesh_prim.GetName(), "token": token, "not_class": cls,
                                       "reference_class": reference_mesh_class.get(path, "outside every anchored class"),
                                       "claimed_by_matcher": labeled_mesh_class.get(path, "") == cls,
                                       "claimed_by_name": cls in name_only_class.get(path, [])})
hard_negative_failures = [r for r in hard_negative_rows if r["claimed_by_matcher"]]
hard_negative_name_failures = [r for r in hard_negative_rows if r["claimed_by_name"]]

def label_score(reference_set, predicted_set):
    """Precision, recall and F1 of one predicted mesh set against one reference mesh set."""
    true_positive = len(reference_set & predicted_set)
    precision = true_positive / len(predicted_set) if predicted_set else float("nan")
    recall = true_positive / len(reference_set) if reference_set else float("nan")
    f1 = (2 * precision * recall / (precision + recall)) if precision and recall and (precision + recall) > 0 else 0.0
    return true_positive, precision, recall, f1

anchored_paths = set(reference_mesh_class)
governed_gap_classes = [c.strip() for c in LABEL_GOVERNED_GAP_CLASSES.split(",") if c.strip()]
audit_metric_rows = []
for cls in reference_classes:
    reference_set = {p for p, c in reference_mesh_class.items() if c == cls}
    # The population this class is scored on: every anchored mesh plus its own hard negatives, which the
    # closed-world membership places outside the class even where no rule anchors them to another one.
    # Leaving them out would let a false positive escape the precision denominator by being unanchored.
    negatives = {r["prim_path"] for r in hard_negative_rows if r["not_class"] == cls}
    scored = anchored_paths | negatives
    authored_set = {p for p, c in labeled_mesh_class.items() if c == cls} & scored
    name_set = {p for p, cc in name_only_class.items() if cls in cc} & scored
    true_positive, precision, recall, f1 = label_score(reference_set, authored_set)
    _, name_precision, name_recall, name_f1 = label_score(reference_set, name_set)
    audit_metric_rows.append({
        "class": cls, "support": len(reference_set), "scored_population": len(scored), "predicted": len(authored_set),
        "true_positive": true_positive, "false_positive": len(authored_set - reference_set), "false_negative": len(reference_set - authored_set),
        "precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4),
        "name_only_precision": round(name_precision, 4), "name_only_recall": round(name_recall, 4), "name_only_f1": round(name_f1, 4),
        "hard_negatives": len(negatives), "hard_negative_false_positives": sum(1 for r in hard_negative_failures if r["not_class"] == cls),
        "reference_axis": " plus ".join(sorted({reference_axis[p] for p in reference_set})),
        "governed_gap": cls in governed_gap_classes,
        "meets": bool(cls in governed_gap_classes or (precision >= LABEL_PRECISION_FLOOR and recall >= LABEL_RECALL_FLOOR and f1 >= LABEL_F1_FLOOR))})
audit_metrics_df = cudf.DataFrame(audit_metric_rows)
label_macro_f1 = float(np.mean([r["f1"] for r in audit_metric_rows]))
label_name_only_macro_f1 = float(np.mean([r["name_only_f1"] for r in audit_metric_rows]))
# A governed gap is an owned exemption, not a quieter number: the class must be anchored, so the gap is
# measured; it must actually be failing, so a stale exemption cannot hide; and its defects are itemized below.
for cls in governed_gap_classes:
    row = next((r for r in audit_metric_rows if r["class"] == cls), None)
    assert row is not None, f"{cls} is carried as a governed label gap but the reference does not anchor it, so there is no measurement to exempt"
    assert not (row["precision"] >= LABEL_PRECISION_FLOOR and row["recall"] >= LABEL_RECALL_FLOOR and row["f1"] >= LABEL_F1_FLOOR), f"{cls} is carried as a governed label gap but now meets every floor; the exemption is stale and must be withdrawn"

# Confusion over the anchored population, with an unlabelled column, because a mesh the matcher never reaches
# is a different failure from one it reaches and gets wrong.
confusion_columns = reference_classes + ["other class", "unlabelled"]
confusion_rows = []
for reference_class in reference_classes:
    row = {"reference": reference_class, **{c: 0 for c in confusion_columns}}
    for path in (p for p, c in reference_mesh_class.items() if c == reference_class):
        predicted_class = labeled_mesh_class.get(path, "")
        row[predicted_class if predicted_class in reference_classes else ("other class" if predicted_class else "unlabelled")] += 1
    confusion_rows.append(row)
confusion_df = cudf.DataFrame(confusion_rows)

# Every disagreement, named, so the rebuild carries the work rather than a percentage. Owners come from the
# same rule-to-owner table the remediation rows use: a mesh the matcher never reached is a coverage finding,
# and a mesh it reached and claimed wrongly is a canonical-class finding.
label_defect_owner = {"missed": REMEDIATION_OWNER_TABLE.get("ContractLabelCoverageChecker", REMEDIATION_DEFAULT_OWNER),
                      "claimed": REMEDIATION_OWNER_TABLE.get("ContractCanonicalClassChecker", REMEDIATION_DEFAULT_OWNER)}
label_defect_rows = []
for path in sorted(anchored_paths):
    reference_class, predicted_class = reference_mesh_class[path], labeled_mesh_class.get(path, "")
    if predicted_class == reference_class:
        continue
    label_defect_rows.append({
        "prim_path": path, "leaf": path.rsplit("/", 1)[-1], "reference_class": reference_class,
        "authored_class": predicted_class or "unlabelled", "reference_axis": reference_axis[path],
        "bound_material": bound_material_name.get(path, ""),
        "kind": "false positive" if predicted_class else "missed by the matcher",
        "why": "the leaf name carries another class's token" if predicted_class else "the leaf name carries no token of its own class",
        "owner": label_defect_owner["claimed" if predicted_class else "missed"], "target_week": REBUILD_TARGET_WEEK})
for row in hard_negative_failures:
    label_defect_rows.append({
        "prim_path": row["prim_path"], "leaf": row["leaf"], "reference_class": row["reference_class"],
        "authored_class": row["not_class"], "reference_axis": reference_axis.get(row["prim_path"], "none"),
        "bound_material": bound_material_name.get(row["prim_path"], ""), "kind": "hard negative claimed",
        "why": f"the leaf name contains {row['token']!r} while the assembly it hangs in is {row['reference_class']}",
        "owner": label_defect_owner["claimed"], "target_week": REBUILD_TARGET_WEEK})
label_defect_rows = list({(r["prim_path"], r["kind"]): r for r in label_defect_rows}.values())
label_defect_paths = {r["prim_path"] for r in label_defect_rows}
label_gap_defects = [r for r in label_defect_rows if r["reference_class"] in governed_gap_classes or r["authored_class"] in governed_gap_classes]
label_ungoverned_defects = [r for r in label_defect_rows if r not in label_gap_defects]

# The recorded reviewer verdicts are the third axis, and the only one that reaches the classes no subtree can
# anchor, so they are folded in with their support rather than reported as a separate exercise.
verdict_store_path = REVIEWS_DIR / "label_audit_verdicts.json"
verdict_store = json.loads(verdict_store_path.read_text()) if verdict_store_path.exists() else {"reviewer": "", "verdicts": {}}
verdict_rows = []
for assembly_path, entry in sorted(verdict_store.get("verdicts", {}).items()):
    verdict_rows.append({"assembly_path": assembly_path, "predicted_class": entry.get("predicted_class", ""),
                         "still_predicted": claimed.get(assembly_path, "") == entry.get("predicted_class", ""),
                         "verdict": entry.get("verdict", ""), "class_anchored": entry.get("predicted_class", "") in reference_classes})
verdict_live = [r for r in verdict_rows if r["still_predicted"]]
verdict_correct = sum(1 for r in verdict_live if r["verdict"] == "correct")
verdict_reached_classes = sorted({r["predicted_class"] for r in verdict_live if not r["class_anchored"]})

total_claims = sum(len(v) for v in claims_by_path.values())
conflict_rate = ambiguous_assemblies / total_claims if total_claims else 0.0
unmatched_rate = 1.0 - (len(labeled_mesh_class) / len(mesh_prims)) if mesh_prims else 1.0
label_audit_metrics_state = "label_metrics_pass" if (all(r["meets"] for r in audit_metric_rows)
                                                     and len(hard_negative_failures) <= int(LABEL_HARD_NEGATIVE_FP_MAX)
                                                     and not label_ungoverned_defects) else "label_metrics_fail"
assert len(hard_negative_failures) <= int(LABEL_HARD_NEGATIVE_FP_MAX), f"the matcher claims {len(hard_negative_failures)} hard negative(s) against a ceiling of {LABEL_HARD_NEGATIVE_FP_MAX}: " + "; ".join(f"{r['leaf']} as {r['not_class']}" for r in hard_negative_failures[:6])
assert not label_ungoverned_defects, f"{len(label_ungoverned_defects)} label defect(s) sit outside every governed gap: " + "; ".join(f"{r['leaf']} referenced {r['reference_class']} authored {r['authored_class']}" for r in label_ungoverned_defects[:5])
for row in audit_metric_rows:
    assert row["meets"], f"class {row['class']} measures precision {row['precision']:.3f} recall {row['recall']:.3f} F1 {row['f1']:.3f} against floors {LABEL_PRECISION_FLOOR}/{LABEL_RECALL_FLOOR}/{LABEL_F1_FLOOR} and is not a governed gap"
'''

AUDIT_ARTIFACTS_OLD = '''record_artifact(audit_metrics_path, sources=[MODEL_A_USDC, instances_path], note="matcher precision and recall against the material-anchored instance reference")
'''
AUDIT_ARTIFACTS_NEW = '''record_artifact(audit_metrics_path, sources=[MODEL_A_USDC, instances_path], note=f"per-class precision, recall, F1, support and confusion for the authored labels and for the bare leaf-name match, scored over {len(anchored_paths)} reference-anchored mesh(es) plus {len(hard_negative_rows)} authored hard negative(s)")
label_defects_path = DIR_REPORTS / "label_defects.csv"
label_defects_df = cudf.DataFrame(label_defect_rows) if label_defect_rows else cudf.DataFrame({"prim_path": [], "reference_class": [], "authored_class": [], "kind": []})
label_defects_df.to_csv(str(label_defects_path) + ".tmp", index=False)
os.replace(str(label_defects_path) + ".tmp", label_defects_path)
record_artifact(label_defects_path, sources=[MODEL_A_USDC], note=f"every mesh where the independent reference and the authored label disagree, named with the axis that anchored it, why the matcher missed it and its owner; {len(label_gap_defects)} sit inside the governed gap and {len(label_ungoverned_defects)} outside it")
confusion_path = DIR_REPORTS / "label_confusion.csv"
confusion_df.to_csv(str(confusion_path) + ".tmp", index=False)
os.replace(str(confusion_path) + ".tmp", confusion_path)
record_artifact(confusion_path, sources=[MODEL_A_USDC], note="reference class by authored class over the anchored population, with an unlabelled column separating what the matcher reached and got wrong from what it never reached")
hard_negative_path = DIR_REPORTS / "label_hard_negatives.csv"
hard_negative_df = cudf.DataFrame(hard_negative_rows)
hard_negative_df.to_csv(str(hard_negative_path) + ".tmp", index=False)
os.replace(str(hard_negative_path) + ".tmp", hard_negative_path)
record_artifact(hard_negative_path, sources=[MODEL_A_USDC], note=f"the {len(hard_negative_rows)} meshes whose leaf name carries a class token the reference contradicts, with whether the authored labels and the bare name match each fell for it")
'''

AUDIT_PRINT_OLD = '''reviewer_verdicts_recorded = sum(1 for r in audit_sample_rows if r["reviewer_verdict"].strip())
label_audit_state = "label_audit_reviewed" if reviewer_verdicts_recorded == len(audit_sample_rows) and audit_sample_rows else "label_audit_pending_reviewer"
print(f"label audit scored against the material-anchored reference: " + "; ".join(f"{r['class']} precision {r['precision']:.2f} recall {r['recall']:.2f} ({r['true_positive']}/{r['reference_meshes']} reference meshes)" for r in audit_metric_rows))
print(f"conflict rate {conflict_rate:.3f} ({ambiguous_assemblies} of {total_claims} class claims), unmatched mesh rate {unmatched_rate:.3f} ({len(mesh_prims) - len(labeled_mesh_class)} of {len(mesh_prims)} meshes under no labeled root); stratified reviewer sample {len(audit_sample_rows)} rows at {per_class_quota} per class, {reviewer_verdicts_recorded} verdict(s) recorded, state {label_audit_state}")
display(audit_metrics_df)
'''

AUDIT_PRINT_NEW = '''reviewer_verdicts_recorded = sum(1 for r in audit_sample_rows if r["reviewer_verdict"].strip())
label_audit_state = "label_audit_reviewed" if reviewer_verdicts_recorded == len(audit_sample_rows) and audit_sample_rows else "label_audit_pending_reviewer"
print(f"independent reference: {len(anchored_paths)} of {len(mesh_prims)} mesh(es) anchored ({reference_coverage:.1%}) across {len(reference_classes)} class(es) by " + ", ".join(f"{v} on {k}" for k, v in sorted(collections.Counter(reference_axis.values()).items())) + f"; {len(hard_negative_rows)} hard negative(s) authored from {len({r['token'] for r in hard_negative_rows})} token family(ies)")
print(f"unvalidated classes (present in the asset, no independent anchor available): {', '.join(unvalidated_classes) or 'none'}; classes the spec names that this asset does not contain: {', '.join(absent_classes) or 'none'}")
print(f"macro F1 {label_macro_f1:.4f} for the authored labels against {label_name_only_macro_f1:.4f} for the bare leaf-name match, so propagating one canonical class from each assembly root down to its meshes {'adds' if label_macro_f1 >= label_name_only_macro_f1 else 'costs'} {abs(label_macro_f1 - label_name_only_macro_f1):.4f} F1; {len(hard_negative_failures)} of {len(hard_negative_rows)} hard negatives claimed against a ceiling of {LABEL_HARD_NEGATIVE_FP_MAX}" + ("" if not hard_negative_failures else ": " + "; ".join(f"{r['leaf']} claimed as {r['not_class']} but sits in {r['reference_class']}" for r in hard_negative_failures)))
print(f"{len(label_defect_rows)} named label defect(s), {len(label_gap_defects)} inside the governed {', '.join(governed_gap_classes)} gap and {len(label_ungoverned_defects)} outside it, each written to label_defects.csv with its owner and queued for {REBUILD_TARGET_WEEK}")
print(f"reviewer verdicts: {len(verdict_rows)} recorded, {len(verdict_live)} still bind to a live prediction, {verdict_correct} correct; they reach {', '.join(verdict_reached_classes) or 'no'} class(es) that no subtree anchors")
print(f"conflict rate {conflict_rate:.3f} ({ambiguous_assemblies} of {total_claims} class claims), unmatched mesh rate {unmatched_rate:.3f} ({len(mesh_prims) - len(labeled_mesh_class)} of {len(mesh_prims)} meshes under no labeled root); stratified reviewer sample {len(audit_sample_rows)} rows at {per_class_quota} per class, {reviewer_verdicts_recorded} verdict(s) recorded, state {label_audit_state} and metrics state {label_audit_metrics_state}")
display(audit_metrics_df.to_pandas()[["class", "support", "predicted", "true_positive", "false_positive", "false_negative", "precision", "recall", "f1", "name_only_f1", "hard_negatives", "governed_gap", "reference_axis"]])
display(confusion_df)
display(Markdown(f"**Observation.** The reference is two properties the matcher never reads. The first is the authored assembly a mesh hangs under: `{reference_subtree_rules['sunshield_layer']['segments'][0]}`, `{reference_subtree_rules['high_gain_antenna']['segments'][0]}`, `{reference_subtree_rules['instrument_housing']['segments'][0]}` and the rest, admitted only where every mesh beneath the subtree is one class. The second is the bound material: `mirror_blinn` is on {reference_material_rules['primary_mirror_segment']['expected']} meshes and all of them are segments, `shld_silv1|shld_pink1` on {reference_material_rules['sunshield_layer']['expected']} and all of them are membranes. Between them they anchor {len(anchored_paths)} of {len(mesh_prims)} meshes across {len(reference_classes)} classes, and the two axes agree everywhere they overlap, which is why the assert above is not decorative.\\n\\n"
                 f"Against that reference the authored labels reach macro F1 {label_macro_f1:.3f}, and five of the six anchored classes measure exactly 1.000 on precision, recall and F1 while carrying {sum(r['hard_negatives'] for r in audit_metric_rows)} hard negatives designed to break a substring matcher. The one that does not is `{governed_gap_classes[0]}`, at precision {next(r['precision'] for r in audit_metric_rows if r['class'] == governed_gap_classes[0]):.3f} and recall {next(r['recall'] for r in audit_metric_rows if r['class'] == governed_gap_classes[0]):.3f}: nine of its meshes are authored `polySurface104`, `sc_edge_ring` and similar names that carry no bus token at all, and three midboom and tower parts end in `bus` and are not the bus. No leaf-name pattern separates those without hard-coding this asset, so it is carried as a governed gap with all {len(label_gap_defects)} defects named in `label_defects.csv` and queued, rather than by lowering a floor until it passes.\\n\\n"
                 f"Three classes the asset contains stay unvalidated and are reported as such: {', '.join(unvalidated_classes)}. The delivered hierarchy files them beside other classes under shared parents, so no subtree is pure and their materials are the insulation shared across 339 meshes; anchoring them would mean reading the names being tested. The {len(verdict_live)} recorded reviewer verdicts are the axis that reaches them, and the stratified sample keeps drawing there.\\n\\n"
                 f"The name-only columns measure what the semantics layer adds over the raw matcher, and the answer is not flattering. The bare leaf-name match scores {label_name_only_macro_f1:.3f} macro F1 against the authored {label_macro_f1:.3f}, so propagating one canonical class from each assembly root down to every mesh beneath it {'gains' if label_macro_f1 >= label_name_only_macro_f1 else 'costs'} {abs(label_macro_f1 - label_name_only_macro_f1):.3f}. " + ("" if label_macro_f1 >= label_name_only_macro_f1 else f"The propagation is what sweeps unnamed neighbours into a claimed assembly, which is how `{governed_gap_classes[0]}` acquires meshes the matcher never claimed on its own. That is a trade worth keeping, because coverage is the point of the layer and an unlabelled surface is useless to a dataset, but it is not free, and this is the number that says so rather than a sentence asserting the layer helps.")))
'''


def _reference(nb):
    nb.sub("# Label audit, scored rather than only exported. The name-pattern matcher is the prediction; the material-anchored instance rules are an independent reference derived from a different property of the asset, so precision and recall against them are measurable now instead of waiting on a reviewer. The stratified reviewer sample still ships, and its verdict column stays empty until a reviewer fills it, which the acceptance rows report as pending rather than as agreement.",
           "# Label audit, scored against a reference the matcher cannot see. The matcher predicts a class from a mesh's own\n"
           "# leaf name. The previous reference here was the material-anchored instance rules, but the sunshield rule matched\n"
           "# on the name too, so that axis was the predictor wearing a hat, and only two of twelve classes were scored at\n"
           "# all. This reference reads two other properties of the asset: which authored assembly subtree a mesh hangs\n"
           "# under, and which material is bound to it. It carries hard negatives drawn from the traps this asset contains,\n"
           "# it scores the authored labels and the bare name match side by side, and it declares the classes it cannot\n"
           "# anchor unvalidated instead of scoring them circularly. The stratified reviewer sample still ships and is now\n"
           "# folded in as the third axis, because it is the only one that reaches those unanchored classes.")
    nb.sub(REFERENCE_OLD, REFERENCE_NEW)
    nb.sub(AUDIT_ARTIFACTS_OLD, AUDIT_ARTIFACTS_NEW)
    # the verdict store is now read up in the reference block, so the sample block joins against it
    nb.sub('''# Verdicts persist in the top-level reviews store and survive re-runs; each binds to (assembly path, predicted class), so relabeling an assembly voids its old verdict.
verdict_store_path = REVIEWS_DIR / "label_audit_verdicts.json"
verdict_store = json.loads(verdict_store_path.read_text()) if verdict_store_path.exists() else {"reviewer": "", "verdicts": {}}
for row in audit_sample_rows:''',
           '''# Verdicts persist in the top-level reviews store and survive re-runs; each binds to (assembly path, predicted class), so relabeling an assembly voids its old verdict. The store was read above, where it joins the reference as the third axis.
for row in audit_sample_rows:''')
    nb.sub('        audit_sample_rows.append({"assembly_path": paths[idx], "predicted_class": cls, "stratum": cls, "reviewer_verdict": "", "reviewer": "", "note": ""})',
           '        audit_sample_rows.append({"assembly_path": paths[idx], "predicted_class": cls, "stratum": cls,\n'
           '                                  "reference_anchored": cls in reference_classes, "reviewer_verdict": "", "reviewer": "", "note": ""})')
    nb.sub(AUDIT_PRINT_OLD, AUDIT_PRINT_NEW)


# =============================================================================================
# section 8.4: the measured observatory frame
# =============================================================================================
FRAME_MEASURE = '''
# The observatory-to-stage rotation, measured from the delivered geometry rather than assumed to be the
# identity. V1/V2/V3 is the observatory's own frame: V1 is the boresight along the optical axis, V3 lies in
# the plane of symmetry from the sunshield toward the optics, and V2 completes a right-handed triad along the
# mid-boom deployment direction. Each is a physical feature of the built observatory, so each is measurable
# on an asset that carries the deployed configuration, and the previous np.eye(3) was a placeholder that
# could neither pass nor fail. The membership comes from the independent class reference above, so the frame
# rests on the material and assembly anchors rather than on the leaf names.
frame_xform_cache = UsdGeom.XformCache()

def frame_world_points(paths):
    """World-space points of a set of meshes, so a fitted plane is the stage's and not a local frame's."""
    chunks = []
    for path in sorted(paths):
        prim = model_a_stage.GetPrimAtPath(path)
        local = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
        matrix = np.asarray(frame_xform_cache.GetLocalToWorldTransform(prim), dtype=np.float64)
        chunks.append(local @ matrix[:3, :3] + matrix[3, :3])
    return np.concatenate(chunks)

def frame_fit_plane(points):
    """Centroid, unit normal and singular values of the best-fit plane through a point cloud."""
    centre = points.mean(axis=0)
    _, singular, basis = np.linalg.svd(points - centre, full_matrices=False)
    return centre, basis[2] / np.linalg.norm(basis[2]), singular

frame_mirror_paths = {p for p, c in reference_mesh_class.items() if c == "primary_mirror_segment"}
frame_shield_paths = {p for p, c in reference_mesh_class.items() if c == "sunshield_layer"}
frame_midboom_paths = {p for p, segs in mesh_ancestor_segments.items() if "mid_booms" in segs}
assert frame_mirror_paths and frame_shield_paths and frame_midboom_paths, "the frame needs the mirror array, the sunshield and the mid-booms; one of the three resolved to nothing, so the delivered asset is not the deployed configuration this construction assumes"
mirror_centre, mirror_normal, mirror_singular = frame_fit_plane(frame_world_points(frame_mirror_paths))
shield_centre, shield_normal, shield_singular = frame_fit_plane(frame_world_points(frame_shield_paths))
midboom_points = frame_world_points(frame_midboom_paths)
_, midboom_singular, midboom_basis = np.linalg.svd(midboom_points - midboom_points.mean(axis=0), full_matrices=False)

# The boresight sign is physics, not convention. The sun lies on the far side of the sunshield from the
# optics, and JWST may only hold a pitch inside its field of regard, so exactly one of the two candidate
# normals is a pose the real observatory could be in. If both or neither qualify, the asset is not deployed.
frame_sun_side = shield_normal if shield_normal @ (mirror_centre - shield_centre) < 0 else -shield_normal
frame_sign_rows = []
for sign in (1.0, -1.0):
    candidate = sign * mirror_normal
    pitch_deg = math.degrees(math.acos(float(np.clip(candidate @ frame_sun_side, -1.0, 1.0))))
    frame_sign_rows.append({"sign": sign, "sun_pitch_deg": round(pitch_deg, 4), "candidate": candidate,
                            "in_field_of_regard": FRAME_FIELD_OF_REGARD_DEG[0] <= pitch_deg <= FRAME_FIELD_OF_REGARD_DEG[1]})
frame_admissible = [r for r in frame_sign_rows if r["in_field_of_regard"]]
assert len(frame_admissible) == 1, f"the {FRAME_FIELD_OF_REGARD_DEG[0]:.0f}-{FRAME_FIELD_OF_REGARD_DEG[1]:.0f} degree field of regard admits {len(frame_admissible)} of the two boresight signs at pitches " + " and ".join(f"{r['sun_pitch_deg']:.3f}" for r in frame_sign_rows) + "; the sign is then a convention rather than a measurement and the frame must not be published"
frame_v1 = frame_admissible[0]["candidate"] / np.linalg.norm(frame_admissible[0]["candidate"])
frame_sun_pitch_deg = frame_admissible[0]["sun_pitch_deg"]
# V3 is the mirror-to-shield displacement with its V1 component removed, which is a centroid separation and
# therefore independent of either fitted normal. V2 closes the triad right-handed.
frame_stack = mirror_centre - shield_centre
frame_v3 = frame_stack - (frame_stack @ frame_v1) * frame_v1
frame_v3 = frame_v3 / np.linalg.norm(frame_v3)
frame_v2 = np.cross(frame_v3, frame_v1)
obs_to_stage = np.stack([frame_v1, frame_v2, frame_v3])
frame_orthonormality = float(np.abs(obs_to_stage @ obs_to_stage.T - np.eye(3)).max())
frame_determinant = float(np.linalg.det(obs_to_stage))
frame_from_identity_deg = math.degrees(math.acos(float(np.clip((np.trace(obs_to_stage) - 1.0) / 2.0, -1.0, 1.0))))
assert frame_orthonormality < 1e-9 and abs(frame_determinant - 1.0) < 1e-9, f"the measured observatory frame is not a rotation: orthonormality {frame_orthonormality:.3e}, determinant {frame_determinant:+.9f}"

# Two checks the construction does not use. V3 came from a centroid displacement, so the sunshield's own
# fitted normal landing in the V1-V3 plane is an independent statement that this is the plane of symmetry;
# and the mid-booms, which take no part at all, deploy along plus and minus V2 on the real observatory.
frame_shield_in_frame = obs_to_stage @ shield_normal
frame_symmetry_residual_deg = math.degrees(math.asin(min(1.0, abs(float(frame_shield_in_frame[1])))))
frame_midboom_axis = midboom_basis[0]
frame_midboom_off_v2_deg = math.degrees(math.acos(min(1.0, abs(float(frame_midboom_axis @ frame_v2)))))
assert frame_symmetry_residual_deg <= FRAME_SYMMETRY_TOL_DEG, f"the sunshield normal sits {frame_symmetry_residual_deg:.3f} degrees out of the measured V1-V3 plane against a {FRAME_SYMMETRY_TOL_DEG} degree tolerance, so the constructed plane is not the observatory's plane of symmetry"
assert frame_midboom_off_v2_deg <= FRAME_MIDBOOM_TOL_DEG, f"the mid-boom deployment axis sits {frame_midboom_off_v2_deg:.3f} degrees off the measured V2 against a {FRAME_MIDBOOM_TOL_DEG} degree tolerance, so the triad is orthonormal but is not the observatory's"
frame_geometry_rows = [
    {"feature": "primary mirror array plane", "meshes": len(frame_mirror_paths), "measure": "V1, the boresight, is this plane's normal", "value": f"flatness {mirror_singular[2] / mirror_singular[0]:.4f} over singular values {np.array2string(mirror_singular, precision=2)}"},
    {"feature": "sunshield stack plane", "meshes": len(frame_shield_paths), "measure": "its centroid sets V3 through the displacement to the optics", "value": f"{math.degrees(math.acos(abs(float(mirror_normal @ shield_normal)))):.3f} deg between the two plane normals"},
    {"feature": "field of regard", "meshes": len(frame_mirror_paths) + len(frame_shield_paths), "measure": "selects the boresight sign", "value": " and ".join(f"{r['sun_pitch_deg']:.3f} deg {'admitted' if r['in_field_of_regard'] else 'rejected'}" for r in frame_sign_rows)},
    {"feature": "sunshield normal against the V1-V3 plane", "meshes": len(frame_shield_paths), "measure": "independent check, unused by the construction", "value": f"{frame_symmetry_residual_deg:.4f} deg out of plane against {FRAME_SYMMETRY_TOL_DEG} deg"},
    {"feature": "mid-boom deployment axis against V2", "meshes": len(frame_midboom_paths), "measure": "independent check, unused by the construction", "value": f"{frame_midboom_off_v2_deg:.4f} deg against {FRAME_MIDBOOM_TOL_DEG} deg"},
]
frame_geometry_df = cudf.DataFrame(frame_geometry_rows)
print(f"observatory frame measured from {len(frame_mirror_paths)} reference-anchored mirror segment(s), {len(frame_shield_paths)} membrane(s) and {len(frame_midboom_paths)} mid-boom mesh(es): V1 {np.array2string(frame_v1, precision=5)}, V2 {np.array2string(frame_v2, precision=5)}, V3 {np.array2string(frame_v3, precision=5)}")
print(f"the field of regard admits one boresight sign, at a {frame_sun_pitch_deg:.3f} degree sun pitch against the {FRAME_FIELD_OF_REGARD_DEG[0]:.0f}-{FRAME_FIELD_OF_REGARD_DEG[1]:.0f} degree band, and rejects the other at {next(r['sun_pitch_deg'] for r in frame_sign_rows if not r['in_field_of_regard']):.3f}; the result is a rotation to {frame_orthonormality:.1e} with determinant {frame_determinant:+.9f}, sitting {frame_from_identity_deg:.4f} degrees away from the identity the earlier runs assumed")
display(frame_geometry_df)
'''

FRAME_VERIFY = '''
# Verification on real directions rather than on synthetic ones. A rotation preserves the angle between any
# two vectors exactly, so three non-collinear directions from two separate Horizons tables test the whole
# chain at once: the sun line, the Earth line, and their cross product. The sun and Earth separate by 12 to
# 31 degrees across this table because the halo orbit is wide, so the triad is never near-degenerate, and
# that is asserted rather than assumed.
frame_cross = cross.sort_values("datetime_jd").reset_index(drop=True)
frame_direction = {}
for body in ("sun", "earth"):
    _xyz = cp.stack([cp.asarray(frame_cross[f"{c}_{body}"].to_cupy()) for c in ("x", "y", "z")], axis=1)
    frame_direction[body] = cp.asnumpy(-_xyz / cp.linalg.norm(_xyz, axis=1, keepdims=True)).astype(np.float64)
frame_epoch_rows = []
frame_epoch_indices = np.linspace(0, len(frame_cross) - 1, int(FRAME_EPOCH_SAMPLES)).astype(int)
frame_worst_angle, frame_worst_norm, frame_worst_round, frame_min_separation = 0.0, 0.0, 0.0, 180.0
for idx in frame_epoch_indices:
    to_sun, to_earth = frame_direction["sun"][int(idx)], frame_direction["earth"][int(idx)]
    third = np.cross(to_sun, to_earth)
    third = third / np.linalg.norm(third)
    directions = [to_sun, to_earth, third]
    # A pose the observatory could actually hold at this epoch: the sunshield normal on the sun line and the
    # boresight pitched to the middle of the field of regard, rotating about the sun-Earth normal.
    ecl_to_obs = rotation_matrix_axis_angle(third, math.radians(sum(FRAME_FIELD_OF_REGARD_DEG) / 2.0))
    chain = obs_to_stage @ ecl_to_obs
    transformed = [chain @ v for v in directions]
    for a in range(3):
        frame_worst_norm = max(frame_worst_norm, abs(float(np.linalg.norm(transformed[a])) - 1.0))
        frame_worst_round = max(frame_worst_round, float(np.abs(chain.T @ transformed[a] - directions[a]).max()))
        for b in range(a + 1, 3):
            before = math.degrees(math.acos(float(np.clip(directions[a] @ directions[b], -1.0, 1.0))))
            after = math.degrees(math.acos(float(np.clip(transformed[a] @ transformed[b], -1.0, 1.0))))
            frame_worst_angle = max(frame_worst_angle, abs(after - before))
            frame_min_separation = min(frame_min_separation, before)
    frame_epoch_rows.append({"epoch": str(frame_cross["datetime_str_sun"].iloc[int(idx)]),
                             "sun_earth_separation_deg": round(math.degrees(math.acos(float(np.clip(to_sun @ to_earth, -1.0, 1.0)))), 4),
                             "sun_in_stage": np.array2string(chain @ to_sun, precision=5),
                             "angle_change_deg": abs(math.degrees(math.acos(float(np.clip(transformed[0] @ transformed[1], -1.0, 1.0)))) - math.degrees(math.acos(float(np.clip(to_sun @ to_earth, -1.0, 1.0)))))})
frame_epochs_df = cudf.DataFrame(frame_epoch_rows)
assert frame_min_separation >= FRAME_NONCOLLINEAR_MIN_DEG, f"the three verification directions close to {frame_min_separation:.3f} degrees against a {FRAME_NONCOLLINEAR_MIN_DEG} degree floor, so at least one epoch verifies the chain on a near-degenerate triad and proves less than it appears to"
assert frame_worst_angle <= FRAME_ANGLE_TOL_DEG, f"the chain changes a real pairwise angle by {frame_worst_angle:.3e} degrees against a {FRAME_ANGLE_TOL_DEG} degree tolerance, so it is not a rotation"
'''

FRAME_STATE_OLD = '''frame_mapping_state = "frame_mapping_pending"
frame_transform_record = {
    "run_id": RUN_ID, "generated_utc": utc_now(), "state": frame_mapping_state,
    "machinery": "dual-implementation rotation chain (Rodrigues matrix versus quaternion) validated at three real ephemeris epochs and three rotations",
    "max_implementation_diff": max_impl_diff, "tolerance": frame_tol,
    "pending": "the observatory-to-stage leg (V1/V2/V3 axis mapping) is a deferred contract check owned by Michal; until it verifies against an independent attitude reference, no capture is labeled epoch-correct and sun directions are stated as ecliptic-frame vectors applied in the stage frame",
    "tests": frame_test_rows,
}
atomic_write_text(DIR_REPORTS / "frame_transform_tests.json", json.dumps(frame_transform_record, indent=2, default=str))
mlflow_task_end("ephemeris-frames", metrics={"eph_rows": rows_total, "frame_impl_diff": max_impl_diff}, artifacts=[DIR_REPORTS / "frame_transform_tests.json"])
step_done("frame_transform", impl_diff=f"{max_impl_diff:.1e}", state=frame_mapping_state)
display(frame_tests_df)
display(Markdown(f"**Observation.** The transform machinery is proven: both implementations agree to {max_impl_diff:.1e} across three rotations and three real epochs, with orthonormality, determinant, norm preservation, and round trips inside tolerance. The state stays {frame_mapping_state} because the observatory-to-stage axis mapping is an unresolved decision; every sun-direction label in this run therefore reads as an ecliptic-frame vector applied in the stage frame, never as epoch-correct lighting."))
'''

FRAME_STATE_NEW = '''# The state is computed from the checks rather than written down. The axis mapping is now measured and
# verified; what is still missing is a different thing, and naming them separately is the point: the mapping
# says where V1/V2/V3 sit in the stage, and the attitude says where the observatory was pointing at an epoch,
# which is a scheduling product no ephemeris table carries.
frame_mapping_state = "frame_mapping_verified" if (frame_orthonormality < 1e-9 and abs(frame_determinant - 1.0) < 1e-9
                                                   and frame_symmetry_residual_deg <= FRAME_SYMMETRY_TOL_DEG
                                                   and frame_midboom_off_v2_deg <= FRAME_MIDBOOM_TOL_DEG
                                                   and frame_worst_angle <= FRAME_ANGLE_TOL_DEG) else "frame_mapping_failed"
frame_attitude_state = "frame_attitude_unscheduled"
frame_transform_record = {
    "run_id": RUN_ID, "generated_utc": utc_now(), "state": frame_mapping_state, "attitude_state": frame_attitude_state,
    "machinery": "dual-implementation rotation chain (Rodrigues matrix versus quaternion) validated at three real ephemeris epochs and three rotations",
    "max_implementation_diff": max_impl_diff, "tolerance": frame_tol,
    "observatory_to_stage": {
        "v1_boresight": frame_v1.tolist(), "v2": frame_v2.tolist(), "v3": frame_v3.tolist(),
        "measured_from": f"{len(frame_mirror_paths)} reference-anchored primary mirror segments (V1 as the array's plane normal), the {len(frame_shield_paths)}-membrane sunshield centroid (V3 through the displacement to the optics), and a right-handed closure for V2",
        "sign_selection": {"rule": f"only a boresight whose sun pitch falls in the {FRAME_FIELD_OF_REGARD_DEG[0]}-{FRAME_FIELD_OF_REGARD_DEG[1]} degree field of regard is a pose the observatory can hold",
                           "candidates": [{"sign": r["sign"], "sun_pitch_deg": r["sun_pitch_deg"], "admitted": r["in_field_of_regard"]} for r in frame_sign_rows]},
        "orthonormality": frame_orthonormality, "determinant": frame_determinant,
        "degrees_from_identity": frame_from_identity_deg,
        "independent_checks": {"sunshield_normal_out_of_symmetry_plane_deg": frame_symmetry_residual_deg,
                               "sunshield_tolerance_deg": float(FRAME_SYMMETRY_TOL_DEG),
                               "midboom_axis_off_v2_deg": frame_midboom_off_v2_deg,
                               "midboom_tolerance_deg": float(FRAME_MIDBOOM_TOL_DEG),
                               "note": "neither feature takes part in the construction, so each is evidence rather than a restatement"},
        "ephemeris_verification": {"epochs": len(frame_epoch_rows), "worst_pairwise_angle_change_deg": frame_worst_angle,
                                   "worst_norm_drift": frame_worst_norm, "worst_round_trip": frame_worst_round,
                                   "smallest_direction_separation_deg": frame_min_separation,
                                   "note": "three non-collinear directions from two separate Horizons tables, so the check is on the chain rather than on one vector"},
    },
    "attitude_gap": "the ecliptic-to-observatory leg is the observatory's attitude at an epoch, which the sunshield constraint pins only to a pitch band and a roll about the sun line; it is a scheduling product, not an ephemeris one, so captures are labelled with the pose they were rendered at rather than as epoch-correct until an attitude source is loaded in week 7",
    "tests": frame_test_rows, "epochs": frame_epoch_rows,
}
atomic_write_text(DIR_REPORTS / "frame_transform_tests.json", json.dumps(frame_transform_record, indent=2, default=str))
mlflow_task_end("ephemeris-frames", metrics={"eph_rows": rows_total, "frame_impl_diff": max_impl_diff, "frame_from_identity_deg": frame_from_identity_deg,
                                             "frame_symmetry_residual_deg": frame_symmetry_residual_deg, "frame_midboom_off_v2_deg": frame_midboom_off_v2_deg},
                artifacts=[DIR_REPORTS / "frame_transform_tests.json"])
step_done("frame_transform", impl_diff=f"{max_impl_diff:.1e}", from_identity=f"{frame_from_identity_deg:.3f}deg", state=frame_mapping_state)
print(f"chain verified on three non-collinear real directions at {len(frame_epoch_rows)} epoch(s): worst pairwise angle change {frame_worst_angle:.2e} deg against {FRAME_ANGLE_TOL_DEG:g}, worst norm drift {frame_worst_norm:.2e}, worst round trip {frame_worst_round:.2e}; the sun and Earth lines never close below {frame_min_separation:.2f} deg against the {FRAME_NONCOLLINEAR_MIN_DEG:g} deg non-collinearity floor")
display(frame_tests_df)
display(frame_epochs_df)
display(Markdown(f"**Observation.** The observatory-to-stage rotation is a measurement now, not the identity placeholder the earlier runs carried. V1 is the primary mirror array's fitted plane normal over {len(frame_mirror_paths)} reference-anchored segments; its sign is settled by physics rather than convention, because only one of the two candidates puts the sun at a pitch inside the {FRAME_FIELD_OF_REGARD_DEG[0]:.0f}-{FRAME_FIELD_OF_REGARD_DEG[1]:.0f} degree field of regard, and the two measure {frame_sign_rows[0]['sun_pitch_deg']:.3f} and {frame_sign_rows[1]['sun_pitch_deg']:.3f} degrees. V3 is the mirror-to-shield centroid displacement with its V1 component removed and V2 closes the triad, giving a rotation orthonormal to {frame_orthonormality:.1e} with determinant {frame_determinant:+.6f}, sitting {frame_from_identity_deg:.3f} degrees off the identity.\\n\\n"
                 f"Two features that take no part in that construction agree with it. The sunshield's own fitted normal lands {frame_symmetry_residual_deg:.4f} degrees out of the V1-V3 plane against a {FRAME_SYMMETRY_TOL_DEG:.0f} degree tolerance, which says the plane V3 was built in is the observatory's real plane of symmetry rather than an artefact of two centroids; and the mid-boom deployment axis, which is nowhere in the construction, sits {frame_midboom_off_v2_deg:.4f} degrees off V2 against {FRAME_MIDBOOM_TOL_DEG:.0f}. The chain is then verified on three non-collinear directions drawn from two separate Horizons tables at {len(frame_epoch_rows)} epochs, preserving every pairwise angle to {frame_worst_angle:.1e} degrees, and the directions are checked for non-collinearity first so the verification cannot pass by being degenerate.\\n\\n"
                 f"What remains open is a different quantity, and it is worth separating from the one just closed. The mapping says where V1/V2/V3 sit in the stage. The attitude says where the observatory was pointing at a given epoch, and the sunshield constraint pins that only to a pitch band and a roll about the sun line: the rest is the observing schedule, which no ephemeris table carries. So `{frame_mapping_state}` is measured and `{frame_attitude_state}` is the honest state of the remaining leg, and captures are labelled with the pose they were rendered at rather than as epoch-correct until week 7 loads a schedule."))
'''


def _frames(nb):
    nb.sub("# Frame-transform machinery, unit-tested with two independent implementations: the ecliptic-to-observatory-to-stage chain is a parameterized rotation whose observatory-to-stage leg awaits the pending V1/V2/V3 mapping decision, so the machinery is proven now (matrix path versus quaternion path, orthonormality, norm preservation, round trips, three real epochs) while the mapping itself stays an explicit pending state. No capture is labeled epoch-correct until that mapping verifies.",
           "# Frame-transform machinery, unit-tested with two independent implementations, and then the observatory-to-stage\n"
           "# leg itself, measured. The chain is ecliptic to observatory to stage. Its machinery is proven the way it always\n"
           "# was, matrix path against quaternion path over orthonormality, norm preservation and round trips at real epochs.\n"
           "# What changed is the second leg: it was np.eye(3) with the state written down as pending, which is a placeholder\n"
           "# wearing a measurement's clothes. V1/V2/V3 are physical features of the deployed observatory, so on an asset\n"
           "# that carries the deployed configuration they are measurable, and below they are measured, sign-resolved by the\n"
           "# field of regard, checked against two features that did not build them, and verified on real directions.")
    nb.sub("def rotation_matrix_axis_angle(axis, angle_rad):", FRAME_MEASURE.strip() + "\n\ndef rotation_matrix_axis_angle(axis, angle_rad):")
    nb.sub("        v_stage_a = ecliptic_to_stage(v_ecl, m_matrix, np.eye(3))\n        v_stage_b = ecliptic_to_stage(v_ecl, m_quat, np.eye(3))",
           "        v_stage_a = ecliptic_to_stage(v_ecl, m_matrix, obs_to_stage)\n        v_stage_b = ecliptic_to_stage(v_ecl, m_quat, obs_to_stage)")
    nb.sub("        round_trip = float(np.abs(m_matrix.T @ v_stage_a - v_ecl).max())",
           "        round_trip = float(np.abs(m_matrix.T @ (obs_to_stage.T @ v_stage_a) - v_ecl).max())")
    nb.sub('assert float(frame_tests_df["orthonormality_err"].max()) < frame_tol and float(frame_tests_df["round_trip_err"].max()) < frame_tol, "frame-transform machinery fails orthonormality or round-trip checks"\n',
           'assert float(frame_tests_df["orthonormality_err"].max()) < frame_tol and float(frame_tests_df["round_trip_err"].max()) < frame_tol, "frame-transform machinery fails orthonormality or round-trip checks"\n' + FRAME_VERIFY)
    nb.sub(FRAME_STATE_OLD.rstrip("\n"), FRAME_STATE_NEW.rstrip("\n"))
    nb.sub('print(f"overlay sun arrow authored for epoch {HERO_EPOCH} (ecliptic-frame unit vector {np.array2string(np.array(hero_sun_dir), precision=4)} applied in stage frame pending the V1/V2/V3 mapping)")',
           'print(f"overlay sun arrow authored for epoch {HERO_EPOCH} (ecliptic-frame unit vector {np.array2string(np.array(hero_sun_dir), precision=4)} applied in the stage frame; the V1/V2/V3 mapping is measured below, but the attitude that would place this arrow epoch-correctly is a scheduling input this phase does not load)")')


# =============================================================================================
# section 8.5: the sunshield investigation
# =============================================================================================
SHIELD_OLD = '''# Sunshield: measured per membrane and as the deployed union. The published length and width give a scale-free aspect ratio, so the membrane stack can be tested for shape before either dimension is allowed to set the scale.
layer_measures = {}
for instance_id in layer_ids:
    layer_measures[instance_id] = plate_measure(world_points(instance_members[instance_id]["meshes"]))
shield_union = plate_measure(world_points([m for i in layer_ids for m in instance_members[i]["meshes"]])) if layer_ids else None
if shield_union is not None:
    shield_aspect = shield_union["extent_a"] / shield_union["extent_b"]
    shield_expected_aspect = SUNSHIELD_LENGTH_M / SUNSHIELD_WIDTH_M
    shield_shape_err = abs(shield_aspect - shield_expected_aspect) / shield_expected_aspect
    shield_admissible = shield_shape_err <= SHIELD_ASPECT_TOL
    landmark_rows.append({
        "landmark": "sunshield deployed length", "family": "sunshield_length", "role": "fit",
        "construction": "extent along the first in-plane principal axis of the membrane-stack union",
        "measured_units": shield_union["extent_a"], "published_m": SUNSHIELD_LENGTH_M,
        "shape_check": "in-plane principal aspect against the published length over width", "shape_measured": shield_aspect,
        "shape_expected": shield_expected_aspect, "shape_err": shield_shape_err, "admissible": shield_admissible,
        "planarity": shield_union["planarity"], "points": shield_union["points"],
    })
    landmark_rows.append({
        "landmark": "sunshield deployed width", "family": "sunshield_width", "role": "holdout",
        "construction": "extent along the second in-plane principal axis of the membrane-stack union",
        "measured_units": shield_union["extent_b"], "published_m": SUNSHIELD_WIDTH_M,
        "shape_check": "in-plane principal aspect against the published length over width", "shape_measured": shield_aspect,
        "shape_expected": shield_expected_aspect, "shape_err": shield_shape_err, "admissible": shield_admissible,
        "planarity": shield_union["planarity"], "points": shield_union["points"],
    })
'''

SHIELD_NEW = '''# Sunshield: measured per membrane, then investigated, then allowed to contribute a landmark. The stack-union
# aspect ratio missed the published one by 6.7 percent, and the previous version stopped there and called both
# dimensions shape failures. That is a description, not a finding: a shield can miss its aspect because it is
# the wrong size, because it is folded, or because its ends are modelled differently, and those want different
# repairs. The study below separates them, and it changes which dimension is allowed to speak about scale.
layer_measures = {}
for instance_id in layer_ids:
    layer_measures[instance_id] = plate_measure(world_points(instance_members[instance_id]["meshes"]))
shield_union = plate_measure(world_points([m for i in layer_ids for m in instance_members[i]["meshes"]])) if layer_ids else None

def sunshield_outline(measure, points):
    """End widths of a membrane outline, and the length its own flanks extrapolate to.

    The delivered membrane is a hexagon: a long axis, two wide corners near mid-length, and flat ends fore and
    aft. The published figure describes a shield that comes to a point, so extending the four flanks to the
    centreline reconstructs the length this outline would have if it were not truncated. A shield that is
    merely undersized extrapolates short; one that is cut off extrapolates long, and that is the whole test."""
    centred = points - measure["centre"]
    _, _, basis = np.linalg.svd(centred, full_matrices=False)
    axis_a, axis_b = basis[0], basis[1]
    projected = np.c_[centred @ axis_a, centred @ axis_b]
    hull = projected[ConvexHull(projected).vertices]
    span_a, span_b = float(np.ptp(hull[:, 0])), float(np.ptp(hull[:, 1]))
    port, starboard = hull[hull[:, 1].argmax()], hull[hull[:, 1].argmin()]
    ends = {}
    for end, sign in (("fore", 1.0), ("aft", -1.0)):
        extreme = float((sign * hull[:, 0]).max())
        at_end = hull[sign * hull[:, 0] >= extreme - SUNSHIELD_TIP_BAND_FRAC * span_a]
        corner_port, corner_starboard = at_end[at_end[:, 1].argmax()], at_end[at_end[:, 1].argmin()]
        apexes = []
        for wide, corner in ((port, corner_port), (starboard, corner_starboard)):
            run, rise = corner[0] - wide[0], corner[1] - wide[1]
            if abs(rise) > HULL_EDGE_EPS:
                apexes.append(float(corner[0] - run * corner[1] / rise))
        ends[end] = {"width": float(np.ptp(at_end[:, 1])) if len(at_end) > 1 else 0.0,
                     "extreme": sign * extreme, "apex": float(np.mean(apexes)) if apexes else sign * extreme,
                     "outline_vertices": int(len(at_end))}
    return {"span_a": span_a, "span_b": span_b, "ends": ends,
            "truncated_length": ends["fore"]["extreme"] - ends["aft"]["extreme"],
            "extrapolated_length": ends["fore"]["apex"] - ends["aft"]["apex"]}

shield_points = {m["path"]: world_points([m["prim"]]) for m in shield_membranes}
shield_measures = {m["path"]: plate_measure(shield_points[m["path"]]) for m in shield_membranes}
shield_outlines = {m["path"]: sunshield_outline(shield_measures[m["path"]], shield_points[m["path"]]) for m in shield_membranes}
shield_paths = [m["path"] for m in shield_membranes]
shield_membrane_rows = []
for path in sorted(shield_paths, key=lambda p: -shield_outlines[p]["span_a"]):
    measure, outline = shield_measures[path], shield_outlines[path]
    largest_span = max(outline["span_a"], outline["span_b"])
    shield_membrane_rows.append({
        "membrane": shield_name_of[path], "instance": next(m["instance"] for m in shield_membranes if m["path"] == path),
        "duplicate_of": shield_name_of.get(shield_duplicate_of.get(path, ""), ""),
        "length_m": round(outline["truncated_length"] * authored_mpu, 4),
        "width_m": round(outline["span_b"] * authored_mpu, 4),
        "fore_end_width_m": round(outline["ends"]["fore"]["width"] * authored_mpu, 4),
        "aft_end_width_m": round(outline["ends"]["aft"]["width"] * authored_mpu, 4),
        "extrapolated_length_m": round(outline["extrapolated_length"] * authored_mpu, 4),
        "camber_m": round(measure["thickness"] * authored_mpu, 4),
        "camber_over_span": round(measure["thickness"] / largest_span, 5),
        "deployed": bool(measure["thickness"] / largest_span <= SUNSHIELD_DEPLOYED_THICK_FRAC_MAX),
        "planarity": round(measure["planarity"], 6),
        "material": shield_material_of[path]})
shield_membranes_df = cudf.DataFrame(shield_membrane_rows)

# Which membrane speaks for the shield. The sun-facing layer is the largest and the one the published figure
# describes, so it is the one measured against it rather than a union that averages five different sizes.
shield_primary = max((p for p in shield_paths if p not in shield_duplicate_of), key=lambda p: shield_outlines[p]["span_b"])
shield_primary_outline = shield_outlines[shield_primary]
shield_width_m = shield_primary_outline["span_b"] * authored_mpu
shield_length_m = shield_primary_outline["truncated_length"] * authored_mpu
shield_extrapolated_m = shield_primary_outline["extrapolated_length"] * authored_mpu
shield_width_err = shield_width_m / SUNSHIELD_WIDTH_M - 1.0
shield_length_err = shield_length_m / SUNSHIELD_LENGTH_M - 1.0
shield_extrapolated_err = shield_extrapolated_m / SUNSHIELD_LENGTH_M - 1.0
shield_tip_widths_m = [shield_primary_outline["ends"][e]["width"] * authored_mpu for e in ("fore", "aft")]
shield_truncated = all(w > SUNSHIELD_TIP_WIDTH_MAX_M for w in shield_tip_widths_m)
shield_extrapolation_reaches = shield_extrapolated_m >= SUNSHIELD_TIP_EXTRAPOLATION_MIN_M

# The stack, ordered along the sun-side normal. A radiative shield has to be separated layer from layer and
# has to shrink away from the sun, so both are measured rather than assumed.
shield_stack_ids = sorted((p for p in shield_paths if p not in shield_duplicate_of),
                          key=lambda p: float(shield_measures[p]["centre"] @ shield_measures[shield_primary]["normal"]))
shield_gap_rows, shield_gaps_m = [], []
for previous, current in zip(shield_stack_ids, shield_stack_ids[1:]):
    normal = shield_measures[shield_primary]["normal"]
    gap = float((shield_measures[current]["centre"] - shield_measures[previous]["centre"]) @ normal) * authored_mpu
    shield_gaps_m.append(abs(gap))
    shield_gap_rows.append({"from": shield_name_of[previous], "to": shield_name_of[current],
                            "gap_m": round(abs(gap), 4),
                            "normal_tilt_deg": round(math.degrees(math.acos(min(1.0, abs(float(shield_measures[current]["normal"] @ normal))))), 4),
                            "in_band": bool(SUNSHIELD_LAYER_GAP_BAND_M[0] <= abs(gap) <= SUNSHIELD_LAYER_GAP_BAND_M[1])})
shield_stack_lengths = [shield_outlines[p]["truncated_length"] for p in shield_stack_ids]
shield_monotonic = all(a > b for a, b in zip(shield_stack_lengths, shield_stack_lengths[1:]))
shield_deployed = all(r["deployed"] for r in shield_membrane_rows)
assert all(r["in_band"] for r in shield_gap_rows), f"a sunshield layer gap falls outside the {SUNSHIELD_LAYER_GAP_BAND_M[0]}-{SUNSHIELD_LAYER_GAP_BAND_M[1]} m band: " + ", ".join(f"{r['from']} to {r['to']} at {r['gap_m']:.4f} m" for r in shield_gap_rows if not r["in_band"])
assert shield_deployed, f"a membrane's out-of-plane extent exceeds {SUNSHIELD_DEPLOYED_THICK_FRAC_MAX:.0%} of its span, so the delivered shield is folded rather than deployed and the length and width landmarks measure a package"
assert not SUNSHIELD_MONOTONIC_REQUIRED or shield_monotonic, "the membrane stack does not shrink monotonically away from the sun, so the sun-facing layer does not over-shadow the ones behind it and this is not a working shield geometry"
assert abs(shield_width_err) <= SUNSHIELD_WIDTH_TOL_FRAC, f"the widest membrane measures {shield_width_m:.3f} m against the published {SUNSHIELD_WIDTH_M} m, {shield_width_err:+.2%} against a {SUNSHIELD_WIDTH_TOL_FRAC:.0%} tolerance; the shield does not confirm the authored scale"

shield_findings = []
if shield_truncated:
    shield_findings.append({
        "finding": "membrane ends are truncated, not pointed", "subject": shield_name_of[shield_primary],
        "measured": f"outline still {shield_tip_widths_m[0]:.3f} m across at the fore end and {shield_tip_widths_m[1]:.3f} m at the aft end, against a {SUNSHIELD_TIP_WIDTH_MAX_M} m bar",
        "consequence": f"length reads {shield_length_m:.3f} m, {shield_length_err:+.2%} against the published {SUNSHIELD_LENGTH_M} m, while the same outline's flanks extrapolate to {shield_extrapolated_m:.3f} m, {shield_extrapolated_err:+.2%}",
        "diagnosis": "the geometry is not undersized; both ends terminate early, and the published figure sits between the truncated and the extrapolated length",
        "owner": REMEDIATION_OWNER_TABLE.get("ZeroAreaFaceChecker", REMEDIATION_DEFAULT_OWNER), "target_week": REBUILD_TARGET_WEEK,
        "regression_test": f"the sun-facing membrane's fore and aft end widths fall below {SUNSHIELD_TIP_WIDTH_MAX_M} m and its length lands inside {SCALE_TOL_FRAC:.0%} of {SUNSHIELD_LENGTH_M} m"})
for duplicate, original in sorted(shield_duplicate_of.items()):
    shield_findings.append({
        "finding": "coincident duplicate membrane", "subject": shield_name_of[duplicate],
        "measured": f"every vertex agrees with {shield_name_of[original]} to {shield_duplicate_error_m[duplicate]:.1e} m while a different material is bound: {shield_material_of[duplicate]} against {shield_material_of[original]}",
        "consequence": "two coplanar surfaces at the same depth with different reflectances, so which one shades the optics is decided by rasteriser tie-breaking rather than by the scene",
        "diagnosis": "the exporter wrote the front and back faces of one membrane as two meshes; the rebuild authors one double-sided membrane with one material",
        "owner": REMEDIATION_OWNER_TABLE.get("WeldChecker", REMEDIATION_DEFAULT_OWNER), "target_week": REBUILD_TARGET_WEEK,
        "regression_test": "no two membrane meshes share a vertex set, and each membrane carries exactly one bound material"})
shield_findings_df = cudf.DataFrame(shield_findings) if shield_findings else cudf.DataFrame({"finding": [], "subject": []})
shield_state = "sunshield_truncated_ends" if shield_truncated else ("sunshield_matches_published" if abs(shield_length_err) <= SCALE_TOL_FRAC else "sunshield_length_unexplained")

landmark_rows.append({
    "landmark": "sunshield deployed width", "family": "sunshield_width", "role": "holdout",
    "construction": "in-plane span across the sun-facing membrane, the dimension the mid-boom tips set",
    "measured_units": shield_primary_outline["span_b"], "published_m": SUNSHIELD_WIDTH_M,
    "shape_check": "none applicable: the published aspect is the only scale-free check available and the truncated ends measured above contaminate it, so this row is admissible with that stated, as the aperture span row is",
    "shape_measured": float("nan"), "shape_expected": float("nan"), "shape_err": float("nan"), "admissible": True,
    "planarity": shield_measures[shield_primary]["planarity"], "points": len(shield_points[shield_primary]),
})
landmark_rows.append({
    "landmark": "sunshield deployed length", "family": "sunshield_length", "role": "informational",
    "construction": "fore-to-aft span of the sun-facing membrane, whose ends the study above measured as truncated",
    "measured_units": shield_primary_outline["truncated_length"], "published_m": SUNSHIELD_LENGTH_M,
    "shape_check": f"end widths against {SUNSHIELD_TIP_WIDTH_MAX_M} m and the flank extrapolation against the published length",
    "shape_measured": max(shield_tip_widths_m), "shape_expected": SUNSHIELD_TIP_WIDTH_MAX_M,
    "shape_err": max(shield_tip_widths_m) / SUNSHIELD_TIP_WIDTH_MAX_M - 1.0, "admissible": False,
    "planarity": shield_measures[shield_primary]["planarity"], "points": len(shield_points[shield_primary]),
})
'''

SHIELD_PRELUDE = '''# The membrane inventory the sunshield study needs before it can measure anything: which membranes are
# coincident copies of each other, what material each carries, and the authored scale the study reports in.
# The duplicate test is exact vertex agreement rather than a distance field, because a copy is a copy.
authored_mpu = UsdGeom.GetStageMetersPerUnit(model_a_stage)
# Per membrane mesh, not per layer instance. The instance rule keys on the layer number and the exporter's
# _bot suffix does not change it, so two surfaces can share one instance; measuring per instance would have
# silently dropped one of every duplicate pair, which is the defect this study exists to find.
shield_membranes = [{"path": str(mesh.GetPath()), "name": mesh.GetName(), "instance": instance_id, "prim": mesh}
                    for instance_id in layer_ids for mesh in instance_members[instance_id]["meshes"]]
shield_membranes.sort(key=lambda m: m["name"])
shield_material_of, shield_local_points = {}, {}
for membrane in shield_membranes:
    bound = UsdShade.MaterialBindingAPI(membrane["prim"]).ComputeBoundMaterial()[0]
    shield_material_of[membrane["path"]] = bound.GetPrim().GetName() if bound else "(unbound)"
    shield_local_points[membrane["path"]] = np.asarray(UsdGeom.Mesh(membrane["prim"]).GetPointsAttr().Get(), dtype=np.float64)
# Ordered by authored mesh name so the copy is reported as the copy rather than whichever came first out of a
# dictionary; this exporter suffixes the second surface, so the original sorts ahead of it.
shield_duplicate_of, shield_duplicate_error_m = {}, {}
for later_index, membrane in enumerate(shield_membranes):
    for earlier in (m["path"] for m in shield_membranes[:later_index]):
        if earlier in shield_duplicate_of or shield_local_points[earlier].shape != shield_local_points[membrane["path"]].shape:
            continue
        agreement = float(np.abs(shield_local_points[earlier] - shield_local_points[membrane["path"]]).max()) * authored_mpu
        if agreement <= SUNSHIELD_DUPLICATE_TOL_M:
            shield_duplicate_of[membrane["path"]], shield_duplicate_error_m[membrane["path"]] = earlier, agreement
            break
shield_name_of = {m["path"]: m["name"] for m in shield_membranes}

'''

SHIELD_REPORT = '''
# The sunshield study, written out beside the scale analysis it changed.
sunshield_report = {
    "run_id": RUN_ID, "generated_utc": utc_now(), "stage": str(MODEL_A_USDC), "state": shield_state,
    "published": {"length_m": SUNSHIELD_LENGTH_M, "width_m": SUNSHIELD_WIDTH_M, "citation": DIMS_CITATION},
    "primary_membrane": {
        "name": shield_name_of[shield_primary],
        "chosen_because": "the sun-facing layer is the largest of the five and the one the published envelope describes; a union of five different sizes would report an average nothing in the asset has",
        "width_m": shield_width_m, "width_error": shield_width_err, "width_tolerance": float(SUNSHIELD_WIDTH_TOL_FRAC),
        "length_m": shield_length_m, "length_error": shield_length_err,
        "extrapolated_length_m": shield_extrapolated_m, "extrapolated_error": shield_extrapolated_err,
        "fore_end_width_m": shield_tip_widths_m[0], "aft_end_width_m": shield_tip_widths_m[1],
        "tip_width_bar_m": float(SUNSHIELD_TIP_WIDTH_MAX_M), "ends_truncated": bool(shield_truncated),
        "extrapolation_reaches_published": bool(shield_extrapolation_reaches)},
    "deployment": {"deployed": bool(shield_deployed), "thickness_fraction_bar": float(SUNSHIELD_DEPLOYED_THICK_FRAC_MAX),
                   "worst_camber_over_span": max(r["camber_over_span"] for r in shield_membrane_rows),
                   "monotonic_shrink": bool(shield_monotonic), "layer_gaps_m": shield_gaps_m,
                   "gap_band_m": list(SUNSHIELD_LAYER_GAP_BAND_M)},
    "duplicates": {shield_name_of[d]: {"copy_of": shield_name_of[o],
                                                       "vertex_agreement_m": shield_duplicate_error_m[d],
                                                       "material_here": shield_material_of[d], "material_there": shield_material_of[o]}
                   for d, o in shield_duplicate_of.items()},
    "membranes": shield_membrane_rows, "layer_gaps": shield_gap_rows, "findings": shield_findings,
    "supersedes": "the previous run reported a single 6.7 percent stack-union aspect mismatch with no cause; the aspect is a ratio of a confirmed width to a truncated length, so it was two facts averaged into one number nobody could act on",
}
atomic_write_text(DIR_REPORTS / "sunshield_study.json", json.dumps(sunshield_report, indent=2, default=str), producer="8.5 scale", sources=[MODEL_A_USDC])
sunshield_findings_path = DIR_REPORTS / "sunshield_findings.csv"
shield_findings_df.to_csv(str(sunshield_findings_path) + ".tmp", index=False)
os.replace(str(sunshield_findings_path) + ".tmp", sunshield_findings_path)
record_artifact(sunshield_findings_path, producer="8.5 scale", sources=[MODEL_A_USDC], note=f"{len(shield_findings)} sunshield geometry finding(s), each with what was measured, what it costs downstream, the diagnosis and the test that will close it")
print(f"sunshield: {len(shield_membrane_rows)} membrane(s), {len(shield_duplicate_of)} of them coincident duplicates of another; the sun-facing {shield_name_of[shield_primary]} measures {shield_width_m:.3f} m wide ({shield_width_err:+.2%} against the published {SUNSHIELD_WIDTH_M} m, inside {SUNSHIELD_WIDTH_TOL_FRAC:.0%}) and {shield_length_m:.3f} m long ({shield_length_err:+.2%} against {SUNSHIELD_LENGTH_M} m)")
print(f"the length gap is a truncation, not a scale error: the outline is still {shield_tip_widths_m[0]:.3f} m across at the fore end and {shield_tip_widths_m[1]:.3f} m at the aft end against a {SUNSHIELD_TIP_WIDTH_MAX_M} m bar, and its own flanks extrapolate to {shield_extrapolated_m:.3f} m ({shield_extrapolated_err:+.2%}), so the published {SUNSHIELD_LENGTH_M} m sits between the delivered ends and the shape they imply")
print(f"stack: gaps " + ", ".join(f"{r['gap_m']:.4f}" for r in shield_gap_rows) + f" m inside the {SUNSHIELD_LAYER_GAP_BAND_M[0]}-{SUNSHIELD_LAYER_GAP_BAND_M[1]} m band, monotonic shrink {shield_monotonic}, worst camber {max(r['camber_over_span'] for r in shield_membrane_rows):.3f} of span against the {SUNSHIELD_DEPLOYED_THICK_FRAC_MAX:.2f} folded bar, so the delivered shield is deployed; state {shield_state}")
display(shield_membranes_df)
display(shield_findings_df)
display(Markdown(f"**Observation.** The 6.7 percent aspect mismatch the previous run reported was two different facts divided by each other. Measured separately, the width confirms the asset and the length does not, and only the second is a defect.\\n\\n"
                 f"The sun-facing membrane spans {shield_width_m:.3f} m across, {shield_width_err:+.2%} from the published {SUNSHIELD_WIDTH_M} m. That is the dimension the mid-boom tips set and it is unaffected by how the ends were modelled, so it is an independent confirmation of the authored scale from a part of the observatory the mirror landmarks never touch, and it is carried as the scale holdout for exactly that reason. Its length reads {shield_length_m:.3f} m, {shield_length_err:+.2%} short. The outline explains why: it is a hexagon, not a kite, still {shield_tip_widths_m[0]:.3f} m across at the fore end and {shield_tip_widths_m[1]:.3f} m at the aft end where a pointed shield would close, and extending its own four flanks to the centreline gives {shield_extrapolated_m:.3f} m, {shield_extrapolated_err:+.2%} long. A shield that were simply undersized would extrapolate short. This one extrapolates past the published figure, so the geometry is the right size and both ends stop early, which is a modelling decision to repair rather than a scale to re-author.\\n\\n"
                 f"Two defects came out of the same measurement. {len(shield_duplicate_of)} of the {len(shield_membrane_rows)} membrane meshes are vertex-exact copies of another membrane carrying a different material, {' and '.join(f'{shield_name_of[d]} of {shield_name_of[o]} ({shield_material_of[d]} against {shield_material_of[o]})' for d, o in sorted(shield_duplicate_of.items()))}: two coplanar surfaces at one depth with different reflectances, where which one shades the optics is settled by rasteriser tie-breaking rather than by the scene. Both are in `sunshield_findings.csv` with an owner and the test that closes them.\\n\\n"
                 f"The rest of the shield behaves like a shield, which is worth stating as a measurement rather than an impression. The five layers sit {min(shield_gaps_m):.3f} to {max(shield_gaps_m):.3f} m apart along the stack normal, they shrink monotonically from {max(r['length_m'] for r in shield_membrane_rows):.3f} m to {min(r['length_m'] for r in shield_membrane_rows):.3f} m so the sun-facing layer over-shadows the ones behind it, and their camber grows from {min(r['camber_m'] for r in shield_membrane_rows):.3f} to {max(r['camber_m'] for r in shield_membrane_rows):.3f} m, never exceeding {max(r['camber_over_span'] for r in shield_membrane_rows):.1%} of span against the {SUNSHIELD_DEPLOYED_THICK_FRAC_MAX:.0%} bar that would mean a folded package. The delivered configuration is deployed, and the notebook now says so because it measured it."))
'''


def _shield(nb):
    nb.sub("HEX_IDEAL_ASPECT = 2.0 / math.sqrt(3.0)", "HEX_IDEAL_ASPECT = 2.0 / math.sqrt(3.0)\nSUNSHIELD_TIP_BAND_FRAC = 0.02")
    nb.sub("assert segment_ids, \"no mirror-segment instances resolved; the scale fit population would be empty\"",
           "assert segment_ids, \"no mirror-segment instances resolved; the scale fit population would be empty\"\n"
           "assert layer_ids, \"no sunshield-layer instances resolved; the shield carries the only scale holdout this asset has\"\n" + SHIELD_PRELUDE.rstrip())
    nb.sub(SHIELD_OLD, SHIELD_NEW)
    nb.sub('atomic_write_text(DIR_REPORTS / "scale_analysis.json", json.dumps(scale_report, indent=2, default=str), producer="8.5 scale", sources=[MODEL_A_USDC, instances_path])\n',
           'atomic_write_text(DIR_REPORTS / "scale_analysis.json", json.dumps(scale_report, indent=2, default=str), producer="8.5 scale", sources=[MODEL_A_USDC, instances_path])\n' + SHIELD_REPORT)


# =============================================================================================
# section 8.5.2: what the bootstrap and the F test can and cannot say
# =============================================================================================
def _scale(nb):
    nb.sub('''boot_medians = np.empty(SCALE_BOOTSTRAP_B)
for b in range(SCALE_BOOTSTRAP_B):
    picked = rng_scale.choice(len(fit_families), size=len(fit_families), replace=True)
    draw = np.concatenate([rng_scale.choice(family_ratios[fit_families[k]], size=len(family_ratios[fit_families[k]]), replace=True) for k in picked])
    boot_medians[b] = np.median(draw)
ci_lo_pct_scale, ci_hi_pct_scale = (100.0 - SCALE_CI_PCT) / 2.0, 100.0 - (100.0 - SCALE_CI_PCT) / 2.0
mpu_ci_lo, mpu_ci_hi = float(np.percentile(boot_medians, ci_lo_pct_scale)), float(np.percentile(boot_medians, ci_hi_pct_scale))
''',
           '''boot_medians = np.empty(SCALE_BOOTSTRAP_B)
boot_family_draws = set()
for b in range(SCALE_BOOTSTRAP_B):
    picked = rng_scale.choice(len(fit_families), size=len(fit_families), replace=True)
    boot_family_draws.add(tuple(sorted(picked)))
    draw = np.concatenate([rng_scale.choice(family_ratios[fit_families[k]], size=len(family_ratios[fit_families[k]]), replace=True) for k in picked])
    boot_medians[b] = np.median(draw)
ci_lo_pct_scale, ci_hi_pct_scale = (100.0 - SCALE_CI_PCT) / 2.0, 100.0 - (100.0 - SCALE_CI_PCT) / 2.0
mpu_ci_lo, mpu_ci_hi = float(np.percentile(boot_medians, ci_lo_pct_scale)), float(np.percentile(boot_medians, ci_hi_pct_scale))
# What this interval is, stated rather than implied. The between-family component is the part that matters,
# because the families are what is independent here, and with this few of them it is drawn from a handful of
# distinct multisets no matter how many resamples are requested. The number is measured rather than derived,
# and a leave-one-family-out sweep is reported beside it as the sensitivity that does not depend on asymptotics.
scale_bootstrap_family_draws = len(boot_family_draws)
scale_leave_one_out = {fam: float(np.median(np.concatenate([family_ratios[f] for f in fit_families if f != fam])))
                       for fam in fit_families} if len(fit_families) > 1 else {}
scale_leave_one_out_span = (min(scale_leave_one_out.values()), max(scale_leave_one_out.values())) if scale_leave_one_out else (best_fit_mpu, best_fit_mpu)
scale_interval_kind = ("cluster bootstrap confidence interval" if len(fit_families) >= SCALE_BOOTSTRAP_MIN_FAMILIES
                       else f"coarse interval: the family level resamples to only {scale_bootstrap_family_draws} distinct multiset(s) from {len(fit_families)} family(ies), below the {SCALE_BOOTSTRAP_MIN_FAMILIES}-family floor, so read the leave-one-family-out span beside it")
''')
    nb.sub('''scale_consistent = bool(fit_ok and holdout_ok and anisotropy_state != "anisotropic_scale_detected")''',
           '''# The anisotropy test is descriptive here and the verdict says so. Its error model treats each segment's
# deviation from an assumed-exact published width as an independent draw, but the published figure carries its
# own unquoted uncertainty and the eighteen segments share one authoring operation, so the p-value is not
# calibrated even though the per-axis fit and its leverage shares are informative. The verdict therefore rests
# on the landmark residuals and the untouched holdout, which are measurements against a stated tolerance.
anisotropy_gates = not SCALE_ANISOTROPY_REPORT_ONLY
anisotropy_error_model = "each segment's squared flat-to-flat vector is regressed on an assumed-exact published width, with residuals treated as independent; the published width's own uncertainty is unquoted and the segments share one authoring operation, so the F statistic is reported and the p-value is not treated as calibrated"
scale_consistent = bool(fit_ok and holdout_ok and (not anisotropy_gates or anisotropy_state != "anisotropic_scale_detected"))''')
    nb.sub('''                   "f_stat": f_stat, "f_pvalue": f_pvalue, "alpha": SCALE_ANISOTROPY_ALPHA,''',
           '''                   "f_stat": f_stat, "f_pvalue": f_pvalue, "alpha": SCALE_ANISOTROPY_ALPHA,
                   "gates_the_verdict": anisotropy_gates, "error_model": anisotropy_error_model,''')
    nb.sub('''                  "bootstrap": {"type": "cluster bootstrap, families resampled then members", "resamples": SCALE_BOOTSTRAP_B, "ci_pct": SCALE_CI_PCT},''',
           '''                  "bootstrap": {"type": "cluster bootstrap, families resampled then members", "resamples": SCALE_BOOTSTRAP_B, "ci_pct": SCALE_CI_PCT,
                                "families": len(fit_families), "distinct_family_draws": scale_bootstrap_family_draws,
                                "family_floor_for_a_confidence_interval": int(SCALE_BOOTSTRAP_MIN_FAMILIES),
                                "interval_kind": scale_interval_kind,
                                "leave_one_family_out": scale_leave_one_out, "leave_one_family_out_span": list(scale_leave_one_out_span)},''')
    nb.sub('''print(f"cluster bootstrap over {len(fit_families)} family(ies): best-fit metersPerUnit {best_fit_mpu:.4f}, {SCALE_CI_PCT:.0f} percent interval {mpu_ci_lo:.4f} to {mpu_ci_hi:.4f}, worst admissible residual {worst_fit_residual:.2%} against tolerance {SCALE_TOL_FRAC:.0%}")''',
           '''print(f"cluster bootstrap over {len(fit_families)} family(ies): best-fit metersPerUnit {best_fit_mpu:.4f}, {SCALE_CI_PCT:.0f} percent interval {mpu_ci_lo:.4f} to {mpu_ci_hi:.4f}, worst admissible residual {worst_fit_residual:.2%} against tolerance {SCALE_TOL_FRAC:.0%}")
print(f"what that interval is: {scale_interval_kind}; dropping a whole family moves the median to " + ", ".join(f"{v:.4f} without {k}" for k, v in sorted(scale_leave_one_out.items())) + f", a span of {scale_leave_one_out_span[1] - scale_leave_one_out_span[0]:.4f} metersPerUnit, and the sunshield width holdout at {shield_width_err:+.2%} is the check that owes nothing to either family")''')
    nb.sub('''print(f"anisotropy: " + ", ".join(f"{r['axis']} mpu {r['mpu']:.4f} deviation {r['deviation_from_uniform']:+.2%} leverage {r['leverage_share']:.1%}" for r in axis_rows) + f"; F {f_stat:.2f} p {f_pvalue:.4f} alpha {SCALE_ANISOTROPY_ALPHA}; state {anisotropy_state}")''',
           '''print(f"anisotropy: " + ", ".join(f"{r['axis']} mpu {r['mpu']:.4f} deviation {r['deviation_from_uniform']:+.2%} leverage {r['leverage_share']:.1%}" for r in axis_rows) + f"; F {f_stat:.2f} p {f_pvalue:.4f} alpha {SCALE_ANISOTROPY_ALPHA}; state {anisotropy_state}; {'gates the verdict' if anisotropy_gates else 'descriptive only, because ' + anisotropy_error_model}")''')
    # the plan document carries the same caveats, so the reader of the handoff sees them too
    nb.sub('''- **Best fit:** {best_fit_mpu:.4f} metersPerUnit, interval {mpu_ci_lo:.4f} to {mpu_ci_hi:.4f}; worst admissible fit residual {worst_fit_residual:.2%} against a {SCALE_TOL_FRAC:.0%} tolerance.
- **Holdout:** {', '.join(r['landmark'] for r in holdout_rows) if holdout_rows else 'none'} was never used in the fit; within tolerance: {holdout_ok}.
- **Anisotropy:** per-axis metersPerUnit {', '.join(f"{r['axis']} {r['mpu']:.4f} (leverage {r['leverage_share']:.1%})" for r in axis_rows)}; F {f_stat:.2f} with p {f_pvalue:.4f} against alpha {SCALE_ANISOTROPY_ALPHA}; state {anisotropy_state}.
- **Verdict:** {scale_validation_state}.''',
           '''- **Best fit:** {best_fit_mpu:.4f} metersPerUnit, interval {mpu_ci_lo:.4f} to {mpu_ci_hi:.4f}; worst admissible fit residual {worst_fit_residual:.2%} against a {SCALE_TOL_FRAC:.0%} tolerance.
- **What that interval is:** {scale_interval_kind}. Dropping a whole family moves the median to {', '.join(f"{v:.4f} without {k}" for k, v in sorted(scale_leave_one_out.items()))}, a span of {scale_leave_one_out_span[1] - scale_leave_one_out_span[0]:.4f} metersPerUnit; read that as the sensitivity rather than the bootstrap endpoints.
- **Holdout:** {', '.join(r['landmark'] for r in holdout_rows) if holdout_rows else 'none'} was never used in the fit; within tolerance: {holdout_ok}. It is the sunshield width, measured on a part of the observatory no fit family touches, at {shield_width_err:+.2%} against the published {SUNSHIELD_WIDTH_M} m.
- **Anisotropy:** per-axis metersPerUnit {', '.join(f"{r['axis']} {r['mpu']:.4f} (leverage {r['leverage_share']:.1%})" for r in axis_rows)}; F {f_stat:.2f} with p {f_pvalue:.4f} against alpha {SCALE_ANISOTROPY_ALPHA}; state {anisotropy_state}. {'This gates the verdict.' if anisotropy_gates else 'Descriptive only: ' + anisotropy_error_model + ', so the verdict rests on the residuals and the holdout instead.'}
- **Verdict:** {scale_validation_state}.''')
    nb.sub('''{chr(10).join(f"- **{d['landmark']}:** shape check off by {d['shape_err']:.2%} and residual {d['residual']:.2%} at the best fit; a uniform scale cannot reconcile it, so this is a delivered-geometry difference and it belongs to the G1-02 rebuild." for d in fidelity_defects) if fidelity_defects else "- No landmark failed its scale-free shape check."}''',
           '''{chr(10).join(f"- **{d['landmark']}:** shape check off by {d['shape_err']:.2%} and residual {d['residual']:.2%} at the best fit; a uniform scale cannot reconcile it, so this is a delivered-geometry difference and it belongs to the G1-02 rebuild." for d in fidelity_defects) if fidelity_defects else "- No landmark that sets or checks the scale failed its scale-free shape check."}

{chr(10).join(f"- **Sunshield, {d['finding']}** on `{d['subject']}`: {d['measured']}. {d['consequence'].capitalize()}. {d['diagnosis'].capitalize()}. Owner {d['owner']}, target {d['target_week']}; closed when {d['regression_test']}." for d in shield_findings) if shield_findings else "- The sunshield study found nothing to repair."}''')
    nb.sub('''- **Sunshield:** extents along the two in-plane principal axes of the membrane-stack union, plus the same measurement per membrane.''',
           '''- **Sunshield:** measured per membrane rather than as a stack union, because the five layers are five different sizes and their union is an average nothing in the asset has. The sun-facing membrane carries the landmark: its in-plane span across is the scale holdout, and its fore-to-aft span is informational because the study measured both of its ends as truncated. Length {shield_length_m:.3f} m against a published {SUNSHIELD_LENGTH_M} m, but the same outline's flanks extrapolate to {shield_extrapolated_m:.3f} m, so the geometry is the right size with both ends stopping early.''')
    nb.sub('''- **Aperture:** hull diameter {mirror_union['diameter']:.4f} units over {len(segment_ids)} segment instances; membrane stack {shield_union['extent_a']:.4f} by {shield_union['extent_b']:.4f} units over {len(layer_ids)} layer instances.''',
           '''- **Aperture:** hull diameter {mirror_union['diameter']:.4f} units over {len(segment_ids)} segment instances; sun-facing membrane {shield_primary_outline['truncated_length']:.4f} by {shield_primary_outline['span_b']:.4f} units, one of {len(layer_ids)} membranes of which {len(shield_duplicate_of)} are coincident duplicates.
- **Observatory frame:** V1/V2/V3 measured from the geometry rather than assumed; see `reports/frame_transform_tests.json` for the construction, the field-of-regard sign selection and the two independent checks.''')


# =============================================================================================
# section 9.3: class views that report what they can measure
# =============================================================================================
def _visibility(nb):
    nb.sub('''    target_px = per_class.get(spec["class"], 0)
    class_instances = [i for i, e in instance_members.items() if e["class"] == spec["class"]]
    visible_instances = [i for i in class_instances if per_instance.get(i, 0) >= CLASS_VIEW_MIN_INSTANCE_PX]
    class_visibility_rows.append({
        "class": spec["class"], "view": f"class_view_{spec['class']}", "az_deg": view_camera.get("az_deg", spec["az_deg"]), "elev_deg": view_camera.get("elev_deg", spec["elev_deg"]),
        "target_px": target_px, "target_frac": round(target_px / total_px, 5), "labeled_px_frac": round(sum(per_class.values()) / total_px, 5),
        "instances_in_class": len(class_instances), "instances_visible": len(visible_instances),
        "meets_occupancy": (target_px / total_px) >= CLASS_VIEW_MIN_TARGET_FRAC,
    })''',
           '''    target_px = per_class.get(spec["class"], 0)
    class_instances = [i for i, e in instance_members.items() if e["class"] == spec["class"]]
    visible_instances = [i for i in class_instances if per_instance.get(i, 0) >= CLASS_VIEW_MIN_INSTANCE_PX]
    # A class with no component-instance rule has nothing separable to count, and the previous version
    # reported it as zero of zero instances visible, which reads as a failure of the render rather than as
    # the absence of a question. Those classes carry occupancy evidence only, and the row says which it is.
    instance_scored = bool(class_instances)
    class_visibility_rows.append({
        "class": spec["class"], "view": f"class_view_{spec['class']}", "az_deg": view_camera.get("az_deg", spec["az_deg"]), "elev_deg": view_camera.get("elev_deg", spec["elev_deg"]),
        "target_px": target_px, "target_frac": round(target_px / total_px, 5), "labeled_px_frac": round(sum(per_class.values()) / total_px, 5),
        "evidence": "class occupancy and per-instance separability" if instance_scored else "class occupancy only: no component-instance rule defines separable members for this class",
        "instance_scored": instance_scored,
        "instances_in_class": len(class_instances), "instances_visible": len(visible_instances),
        "instance_separability": f"{len(visible_instances)}/{len(class_instances)}" if instance_scored else "not applicable",
        "meets_occupancy": (target_px / total_px) >= CLASS_VIEW_MIN_TARGET_FRAC,
    })''')
    nb.sub('''    rgb_png = job_dir / "rgb_f000.png"
    if rgb_png.exists():
        class_view_previews.append((spec["class"], plt.imread(str(rgb_png))[..., :3], target_px / total_px, len(visible_instances), len(class_instances)))''',
           '''    # The overlay the figure draws: which pixels the segmentation attributes to the target class, and where
    # each instance sits, so the reader checks the claim against the image instead of against a caption.
    target_ids = [seg_id for seg_id, prim_path in id_to_labels.items()
                  if (instance_members[owner_of(prim_path, instance_root_lookup)]["class"] if owner_of(prim_path, instance_root_lookup) else owner_of(prim_path, class_root_lookup)) == spec["class"]]
    target_mask = np.isin(seg, target_ids) if target_ids else np.zeros(seg.shape[:2], dtype=bool)
    instance_marks = []
    for instance_id in sorted(i for i in class_instances if per_instance.get(i, 0) >= CLASS_VIEW_MIN_INSTANCE_PX):
        own_ids = [seg_id for seg_id, prim_path in id_to_labels.items() if owner_of(prim_path, instance_root_lookup) == instance_id]
        rows_px, cols_px = np.nonzero(np.isin(seg, own_ids))
        if len(rows_px):
            instance_marks.append((instance_id.rsplit("_", 1)[-1], float(cols_px.mean()), float(rows_px.mean())))
    rgb_png = job_dir / "rgb_f000.png"
    if rgb_png.exists():
        class_view_previews.append({"class": spec["class"], "image": plt.imread(str(rgb_png))[..., :3],
                                    "target_frac": target_px / total_px, "mask": target_mask, "marks": instance_marks,
                                    "visible": len(visible_instances), "total": len(class_instances), "scored": instance_scored})''')
    nb.sub('''    for ax, (cls, img, frac, vis_n, tot_n) in zip(np.atleast_1d(axes).ravel(), class_view_previews):
        ax.imshow(img)
        ax.set_title(f"{cls}: {frac * 100:.1f} percent of frame, {vis_n}/{tot_n} instances separable", fontsize=FONT_SMALL)
        ax.axis("off")''',
           '''    for ax, preview in zip(np.atleast_1d(axes).ravel(), class_view_previews):
        ax.imshow(preview["image"])
        if preview["mask"].any():
            ax.imshow(np.dstack([np.ones_like(preview["mask"], dtype=float) * c for c in (0.463, 0.725, 0.0)]
                                + [preview["mask"].astype(float) * CLASS_VIEW_MASK_ALPHA]))
            ax.contour(preview["mask"].astype(float), levels=[0.5], colors="#76b900", linewidths=0.6)
        for label, x_px, y_px in preview["marks"]:
            ax.annotate(label, (x_px, y_px), color="#ffffff", fontsize=FONT_SMALL - 1, ha="center", va="center",
                        bbox=dict(boxstyle="round,pad=0.15", facecolor="#000000", alpha=0.55, linewidth=0))
        separability = f"{preview['visible']}/{preview['total']} instances separable" if preview["scored"] else "occupancy only, no instance rule"
        ax.set_title(f"{preview['class']}: {preview['target_frac'] * 100:.1f} percent of frame, {separability}", fontsize=FONT_SMALL)
        ax.axis("off")''')
    nb.sub('''    fig.suptitle(f"Class-targeted validation views at {CLASS_VIEW_W}x{CLASS_VIEW_H}, {CLASS_VIEW_SPP} spp", fontsize=FONT_MED)''',
           '''    fig.suptitle(f"Class-targeted validation views at {CLASS_VIEW_W}x{CLASS_VIEW_H}, {CLASS_VIEW_SPP} spp; the tint and outline are the instance-id segmentation's own target-class mask and the labels are component instance ids", fontsize=FONT_MED)''')
    nb.sub('''print(f"class-targeted visibility over {len(class_visibility_rows)} view(s): " + "; ".join(f"{r['class']} {r['target_frac'] * 100:.1f} percent of frame with {r['instances_visible']}/{r['instances_in_class']} instances above {CLASS_VIEW_MIN_INSTANCE_PX} px" for r in class_visibility_rows))''',
           '''print(f"class-targeted visibility over {len(class_visibility_rows)} view(s): " + "; ".join(f"{r['class']} {r['target_frac'] * 100:.1f} percent of frame with " + (f"{r['instances_visible']}/{r['instances_in_class']} instances above {CLASS_VIEW_MIN_INSTANCE_PX} px" if r["instance_scored"] else "occupancy evidence only, no component-instance rule to separate") for r in class_visibility_rows))
print(f"{sum(1 for r in class_visibility_rows if r['instance_scored'])} of {len(class_visibility_rows)} class view(s) carry per-instance evidence; the rest report occupancy only rather than a zero-of-zero instance count that reads as a render failure it is not")''')
    nb.sub('''    "state": class_visibility_state, "occupancy_failures": occupancy_failures, "invisible_instances": invisible_instances,''',
           '''    "state": class_visibility_state, "occupancy_failures": occupancy_failures, "invisible_instances": invisible_instances,
    "instance_scored_classes": [r["class"] for r in class_visibility_rows if r["instance_scored"]],
    "occupancy_only_classes": [r["class"] for r in class_visibility_rows if not r["instance_scored"]],''')


# =============================================================================================
# section 8.2 rebuild queue: the named label defects become work
# =============================================================================================
def _queue(nb):
    nb.sub('''# The contract lane's own release failures are findings too, and they are the ones the acceptance rows quote, so
# they belong in the same table rather than in a second list nobody reconciles against it.''',
           '''# The label defects are findings too. Each one is a named mesh where the independent reference and the authored
# label disagree, which no validator rule fires on, so without this loop they would be a number in a report and
# nothing in the handoff.
for row in label_defect_rows:
    remediation_rows.append({
        "prim_path": row["prim_path"], "rule": "ContractCanonicalClassChecker" if row["kind"] != "missed by the matcher" else "ContractLabelCoverageChecker",
        "severity": "FAILURE" if row["reference_class"] not in governed_gap_classes and row["authored_class"] not in governed_gap_classes else "WARNING",
        "count": 1, "origin": "authored", "source_layers": SEMANTICS_LAYER.name, "stages_affected": "semantics_model_a",
        "on_release_candidate": True, "owner": row["owner"], "owner_assigned": True,
        "disposition": f"the independent class reference says {row['reference_class']} and the layer authored {row['authored_class']}; {row['why']}, so the matcher cannot separate it and the rebuild owns the name",
        "target_week": row["target_week"],
        "regression_test": f"the reference audit places {row['leaf']} in {row['reference_class']} and the semantics layer labels it the same, with that class back at precision {LABEL_PRECISION_FLOOR} and recall {LABEL_RECALL_FLOOR}",
        "finding": f"{row['kind']}: {row['leaf']} referenced {row['reference_class']} by {row['reference_axis']}, authored {row['authored_class']}"})
# The contract lane's own release failures are findings too, and they are the ones the acceptance rows quote, so
# they belong in the same table rather than in a second list nobody reconciles against it.''')
    nb.sub('''    if not current:
        needs.append("label")''',
           '''    if not current:
        needs.append("label")
    if path in label_defect_paths:
        needs.append("relabel")''')
    nb.sub('''        "current_class": current or "unlabeled", "proposed_class": proposed or "unassigned, taxonomy review owns it",''',
           '''        "current_class": current or "unlabeled",
        "proposed_class": reference_mesh_class.get(path) or proposed or "unassigned, taxonomy review owns it",
        "class_evidence": (f"independent reference by {reference_axis[path]}" if path in reference_mesh_class else ("assembly-root propagation" if proposed else "none")),''')
    nb.sub('''and {repair_counts.get('normal_orientation', 0)} carry normals that oppose their winding beyond the {GEOM_NORMAL_FLIP_FRAC_MAX:.0%} band.''',
           '''{repair_counts.get('normal_orientation', 0)} carry normals that oppose their winding beyond the {GEOM_NORMAL_FLIP_FRAC_MAX:.0%} band, and {repair_counts.get('relabel', 0)} carry a class the independent reference contradicts, named one by one in label_defects.csv.''')


# =============================================================================================
# section 12: acceptance rows, the state vector and the reports
# =============================================================================================
W2L_OLD = '''    {"id": "W2-L", "tier": "release", "criterion": "the label matcher is scored against an independent material-anchored reference with precision, recall, conflict rate, and unmatched rate reported", "plan_ref": "week 1: the taxonomy draft covers the planned hierarchy; week 2: alignment session records the disagreements",
     "evidence": "reports/label_audit_metrics.csv, reports/label_audit_sample.csv", "measured": f"{len(audit_metric_rows)} class(es) scored, precision {min((r['precision'] for r in audit_metric_rows), default=0.0):.2f} to {max((r['precision'] for r in audit_metric_rows), default=0.0):.2f}, recall {min((r['recall'] for r in audit_metric_rows), default=0.0):.2f} to {max((r['recall'] for r in audit_metric_rows), default=0.0):.2f}, conflict rate {conflict_rate:.3f}, unmatched mesh rate {unmatched_rate:.3f}; reviewer verdicts {label_audit_state.replace('label_audit_', '')}", "status": "pass" if all(r["recall"] >= LABEL_RECALL_FLOOR and r["precision"] >= LABEL_PRECISION_FLOOR for r in audit_metric_rows) else "fail", "owner": "Seema"},
'''

W2L_NEW = '''    {"id": "W2-L", "tier": "release", "criterion": f"the label matcher is scored per class against a reference built from properties it cannot read, over a population that includes authored hard negatives, at precision {LABEL_PRECISION_FLOOR}, recall {LABEL_RECALL_FLOOR} and F1 {LABEL_F1_FLOOR} outside a governed gap", "plan_ref": "week 1: the taxonomy draft covers the planned hierarchy; week 2: alignment session records the disagreements",
     "evidence": "reports/label_audit_metrics.csv, reports/label_confusion.csv, reports/label_hard_negatives.csv, reports/label_defects.csv, reports/label_audit_sample.csv",
     "measured": f"{len(reference_classes)} class(es) anchored over {len(anchored_paths)} of {len(mesh_prims)} meshes by assembly subtree and bound material, plus {len(hard_negative_rows)} hard negatives; macro F1 {label_macro_f1:.3f} against {label_name_only_macro_f1:.3f} for the bare name match, precision {min(r['precision'] for r in audit_metric_rows):.3f} to {max(r['precision'] for r in audit_metric_rows):.3f}, recall {min(r['recall'] for r in audit_metric_rows):.3f} to {max(r['recall'] for r in audit_metric_rows):.3f}, {len(hard_negative_failures)} hard negative(s) claimed against a ceiling of {LABEL_HARD_NEGATIVE_FP_MAX}; {len(label_ungoverned_defects)} defect(s) outside the governed {', '.join(governed_gap_classes)} gap and {len(label_gap_defects)} inside it, all named and queued; conflict rate {conflict_rate:.3f}, unmatched mesh rate {unmatched_rate:.3f}; reviewer verdicts {label_audit_state.replace('label_audit_', '')} and reach {', '.join(verdict_reached_classes) or 'no'} unanchored class(es)",
     "status": "pass" if label_audit_metrics_state == "label_metrics_pass" else "fail", "owner": "Seema"},
    {"id": "W2-L2", "tier": "evidence_only", "criterion": f"the taxonomy classes the delivered asset contains but no independent axis can anchor are declared unvalidated with the reason, rather than scored against the names being tested (anchored floor {LABEL_ANCHORED_CLASSES_MIN})", "plan_ref": "week 1: the taxonomy draft covers the planned hierarchy",
     "evidence": "reports/label_audit_metrics.csv, reports/label_audit_sample.csv",
     "measured": f"{len(reference_classes)} anchored, {len(unvalidated_classes)} unvalidated ({', '.join(unvalidated_classes) or 'none'}) because the delivered hierarchy files them under shared parents and their materials are the insulation bound across 339 meshes, {len(absent_classes)} absent from this asset; the {len(verdict_live)} recorded reviewer verdicts are the axis that reaches them",
     "status": "pass" if len(reference_classes) >= LABEL_ANCHORED_CLASSES_MIN else "fail", "owner": "Chenchen"},
'''

FRAME_ROW = '''    {"id": "W2-F", "tier": "release", "criterion": f"the observatory-to-stage V1/V2/V3 rotation is measured from the delivered geometry, sign-resolved by the {FRAME_FIELD_OF_REGARD_DEG[0]:.0f}-{FRAME_FIELD_OF_REGARD_DEG[1]:.0f} degree field of regard, checked against two features it does not use, and verified on three non-collinear real directions at {FRAME_EPOCH_SAMPLES} epochs", "plan_ref": "week 2: frames and scale plan drafted with the coordinate conventions stated",
     "evidence": "reports/frame_transform_tests.json",
     "measured": f"V1 from {len(frame_mirror_paths)} reference-anchored mirror segments, one admissible boresight sign at a {frame_sun_pitch_deg:.3f} degree sun pitch against {next(r['sun_pitch_deg'] for r in frame_sign_rows if not r['in_field_of_regard']):.3f} rejected; orthonormal to {frame_orthonormality:.1e} with determinant {frame_determinant:+.6f}, {frame_from_identity_deg:.3f} degrees off the identity the previous runs assumed; sunshield normal {frame_symmetry_residual_deg:.4f} degrees out of the V1-V3 plane against {FRAME_SYMMETRY_TOL_DEG}, mid-boom axis {frame_midboom_off_v2_deg:.4f} degrees off V2 against {FRAME_MIDBOOM_TOL_DEG}, worst pairwise angle change {frame_worst_angle:.1e} degrees over {len(frame_epoch_rows)} epochs whose directions never close below {frame_min_separation:.1f} degrees",
     "status": "pass" if frame_mapping_state == "frame_mapping_verified" else "fail", "owner": "Michal"},
    {"id": "W2-F2", "tier": "evidence_only", "criterion": "the remaining ecliptic-to-observatory leg is named as the scheduling product it is, so no capture is labelled epoch-correct on an attitude the run does not have", "plan_ref": "week 2: frames and scale plan drafted with the coordinate conventions stated",
     "evidence": "reports/frame_transform_tests.json",
     "measured": f"state {frame_attitude_state}: the sunshield constraint pins the attitude only to the {FRAME_FIELD_OF_REGARD_DEG[0]:.0f}-{FRAME_FIELD_OF_REGARD_DEG[1]:.0f} degree pitch band and a roll about the sun line, and the observing schedule that fixes the rest is a week 7 input; captures are labelled with the pose they were rendered at",
     "status": "expected_gap", "owner": "Michal"},
'''

SHIELD_ROW = '''    {"id": "W2-S", "tier": "evidence_only", "criterion": f"the sunshield's dimensional disagreement is resolved into a cause rather than reported as an aspect-ratio mismatch: width against the published {SUNSHIELD_WIDTH_M} m inside {SUNSHIELD_WIDTH_TOL_FRAC:.0%}, end widths against {SUNSHIELD_TIP_WIDTH_MAX_M} m, flank extrapolation against {SUNSHIELD_TIP_EXTRAPOLATION_MIN_M} m, and deployment measured rather than assumed", "plan_ref": "week 2: model A geometry validated against the published dimensions",
     "evidence": "reports/sunshield_study.json, reports/sunshield_findings.csv",
     "measured": f"state {shield_state}: the sun-facing membrane is {shield_width_m:.3f} m wide ({shield_width_err:+.2%}, inside tolerance and an independent confirmation of the authored scale) and {shield_length_m:.3f} m long ({shield_length_err:+.2%}), with ends {shield_tip_widths_m[0]:.3f} and {shield_tip_widths_m[1]:.3f} m across and flanks extrapolating to {shield_extrapolated_m:.3f} m ({shield_extrapolated_err:+.2%}), so the geometry is the right size with both ends truncated; {len(shield_duplicate_of)} coincident duplicate membrane(s) carrying a second material; five layers {min(shield_gaps_m):.3f} to {max(shield_gaps_m):.3f} m apart, shrinking monotonically, camber at most {max(r['camber_over_span'] for r in shield_membrane_rows):.1%} of span against the {SUNSHIELD_DEPLOYED_THICK_FRAC_MAX:.0%} folded bar",
     "status": "expected_gap", "owner": "Swapnil"},
    {"id": "W2-S2", "tier": "evidence_only", "criterion": f"the scale fit states what its interval is worth: the family count behind the cluster bootstrap, a leave-one-family-out sensitivity, and an anisotropy test reported with its error model rather than as a gate", "plan_ref": "week 2: model A geometry validated against the published dimensions",
     "evidence": "reports/scale_analysis.json, docs/frames_scale_plan.md",
     "measured": f"{len(fit_families)} admissible fit family(ies) against a {SCALE_BOOTSTRAP_MIN_FAMILIES}-family floor, {scale_bootstrap_family_draws} distinct family multiset(s) across {SCALE_BOOTSTRAP_B} resamples, leave-one-family-out span {scale_leave_one_out_span[1] - scale_leave_one_out_span[0]:.4f} metersPerUnit against a bootstrap interval of {mpu_ci_hi - mpu_ci_lo:.4f}; the sunshield width holdout, which no fit family touches, sits at {shield_width_err:+.2%}; anisotropy F {f_stat:.2f} p {f_pvalue:.4f} reported {'as a gate' if anisotropy_gates else 'descriptively with its error model stated'}",
     "status": "pass", "owner": "Michal"},
'''


def _acceptance(nb):
    nb.sub('''    "scale_frames": [
        "rejected_for_shape",''',
           '''    "scale_frames": [
        "shield_state",
        "shield_width_m",
        "shield_width_err",
        "shield_length_m",
        "shield_length_err",
        "shield_extrapolated_m",
        "shield_extrapolated_err",
        "shield_tip_widths_m",
        "shield_gaps_m",
        "shield_monotonic",
        "shield_membrane_rows",
        "shield_duplicate_of",
        "shield_findings",
        "scale_bootstrap_family_draws",
        "scale_leave_one_out_span",
        "anisotropy_gates",
        "rejected_for_shape",''')
    nb.sub(W2L_OLD, W2L_NEW + FRAME_ROW + SHIELD_ROW)
    nb.sub('"frame_mapping=frame_mapping_verified;"', '"frame_mapping=frame_mapping_verified;"\n                               "label_metrics=label_metrics_pass;"')
    nb.sub('source_note="state=required_value pairs; the eleven states the review requires plus the revision 4 validator and physics states, in the review\'s order")',
           'source_note="state=required_value pairs; the eleven states the review requires plus the revision 4 validator and physics states and the revision 5 label-metrics state, in the review\'s order. frame_mapping is on this list because the review put it there, and it is reachable now: the observatory-to-stage rotation is measured from the geometry, sign-resolved by the field of regard and verified on real ephemeris directions, where before it was np.eye(3) beside a literal pending state that no code path could change")')
    nb.sub('    {"state": "frame_mapping", "value": frame_mapping_state, "evidence": "machinery dual-implementation verified; V1/V2/V3 stage mapping unresolved"},',
           '    {"state": "frame_mapping", "value": frame_mapping_state, "evidence": f"V1/V2/V3 measured from the geometry, {frame_from_identity_deg:.3f} degrees off the identity, orthonormal to {frame_orthonormality:.1e}; sunshield normal {frame_symmetry_residual_deg:.4f} deg and mid-boom axis {frame_midboom_off_v2_deg:.4f} deg off their independent checks; angles preserved to {frame_worst_angle:.1e} deg at {len(frame_epoch_rows)} real epochs"},\n'
           '    {"state": "frame_attitude", "value": frame_attitude_state, "evidence": "the ecliptic-to-observatory leg is the observing schedule, not the ephemeris; captures carry the pose they were rendered at rather than an epoch claim"},\n'
           '    {"state": "label_metrics", "value": label_audit_metrics_state, "evidence": f"{len(reference_classes)} class(es) anchored by subtree and material with {len(hard_negative_rows)} hard negatives, macro F1 {label_macro_f1:.3f} against {label_name_only_macro_f1:.3f} for the bare name match, {len(label_ungoverned_defects)} ungoverned defect(s) and {len(label_gap_defects)} inside the {\', \'.join(governed_gap_classes)} gap"},\n'
           '    {"state": "sunshield_geometry", "value": shield_state, "evidence": f"width {shield_width_err:+.2%} confirms the scale, length {shield_length_err:+.2%} from ends {shield_tip_widths_m[0]:.2f} and {shield_tip_widths_m[1]:.2f} m across whose flanks extrapolate to {shield_extrapolated_err:+.2%}, {len(shield_duplicate_of)} coincident duplicate membrane(s)"},')
    nb.sub('    "frames": {"state": frame_mapping_state, "max_impl_diff": max_impl_diff},',
           '    "frames": {"state": frame_mapping_state, "attitude_state": frame_attitude_state, "max_impl_diff": max_impl_diff,\n'
           '               "observatory_to_stage": obs_to_stage.tolist(), "degrees_from_identity": frame_from_identity_deg,\n'
           '               "independent_checks": {"sunshield_normal_deg": frame_symmetry_residual_deg, "midboom_axis_deg": frame_midboom_off_v2_deg},\n'
           '               "ephemeris_epochs": len(frame_epoch_rows), "worst_angle_change_deg": frame_worst_angle},\n'
           '    "sunshield": {"state": shield_state, "width_m": shield_width_m, "width_error": shield_width_err, "length_m": shield_length_m,\n'
           '                  "length_error": shield_length_err, "extrapolated_length_m": shield_extrapolated_m,\n'
           '                  "coincident_duplicates": len(shield_duplicate_of), "findings": len(shield_findings)},')
    nb.sub('                 "matcher_metrics": audit_metric_rows, "conflict_rate": conflict_rate, "unmatched_mesh_rate": unmatched_rate, "audit_state": label_audit_state},',
           '                 "matcher_metrics": audit_metric_rows, "conflict_rate": conflict_rate, "unmatched_mesh_rate": unmatched_rate, "audit_state": label_audit_state,\n'
           '                 "metrics_state": label_audit_metrics_state, "reference_axes": {"subtrees": REFERENCE_SUBTREES, "materials": REFERENCE_MATERIALS},\n'
           '                 "anchored_meshes": len(anchored_paths), "anchored_classes": reference_classes, "unvalidated_classes": unvalidated_classes,\n'
           '                 "hard_negatives": len(hard_negative_rows), "hard_negatives_claimed": len(hard_negative_failures),\n'
           '                 "macro_f1": label_macro_f1, "name_only_macro_f1": label_name_only_macro_f1,\n'
           '                 "governed_gap_classes": governed_gap_classes, "defects": len(label_defect_rows), "ungoverned_defects": len(label_ungoverned_defects),\n'
           '                 "confusion": confusion_rows},')


# =============================================================================================
# the section prose
# =============================================================================================
def _prose(nb):
    nb.sub('''<a id="sec8-2-3"></a>
### 8.2.3 Label Audit & Reviewer Sample''',
           '''<a id="sec8-2-3"></a>
### 8.2.3 Label Audit Against An Independent Reference

A matcher scored against a reference that reads the same property is not scored at all. The previous revision
called the material-anchored instance rules an independent reference, but the sunshield rule's material pattern
was empty, so that rule fell back to the same leaf-name regex the matcher uses, and of the twelve classes in the
taxonomy exactly two carried a reference at all. The number it reported was real; what it was a number about was
the matcher agreeing with itself.

The reference here reads two properties the matcher never touches. The first is **which authored assembly subtree
a mesh hangs under**: the delivered hierarchy files the primary mirror array under `mirrors`, the membranes under
`shield`, the antenna under `hga`, the instrument enclosure under `iec`, and only subtrees whose entire mesh
membership is one class are admitted. The second is **which material is bound to it**: `mirror_blinn` is on 36
meshes and all 36 are segments, `shld_silv1` and `shld_pink1` on 7 and all 7 are membranes. Every rule declares
the membership it expects and asserts on it, so a redelivered asset fails the rule instead of quietly rescoring
against a different population, and where the two axes overlap they must agree.

Three things follow from building it that way. The audit can carry **hard negatives** drawn from the traps this
asset contains rather than sampled at random: 48 `armpiece` and `basepiece` meshes carry `iec` inside the word
`piece`, `mirrorarm` and `mirrorcvr` carry `mirror`, and two mid-boom spreader parts end in `bus`. They join the
scored population, so a false positive cannot escape the precision denominator by being unanchored. The audit
can report **per-class precision, recall, F1, support and confusion** rather than one pooled pair of numbers,
and it can report the **bare leaf-name match beside the authored labels**, which is the only honest measure of
what propagating a class from an assembly root actually contributes. And the classes this asset cannot anchor
are **declared unvalidated with the reason**, because the alternative is scoring them against the names being
tested. The stratified reviewer sample is still drawn and still ships; it is now the third axis, and the only
one that reaches those unanchored classes.''')
    nb.sub('''<a id="sec8-5-3"></a>
### 8.5.3 Scale Report, Figure & Plan Doc''',
           '''<a id="sec8-5-3"></a>
### 8.5.3 Scale Report, Sunshield Study, Figure & Plan Doc

The sunshield is the one part of this asset whose measured dimensions disagree with the published ones, and the
previous revision reported that disagreement as a single 6.7 percent aspect-ratio error on the membrane-stack
union, marked both the length and the width inadmissible, and stopped. That is a description rather than a
finding: a shield can miss its published aspect because it is the wrong size, because the delivered pose is
folded rather than deployed, or because its ends are modelled differently, and those three want different
repairs from different people. It is also an average of five membranes that are five different sizes.

The study below measures each membrane separately with its transforms taken into world space, and the 6.7
percent resolves into two facts that point opposite ways. The **width confirms the asset**: the sun-facing
membrane spans within a percent of the published figure, and because that span is set by the mid-boom tips
rather than by how the ends were drawn, it is an independent confirmation of the authored metres-per-unit from
a part of the observatory no mirror landmark touches. It is therefore promoted to the scale holdout. The
**length does not**, and the outline says why: the membrane is a hexagon with flat ends, not a kite that closes
to a point, and extending its own four flanks to the centreline reconstructs a length past the published one.
An undersized shield would extrapolate short. This one extrapolates long, so the geometry is the right size and
both ends stop early, which is a modelling decision for the rebuild rather than a scale to re-author.

Two further defects fall out of the same measurement, and one of them matters for every render in this notebook:
two of the seven membrane meshes are vertex-exact copies of another membrane carrying a *different* material, so
two coplanar surfaces sit at one depth with different reflectances and which of them shades the optics is
settled by rasteriser tie-breaking. The rest of the shield is measured rather than assumed: the layers are
separated along the stack normal, they shrink monotonically away from the sun, and their out-of-plane extent
stays far below the ratio a folded package would show, which is what lets this run state *deployed* as a
measurement.''')
    nb.sub('''<a id="sec8-5-4"></a>
### 8.5.4 Ephemeris Loader & Frame Transform''',
           '''<a id="sec8-5-4"></a>
### 8.5.4 Ephemeris Loader & The Measured Observatory Frame

The ecliptic-to-observatory-to-stage chain has two legs and the previous revision measured neither honestly. The
machinery was well tested, matrix path against quaternion path over orthonormality, norm preservation and round
trips at real epochs, but the observatory-to-stage leg it was testing was `np.eye(3)`, and the state beside it
was the literal string `frame_mapping_pending` that no code path could change. A gate that cannot open is not a
gate, and the review named it as one of the reasons the release path was unreachable.

V1/V2/V3 are physical features of the built observatory, not conventions, so on an asset that carries the
deployed configuration they are measurable. **V1**, the boresight, is the primary mirror array's own fitted
plane normal, taken over the segments the independent class reference anchors rather than over a name match.
Its sign is settled by physics: the sun lies on the far side of the sunshield from the optics, and JWST may only
hold a pitch inside its field of regard, so exactly one of the two candidate normals is a pose the real
observatory could be in, and the two candidates land far enough apart that the band separates them cleanly.
**V3** is the mirror-to-shield centroid displacement with its V1 component removed, which is a separation of two
centroids and so independent of either fitted normal, and **V2** closes the triad right-handed.

Two features that take no part in that construction are then asked whether they agree with it. The sunshield's
own fitted normal should lie in the V1-V3 plane if that plane is the observatory's real plane of symmetry, and
the mid-booms, which are nowhere in the construction at all, deploy along plus and minus V2 on the real
observatory. The chain is then verified on three non-collinear directions drawn from two separate Horizons
tables across the mission span, checked for non-collinearity first so the verification cannot pass by being
degenerate, and the state is computed from those checks rather than written down.

What stays open is a different quantity and is worth separating from the one just closed. The mapping says where
V1/V2/V3 sit in the stage. The *attitude* says where the observatory was pointing at a given epoch, and the
sunshield constraint pins that only to a pitch band and a roll about the sun line: the rest is the observing
schedule, which no ephemeris table carries. So the attitude carries its own state and captures are labelled with
the pose they were rendered at, never as epoch-correct.''')
    nb.sub('''<a id="sec9-3-1"></a>
### 9.3.1 Per-Class & Per-Instance Visibility''',
           '''<a id="sec9-3-1"></a>
### 9.3.1 Per-Class & Per-Instance Visibility

Two changes here, both about a view reporting what it can actually measure. A class with no component-instance
rule has no separable members to count, and the previous revision reported those as zero of zero instances
visible, which reads on the page as a render failure rather than as the absence of a question; they now carry
class-occupancy evidence with the reason stated. And the mosaic draws the instance-id segmentation's own
target-class mask over each frame with the component instance ids annotated where they sit, so the occupancy
number in the caption can be checked against the image instead of taken on trust.''')
    nb.sub("Tasks G1-02 support and G1-10S groundwork [data modeling; feature engineering]. Measure the model A extents from the mirror assemblies, derive the continuous best-fit scale against the published dimensions (both the 6.5 m nominal aperture and the 6.6 m tip-to-tip figure, each a cited knob) with per-dimension residuals and a tolerance verdict, and write the frames and scale plan with the mass-properties source list. Then load both JPL Horizons ephemeris files into validated GPU dataframes, run the independent cross-file physics check (the Sun-to-Earth vector implied by the two files must sit in the Earth-orbit band), and persist the parquet artifacts that seed the week 7 epoch environment module. The claim is ingestion and normalization validated; direction and frame conventions are validated later against an independent query.",
           "Tasks G1-02 support and G1-10S groundwork [data modeling; feature engineering]. Measure the model A extents from the mirror assemblies, derive the continuous best-fit scale against the published dimensions (both the 6.5 m nominal aperture and the 6.6 m tip-to-tip figure, each a cited knob) with per-dimension residuals and a tolerance verdict, investigate the one part whose dimensions disagree, and write the frames and scale plan with the mass-properties source list. Then load both JPL Horizons ephemeris files into validated GPU dataframes, run the independent cross-file physics check (the Sun-to-Earth vector implied by the two files must sit in the Earth-orbit band), measure the observatory-to-stage V1/V2/V3 rotation from the delivered geometry and verify it on those files, and persist the parquet artifacts that seed the week 7 epoch environment module.\n\nThree claims come out of this section and they are deliberately different in strength. The **scale** is validated, with the interval reported for what it is: two admissible landmark families is too few for a cluster bootstrap to produce a confidence interval, so the family-level resolution and a leave-one-family-out sensitivity are reported beside it and the untouched sunshield-width holdout carries the real check. The **observatory frame** is measured and verified against features that did not build it; the attitude at an epoch is not, and says so. The **sunshield** disagrees with its published length, and the study resolves that into a truncation rather than leaving it as an aspect-ratio number, which is a publishable negative result about the source model rather than a defect in this pipeline.")


# =============================================================================================
# the summary table and the report
# =============================================================================================
def _report(nb):
    nb.sub('    {"result": "frame mapping", "value": f"{frame_mapping_state}; dual-implementation machinery agrees to {max_impl_diff:.1e}"},',
           '    {"result": "observatory frame", "value": f"{frame_mapping_state}; V1 from the mirror-array plane fit with the sign resolved by the {frame_sun_pitch_deg:.1f} deg sun pitch, V3 from the mirror-to-shield displacement, agreeing features the construction never used: shield normal {frame_symmetry_residual_deg:.2f} deg out of the V1-V3 plane and mid-booms {frame_midboom_off_v2_deg:.2f} deg off V2; verified on {len(frame_epoch_indices)} epoch(s) x 3 non-collinear directions; dual-implementation machinery agrees to {max_impl_diff:.1e}"},\n'
           '    {"result": "label reference", "value": f"macro F1 {label_macro_f1:.3f} over {len(reference_classes)} class(es) anchored by authored subtree and bound material against {len(hard_negative_rows)} hard negatives, versus {label_name_only_macro_f1:.3f} for the bare leaf-name match; {len(unvalidated_classes)} class(es) declared unvalidated; state {label_audit_metrics_state}"},\n'
           '    {"result": "sunshield geometry", "value": f"per-membrane: width {shield_width_err:+.2%} of published (the scale holdout, and it holds), length {shield_length_err:+.2%} which the outline resolves as truncated hexagon ends extrapolating to {shield_extrapolated_err:+.2%} rather than an undersized shield; {len(shield_findings)} defect(s) including {sum(1 for f in shield_findings if f[\'finding\'] == \'coincident_duplicate\')} coincident duplicate membrane(s); state {shield_state}"},')
    nb.sub('- Frame machinery dual-implementation agreement {max_impl_diff:.1e}; observatory-to-stage mapping pending; zones stay design hypotheses.',
           '- Bootstrap honesty: the cluster bootstrap resamples families, and this asset admits {len(fit_families)}, so it resolves {scale_bootstrap_family_draws} distinct family draw(s) and the interval is reported as resolution rather than confidence; leave-one-family-out moves the fit across {scale_leave_one_out_span:.2%}, and the untouched sunshield-width holdout is the check that carries weight.\n'
           '- Sunshield, measured per membrane in world space rather than as a stack union: deployed width {shield_width_m:.2f} m ({shield_width_err:+.2%} of published, holdout), length {shield_length_m:.2f} m ({shield_length_err:+.2%}), and the sun-facing outline is a flat-ended hexagon whose own flanks extrapolate to {shield_extrapolated_m:.2f} m ({shield_extrapolated_err:+.2%}), so the membranes are the right size with both ends modelled short rather than mis-scaled. State {shield_state}; {len(shield_findings)} finding(s) for the rebuild.\n'
           '- Deployment is measured, not assumed: layer separations along the stack normal {min(shield_gaps_m):.3f} to {max(shield_gaps_m):.3f} m, lengths {"monotonically decreasing away from the sun" if shield_monotonic else "NOT monotonic"}, worst per-membrane camber {max(r["camber_over_span"] for r in shield_membrane_rows):.4f} of its own span against the {SUNSHIELD_DEPLOYED_THICK_FRAC_MAX} ceiling a deployed membrane must stay under, where a folded package would be an order above it.\n'
           '- Observatory frame measured from the delivered geometry: {frame_mapping_state}, orthonormality {frame_orthonormality:.1e}, determinant {frame_determinant:+.6f}, {frame_from_identity_deg:.1f} deg from the identity that stood here before. Features outside the construction agree: shield normal {frame_symmetry_residual_deg:.2f} deg out of the V1-V3 plane, mid-booms {frame_midboom_off_v2_deg:.2f} deg off V2. Verified across {len(frame_epoch_indices)} epoch(s) on 3 directions with minimum pairwise separation {frame_min_separation:.1f} deg; dual-implementation agreement {max_impl_diff:.1e}. Attitude at an epoch is a separate quantity and stays {frame_attitude_state}: the sunshield constraint pins a pitch band and a roll about the sun line, the rest is the observing schedule.')
    nb.sub("""- Label matcher scored against the independent material-anchored reference: precision {min((r['precision'] for r in audit_metric_rows), default=0.0):.2f} to {max((r['precision'] for r in audit_metric_rows), default=0.0):.2f}, recall {min((r['recall'] for r in audit_metric_rows), default=0.0):.2f} to {max((r['recall'] for r in audit_metric_rows), default=0.0):.2f}, conflict rate {conflict_rate:.3f}, unmatched mesh rate {unmatched_rate:.3f}.""",
           """- Label matcher scored against a reference built from two properties it never reads, the authored assembly subtree and the bound material: macro F1 {label_macro_f1:.3f} over {len(reference_classes)} anchored class(es) and {len(anchored_paths)} mesh(es), per-class precision {min((r['precision'] for r in audit_metric_rows), default=0.0):.2f} to {max((r['precision'] for r in audit_metric_rows), default=0.0):.2f} and recall {min((r['recall'] for r in audit_metric_rows), default=0.0):.2f} to {max((r['recall'] for r in audit_metric_rows), default=0.0):.2f}, conflict rate {conflict_rate:.3f}, unmatched mesh rate {unmatched_rate:.3f}.
- The scored population carries {len(hard_negative_rows)} hard negatives this asset actually contains rather than random draws: {', '.join(sorted({r['trap'] for r in hard_negative_rows}))}. Assembly-root propagation {'adds' if label_macro_f1 >= label_name_only_macro_f1 else 'costs'} {abs(label_macro_f1 - label_name_only_macro_f1):.3f} macro F1 over matching the bare leaf name, which is the honest measure of what it contributes.
- {len(unvalidated_classes)} class(es) the asset contains are declared unvalidated with the reason ({', '.join(unvalidated_classes) or 'none'}) rather than scored against the names under test; {len(verdict_live)} reviewer verdict(s) are the axis that reaches them. {len(label_defect_rows)} label defect(s) go to the rebuild queue as relabel work with owners.""")
    nb.sub("""- Class-targeted views: {'; '.join(f"{r['class']} at {r['target_frac'] * 100:.1f} percent of frame, {r['instances_visible']}/{r['instances_in_class']} instances separable" for r in class_visibility_rows)}.""",
           """- Class-targeted views, reporting what each class can be asked: {'; '.join(f"{r['class']} at {r['target_frac'] * 100:.1f} percent of frame, " + (f"{r['instances_visible']}/{r['instances_in_class']} instances separable" if r['instance_scored'] else "class occupancy only, no component-instance rule") for r in class_visibility_rows)}.""")
    nb.sub('''(f"sunshield geometry: the membrane stack's principal aspect misses the published length over width, so no uniform scale reconciles it; re-author or re-source the membranes in the rebuild; owner Swapnil with Michal, weeks 3-5" if fidelity_defects else''',
           '''(f"sunshield membranes: {'; '.join(sorted({f['finding'] for f in shield_findings}))} - the width matches published so the geometry is correctly scaled, but the hexagonal ends are truncated and two membranes are coincident duplicates carrying different materials, which is a shading ambiguity in every render; re-author the ends and remove the duplicate in the rebuild; owner Swapnil with Michal, weeks 3-5" if shield_findings else''')
    nb.sub('    f"frame mapping: resolve the V1/V2/V3-to-stage axis mapping and verify the transform against an independent attitude reference at three epochs; owner Michal",',
           '    f"observatory attitude: the frame mapping is measured and verified, but the pointing at an epoch needs the observing schedule or a published attitude history; until then captures are labelled with the pose they were rendered at and never as epoch-correct; owner Michal",')


def apply(nb):
    _knobs(nb)
    _reference(nb)
    _frames(nb)
    _shield(nb)
    _scale(nb)
    _visibility(nb)
    _queue(nb)
    _acceptance(nb)
    _prose(nb)
    _report(nb)
    return nb.edits
