"""One-shot edit: token-boundary regex matching for component classes, evidence-derived patterns for the segment and membrane classes, and a persistent reviewer-verdict store for the label audit."""
import json
from pathlib import Path

p = Path("/data/groups/digital_twin/phase_1_week_1_2/phase1_weeks1_2.ipynb")
nb = json.loads(p.read_text())


def sub(i, old, new, count=1):
    s = "".join(nb["cells"][i]["source"])
    assert s.count(old) == count, f"cell {i}: {s.count(old)} occurrences of {old[:80]!r}"
    nb["cells"][i]["source"] = s.replace(old, new).splitlines(keepends=True)


# Cell 4: the two defective patterns become the evidence-derived regexes and the knob documents the matching semantics.
OLD_SPEC = 'COMPONENT_SPEC = knob("COMPONENT_SPEC", "primary_mirror_segment:18:mirror|segment;sunshield_layer:5:shield|sunshield;secondary_support_strut:3:strut;spacecraft_bus:1:bus;solar_array:1:fin5;high_gain_antenna:1:hga|antenna;instrument_housing:1:isim|iec;truss:1:truss|midstr|tube;aft_optics:1:aft;secondary_mirror:1:secondary_mirror|sec_mirror;star_tracker:2:tracker|startrack;backplane:1:backplane")'
NEW_SPEC = 'COMPONENT_SPEC = knob("COMPONENT_SPEC", "primary_mirror_segment:18:mirror\\\\d+b?$;sunshield_layer:5:poly_p2_l\\\\d+(_bot)?$;secondary_support_strut:3:strut;spacecraft_bus:1:bus;solar_array:1:fin5;high_gain_antenna:1:hga|antenna;instrument_housing:1:isim|iec;truss:1:truss|midstr|tube;aft_optics:1:aft;secondary_mirror:1:secondary_mirror|sec_mirror;star_tracker:2:tracker|startrack;backplane:1:backplane", source_note="class:min_instances:pattern per component; patterns are lowercase regex fragments matched at a token boundary (start of name or after a non-alphanumeric), so iec means the IEC hardware and can never match the iec inside piece; the segment and membrane patterns anchor to the delivered naming (mirror1..mirror18 plus b surfaces, poly_p2_l1..l5 plus bot surfaces) measured from the model A stage")'
sub(4, OLD_SPEC, NEW_SPEC)

# Cell 19: one shared matcher next to the parse, used by every downstream consumer.
sub(19,
    "component_spec = []\nfor triple in COMPONENT_SPEC.split(\";\"):\n    cls, min_n, patterns = triple.split(\":\")\n    component_spec.append({\"class\": cls.strip(), \"instances\": int(min_n), \"match\": [p.strip() for p in patterns.split(\"|\") if p.strip()]})",
    "component_spec = []\nfor triple in COMPONENT_SPEC.split(\";\"):\n    cls, min_n, patterns = triple.split(\":\")\n    component_spec.append({\"class\": cls.strip(), \"instances\": int(min_n), \"match\": [p.strip() for p in patterns.split(\"|\") if p.strip()]})\n\ndef component_name_match(name, patterns):\n    \"\"\"True when any authored pattern matches the lowercase name at a token boundary; raw substring matching mislabeled 121 armpiece and basepiece meshes as instrument housing because iec is a substring of piece.\"\"\"\n    return any(re.search(r\"(?:^|[^a-z0-9])\" + pat, name) for pat in patterns)")

# Cells 21 and 32: both consumers go through the shared matcher.
sub(21,
    "    hits = [i for i, n in enumerate(prim_names_lower) if any(pat in n for pat in patterns)]",
    "    hits = [i for i, n in enumerate(prim_names_lower) if component_name_match(n, patterns)]")
sub(32,
    "    matched = [p for p in mesh_prims if any(pat in p.GetName().lower() for pat in patterns)]",
    "    matched = [p for p in mesh_prims if component_name_match(p.GetName().lower(), patterns)]")

# Cell 35: reviewer verdicts join from the persistent reviews store; a verdict binds to path plus predicted class so a matcher change invalidates it instead of inheriting it.
sub(35,
    '''audit_sample_path = DIR_REPORTS / "label_audit_sample.csv"
audit_df = cudf.DataFrame(audit_sample_rows)
audit_df.to_csv(str(audit_sample_path) + ".tmp", index=False)
os.replace(str(audit_sample_path) + ".tmp", audit_sample_path)
record_artifact(audit_sample_path, sources=[MODEL_A_USDC], note=f"stratified {len(audit_sample_rows)}-prim label audit sample, {per_class_quota} per class, awaiting reviewer verdicts")''',
    '''# Verdicts persist in the top-level reviews store and survive re-runs; each binds to (assembly path, predicted class), so relabeling an assembly voids its old verdict.
verdict_store_path = REVIEWS_DIR / "label_audit_verdicts.json"
verdict_store = json.loads(verdict_store_path.read_text()) if verdict_store_path.exists() else {"reviewer": "", "verdicts": {}}
for row in audit_sample_rows:
    entry = verdict_store.get("verdicts", {}).get(row["assembly_path"], {})
    if entry.get("predicted_class") == row["predicted_class"]:
        row["reviewer_verdict"] = entry.get("verdict", "")
        row["reviewer"] = verdict_store.get("reviewer", "")
        row["note"] = entry.get("note", "")
audit_sample_path = DIR_REPORTS / "label_audit_sample.csv"
audit_df = cudf.DataFrame(audit_sample_rows)
audit_df.to_csv(str(audit_sample_path) + ".tmp", index=False)
os.replace(str(audit_sample_path) + ".tmp", audit_sample_path)
record_artifact(audit_sample_path, sources=[MODEL_A_USDC], note=f"stratified {len(audit_sample_rows)}-prim label audit sample, {per_class_quota} per class, {sum(1 for r in audit_sample_rows if r['reviewer_verdict'].strip())} verdict(s) joined from the reviews store")''')

p.write_text(json.dumps(nb, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
print("matcher fix applied")
