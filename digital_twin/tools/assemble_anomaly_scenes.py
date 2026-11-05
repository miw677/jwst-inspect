#!/usr/bin/env python3
"""Assemble a jwst_anomaly_scenes version from its release spec: the scene folders of each run of record, the damage labels, mask index and damage-label USD roots, the damage atlas, guide, README, REPRODUCE.json and manifest."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
import yaml

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE_ROOT / "src"))

from dtlib import anomaly_atlas as atlas  # noqa: E402
from dtlib import anomaly_release as rel  # noqa: E402
from dtlib import anomaly_scene as scene_lib  # noqa: E402
from dtlib import combined_scene  # noqa: E402
from dtlib import scratch  # noqa: E402

COMBINED_SCENE = os.environ.get("DT_ASSEMBLE_COMBINED_SCENE", "jwst_combined_anomalies")  # scene folder every combined attempt writes
PREVIEW_FIGURES = os.environ.get("DT_ASSEMBLE_PREVIEW_FIGURES", "anomaly_map,healthy_combined_difference,lwir_frames")  # combined-run figures copied with their sidecars
RECORDS_ROOT = Path(os.environ.get("DT_RECORDS_ROOT", "/data/groups/digital_twin/records/runs"))
EXECUTIONS_ROOTS = scratch.executions_roots()  # DT_EXECUTIONS_ROOT, otherwise the private executions folder in each scratch area
CANONICAL_REF = os.environ.get("DT_CANONICAL_REF", "canonical/main")  # remote ref a published commit must be reachable from
GUIDE = PACKAGE_ROOT / os.environ.get("DT_ASSEMBLE_GUIDE", "docs/handoffs/jwst_anomaly_scenes/README.md")
THERMAL_CONFIG = PACKAGE_ROOT / os.environ.get("DT_THERMAL_CONFIG", "config/thermal/sunshield_thermal_v1.yaml")  # the CP3 membrane and coating sheet the LWIR scene reads
LWIR_SPEC = PACKAGE_ROOT / os.environ.get("DT_COMBINED_LWIR_SPEC", "interface/v2/inspector_spec_v1_1.yaml")  # the inspector LWIR camera sheet
ENTRY_SCENE = os.environ.get("DT_ASSEMBLE_ENTRY_SCENE", "anomaly_scene_labeled.usda")  # flagship root the version-root entry stage sublayers


def git(*args: str, check: bool = True) -> subprocess.CompletedProcess:
    """One git query in the package checkout."""
    return subprocess.run(["git", "-C", str(PACKAGE_ROOT), *args], check=check, capture_output=True, text=True)


def copy_scene(source: Path, target: Path) -> None:
    """Copy a scene folder's bytes without its permissions, so a read-only sealed record yields a copy the release can add its labeled roots to."""
    target.mkdir(parents=True, exist_ok=False)
    for path in sorted(source.rglob("*")):
        dest = target / path.relative_to(source)
        if path.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)


def resolve(study: str, attempt: str) -> tuple[Path, Path, bool]:
    """The directory to read an attempt from, its sealed record path, and whether that seal exists."""
    sealed = RECORDS_ROOT / study / attempt / "attempt"
    if (sealed / "attempt.json").is_file():
        return sealed, sealed, True
    private = scratch.find_attempt(attempt, EXECUTIONS_ROOTS)
    if not (private / "attempt.json").is_file():
        raise RuntimeError(f"{attempt}: neither a sealed record at {sealed} nor an attempt under {', '.join(map(str, EXECUTIONS_ROOTS))}")
    return private, sealed, False


def scene_entries(spec: dict) -> list[dict]:
    """Each release scene with its source directory, sealed record and run report; an attempt that wrote several scenes contributes each one."""
    out = []
    for item in spec["scenes"]:
        source, sealed, is_sealed = resolve(spec["study"], item["attempt"])
        report = combined_scene.run_report(source)
        if not report["execution_passed"] or report["run_mode"] != "full":
            raise RuntimeError(f"{item['label']}: the release takes full-mode passed runs only: {report}")
        roots = sorted(p.parent.parent for p in (source / "outputs/scenes").glob("*/truth/simulator_truth.json"))
        if not roots:
            raise RuntimeError(f"{item['label']}: no scene folder with truth under {source / 'outputs/scenes'}")
        repeats = []
        for attempt in item.get("repeats") or []:
            rep_source, rep_sealed, rep_is_sealed = resolve(spec["study"], attempt)
            rep_report = combined_scene.run_report(rep_source)
            if not rep_report["execution_passed"] or rep_report["run_mode"] != "full":
                raise RuntimeError(f"{item['label']}: repeat {attempt} is not a full-mode passed run: {rep_report}")
            repeats.append({"attempt": attempt, "source": rep_source, "sealed": rep_sealed, "is_sealed": rep_is_sealed, "slurm_job": rep_report["slurm_job"]})
        for root in roots:
            name = item["label"] if len(roots) == 1 else f"{item['label']}_{root.name}"
            repeat_roots = [r["source"] / "outputs/scenes" / root.name for r in repeats]
            for path in repeat_roots:
                if not (path / "truth/simulator_truth.json").is_file():
                    raise RuntimeError(f"{name}: repeat scene {path} carries no truth")
            out.append({"label": name, "kind": "combined" if root.name == COMBINED_SCENE else "single", "attempt": item["attempt"], "source": source,
                        "sealed": sealed, "is_sealed": is_sealed, "root": root, "report": report, "repeats": repeats, "repeat_roots": repeat_roots})
        print(f"[assemble source] {item['label']} attempt={item['attempt']} read_from={'sealed record' if is_sealed else 'attempt'} scenes={len(roots)} job={report['slurm_job']}", flush=True)
    return out


def table(rows: list[dict], stem: Path) -> None:
    """CSV and parquet copies of one table."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame([{k: json.dumps(v, sort_keys=True, default=float) if isinstance(v, dict | list) else v for k, v in row.items()} for row in rows])
    frame.to_csv(stem.with_suffix(".csv"), index=False)
    frame.to_parquet(stem.with_suffix(".parquet"), index=False)


def main() -> None:
    """Copy the scenes, write labels, labeled roots, atlas, guide, README, REPRODUCE.json and manifest, then scan for private paths."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", required=True, type=Path, help="release spec, e.g. config/targets/jwst/anomaly_scenes_release_v1.yaml")
    parser.add_argument("--out", type=Path, help="deliverable source directory to create")
    parser.add_argument("--write-label-map", action="store_true", help="append any new family or part to the frozen label map and stop")
    args = parser.parse_args()
    t0 = time.perf_counter()
    spec = yaml.safe_load((PACKAGE_ROOT / args.release if not args.release.is_absolute() else args.release).read_text(encoding="utf-8"))
    version, deliverable = spec["version"], spec["deliverable"]
    combined_cfg = yaml.safe_load((PACKAGE_ROOT / spec["combined_config"]).read_text(encoding="utf-8"))
    registry = yaml.safe_load((PACKAGE_ROOT / spec["registry"]).read_text(encoding="utf-8"))
    map_path = PACKAGE_ROOT / spec["label_map"]
    entries = scene_entries(spec)
    truths = {e["label"]: json.loads((e["root"] / "truth/simulator_truth.json").read_text(encoding="utf-8")) for e in entries}
    leak_rows = []
    if not args.write_label_map:
        from dtlib import cut_shading  # front-lit leak gate on the granted GPU

        presets = {p for p in os.environ.get("AUDIT_LEAK_PRESETS", "grazing_relief,mirror_specular").split(",") if p}
        max_px = int(os.environ.get("AUDIT_LEAK_MAX_PX", "1000"))  # front-lit change beyond the patch a render may carry alone, or its allowed gap to renders of identical geometry; clean tear renders reach 44 px, a leaked one 78,719
        rtol = float(os.environ.get("AUDIT_LEAK_REPEAT_RTOL", "0.05"))  # relative gap to the median of identical-geometry renders a front-lit count may keep
        by_spec = {item["attempt"]: item for item in spec["scenes"]}
        checked: dict[str, list[dict]] = {}

        def rows_of(source: Path) -> list[dict]:
            if str(source) not in checked:
                checked[str(source)] = cut_shading.check(source)
            return checked[str(source)]

        for e in entries:
            refs = [r["source"] for r in e["repeats"]] + [resolve(spec["study"], a)[0] for a in by_spec[e["attempt"]].get("leak_reference") or []]
            group = [e["source"], *refs]
            for i, source in enumerate(group):
                if not e["repeats"] and i > 0:
                    break
                verdicts = cut_shading.leak_verdicts(rows_of(source), presets, max_px, [rows_of(s) for j, s in enumerate(group) if j != i], rtol)
                label = e["label"] if i == 0 else f"{e['label']} repeat {i}"
                leak_rows += [{"scene": label, **v} for v in verdicts]
                print(f"[assemble leak] {label} states={len(verdicts)} references={len(group) - 1} worst={[(v['state'], v['worst_view'], v['worst_px'], v['worst_reference_median_px'], round(v['allowed_px'])) for v in verdicts]} {'PASS' if all(v['status'] == 'PASS' for v in verdicts) else 'LEAK'}", flush=True)
        leaked = [r for r in leak_rows if r["status"] != "PASS"]
        if leaked:
            raise RuntimeError(f"front-lit renders change the film beyond the damage patch, a light leak through the host holes; re-render these states: {leaked}")
    repeat_rows = []
    for e in entries:
        if not e["repeat_roots"]:
            continue
        from programs.anomaly_visibility import repeat_verdict  # marginal rule over repeated renders

        docs = [json.loads((p / "truth/simulator_truth.json").read_text(encoding="utf-8")) for p in e["repeat_roots"]]
        truths[e["label"]], rows = rel.fold_repeats(truths[e["label"]], docs, repeat_verdict)
        repeat_rows += [{"scene": e["label"], "repeat_attempts": json.dumps([e["attempt"]] + [r["attempt"] for r in e["repeats"]]), **r} for r in rows]
        print(f"[assemble repeats] {e['label']} renders={1 + len(docs)} footprints={len(rows)} marginal={sum(r['status'] == 'marginal' for r in rows)} flipped={sum(r['marginal_reason'] == 'status flips across repeats' for r in rows)}", flush=True)

    if args.write_label_map:
        parts = [p for doc in truths.values() for r in doc["simulator_truth"]["damage_labels"] for p in rel.leaves(r)]
        previous = yaml.safe_load(map_path.read_text(encoding="utf-8")) if map_path.is_file() else None
        label_map = rel.build_label_map(combined_cfg, registry, parts, previous)
        rel.write_yaml(map_path, label_map, f"Frozen damage label ids for {deliverable}, written by tools/assemble_anomaly_scenes.py --write-label-map; ids are appended, never renumbered.")
        print(f"[assemble label map] {map_path.relative_to(PACKAGE_ROOT)} damage={len(label_map['damage'])} parts={len(label_map['damage_part'])}", flush=True)
        return
    if args.out is None:
        raise SystemExit("--out is required unless --write-label-map")
    label_map = yaml.safe_load(map_path.read_text(encoding="utf-8"))
    carried = rel.carried_label_ids(Path(spec["carries_label_ids_from"]) if spec.get("carries_label_ids_from") else None)
    print(f"[assemble label ids] earlier_rows={len(carried)} from={spec.get('carries_label_ids_from') or 'none'}", flush=True)
    out = args.out.resolve()
    if out.exists():
        raise RuntimeError(f"{out} exists; a deliverable source is written once")
    commit, dirty = git("rev-parse", "HEAD").stdout.strip(), bool(git("status", "--porcelain").stdout.strip())
    on_main = git("merge-base", "--is-ancestor", commit, CANONICAL_REF, check=False).returncode == 0
    job = os.environ.get("SLURM_JOB_ID")
    if not job:
        raise SystemExit("run inside a scheduled allocation: the atlas reduces image buffers on the granted GPU")
    print(f"[assemble] release={args.release} deliverable={deliverable} version={version} scenes={len(entries)} commit={commit[:12]} dirty={dirty} on_main={on_main} job={job} out={out}", flush=True)

    from pxr import Usd  # pinned stage, flight names and label checks

    pins: dict[str, set] = {}
    for e in entries:
        for root_layer in e["root"].glob("*.usda"):
            for stage_path in re.findall(r"@(/data/shared/assets/[^@]+/versions/[^/@]+/[^@]+\.usda?)@", root_layer.read_text(encoding="utf-8")):
                pins.setdefault(stage_path, set()).add(f"{e['label']}/{root_layer.name}")
    if len(pins) != 1:
        raise RuntimeError(f"scene roots sublayer {len(pins)} pinned stages, expected one: { {k: sorted(v)[:4] for k, v in pins.items()} }")
    stage_file = Path(next(iter(pins)))
    versions_path = stage_file.parent
    publication = json.loads((versions_path / "PUBLICATION.json").read_text(encoding="utf-8"))
    pin = {"deliverable": versions_path.parent.parent.name, "version": versions_path.name, "versions_path": str(versions_path), "stage": str(stage_file),
           "manifest_sha256": publication.get("manifest_sha256"), "stage_sha256": scene_lib.sha256_file(stage_file)}
    stage = Usd.Stage.Open(str(stage_file))
    names = rel.component_names(stage, json.loads((PACKAGE_ROOT / spec["flight_layout"]).read_text(encoding="utf-8")),
                                yaml.safe_load((PACKAGE_ROOT / spec["thermal_model"]).read_text(encoding="utf-8")))
    print(f"[assemble pin] stage={stage_file} manifest_sha256={str(pin['manifest_sha256'])[:12]} named_components={len(names)}", flush=True)

    scenes, labels, masks, checks, anomalies = [], [], [], [], []
    for e in entries:
        target = out / ("combined" if e["kind"] == "combined" else "single") / e["label"]
        links = [p for p in e["root"].rglob("*") if p.is_symlink()]
        if links:
            raise RuntimeError(f"{e['root']} holds symlinks, which a version refuses: {links[:3]}")
        copy_scene(e["root"], target)
        doc = truths[e["label"]]
        reproduce = json.loads((target / "REPRODUCE.json").read_text(encoding="utf-8"))
        manifest = {"manifest_sha256": scene_lib.sha256_file(target / "SCENE_MANIFEST.csv")} if (target / "SCENE_MANIFEST.csv").is_file() else scene_lib.write_manifest(target)
        rows = rel.label_rows(f"{deliverable.split('/')[-1]}@{version}", e["label"], e["kind"], doc, names, label_map, carried)
        labels += rows
        masks += rel.mask_rows(target, e["label"], doc)
        labeled = []
        for root_layer in sorted(p for p in target.glob("anomaly_scene*.usda") if not p.stem.endswith("_labeled")):
            present = rel.present_subtrees(root_layer, doc)
            labeled_root = target / f"{root_layer.stem}_labeled.usda"
            labeled_root.write_text(rel.overlay_text(doc, label_map, root_layer.name, present), encoding="utf-8")
            check = rel.check_overlay(labeled_root, doc, present)
            checks.append({"scene": e["label"], **{k: (json.dumps(v) if isinstance(v, list) else v) for k, v in check.items()}})
            labeled.append(labeled_root.name)
            print(f"[assemble labels] {e['label']}/{labeled_root.name} expected={check['expected']} labeled={check['labeled']} missing={len(check['missing'])} wrong={len(check['wrong'])} stray={len(check['stray'])} {check['status']}", flush=True)
            if check["status"] != "PASS":
                raise RuntimeError(f"damage labels do not compose on {labeled_root}: {check}")
        scene_lib.write_json_atomic(target / "RELEASE.json", {
            "schema": "anomaly_scene_release_v1", "deliverable": deliverable, "version": version, "scene": e["label"], "source_attempt": e["attempt"],
            "sealed_record": str(e["sealed"].parent), "read_from": "sealed record" if e["is_sealed"] else "attempt", "slurm_job": e["report"]["slurm_job"],
            "labeled_roots": labeled, "label_map": f"labels/{map_path.name}",
            "repeat_records": [{"attempt": r["attempt"], "sealed_record": str(r["sealed"].parent), "slurm_job": r["slurm_job"]} for r in e["repeats"]],
            "note": "REPRODUCE.json beside this file is the scene run's own record when it ran; this file names the sealed record and the release that packages it"})
        drawn = [r for r in rows if r["drawn"]]
        for r in rows:
            anomalies.append({k: r.get(k) for k in ("scene", "scene_kind", "anomaly_key", "global_anomaly_id", "family_class", "drawn", "status", "location", "characteristic_size_m",
                                                     "x_m", "y_m", "z_m", "resolvable_at_ranges_m", "below_resolution_at_ranges_m", "approval_state", "label_id")})
        scenes.append({"scene": e["label"], "kind": e["kind"], "path": str(target.relative_to(out)), "source_attempt": e["attempt"], "sealed_record": str(e["sealed"].parent),
                       "slurm_job": e["report"]["slurm_job"], "run_mode": e["report"]["run_mode"], "commit": reproduce.get("commit"), "drawn": len(drawn),
                       "not_drawn": len(rows) - len(drawn), "families": ";".join(sorted({r["family_class"] for r in drawn})), "labeled_roots": ";".join(labeled),
                       "scene_manifest_sha256": manifest["manifest_sha256"]})
        if e["kind"] == "combined":
            for stem in PREVIEW_FIGURES.split(","):
                for path in (e["source"] / "outputs/figures" / f"{stem}.png", e["source"] / "outputs/figures" / f"{stem}.sidecar.json"):
                    if path.is_file():
                        (out / "previews" / e["label"]).mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(path, out / "previews" / e["label"] / path.name)
        print(f"[assemble scene] {e['label']} kind={e['kind']} drawn={len(drawn)} not_drawn={len(rows) - len(drawn)} masks={sum(1 for m in masks if m['scene'] == e['label'])} -> {target.relative_to(out)}", flush=True)

    labels_dir = out / "labels"
    table(labels, labels_dir / "damage_labels")
    table(masks, labels_dir / "masks")
    table(checks, labels_dir / "label_overlay_checks")
    if repeat_rows:
        table(repeat_rows, labels_dir / "repeat_verdicts")
    table(leak_rows, labels_dir / "leak_check")
    retired = rel.retired_label_ids(carried, labels)
    if carried:
        table(retired, labels_dir / "retired_label_ids")
    shutil.copy2(map_path, labels_dir / map_path.name)
    for name, rows in (("SCENES.csv", scenes), ("ANOMALIES.csv", anomalies)):
        pd.DataFrame(rows).to_csv(out / name, index=False)
    print(f"[assemble labels] damage_labels={len(labels)} masks={len(masks)} labeled_roots={len(checks)} all_pass={all(c['status'] == 'PASS' for c in checks)} "
          f"carried_ids={sum(row['label_id'] in {p['label_id'] for p in carried.values()} for row in labels)} of {len(carried)} retired={len(retired)} "
          f"{ {r['retired_label_id'].rsplit(':', 2)[1] + ':' + r['key']: r['reason'] for r in retired} }", flush=True)

    figures = []
    spot = next(e for e in entries if e["label"] == spec["atlas"]["scene"])
    atlas_dir = out / "atlas"
    atlas_rows = [r for r in labels if r["scene"] == spot["label"] and r["drawn"]]
    renders, lwir_dir = spot["source"] / "outputs/renders", spot["source"] / "outputs/lwir"
    lwir_table = atlas.lwir_rows(spot["source"] / "outputs/tables/observability_lwir.csv")
    family_presets = json.loads((out / "combined" / spot["label"] / "lighting_presets.json").read_text(encoding="utf-8"))["family_presets"]
    for sidecar in sorted(renders.glob("combined__*__calibration.sidecar.json")):
        figures.append(atlas.overview(renders, sidecar.name.split("__")[1], atlas_rows, atlas_dir, spot["label"]))
    from programs.segment_frame import v_frame

    layout = json.loads((PACKAGE_ROOT / spec["flight_layout"]).read_text(encoding="utf-8"))
    _, primary, v1, v2, v3 = v_frame(stage, layout["frame"]["scene_anchors"])
    figure_rows = [r for r in labels if r["family_class"] == "segment_figure" and r["drawn"]]
    mirror_rows = [r for r in atlas_rows if r["family_class"] == "micrometeoroid_crater"] + figure_rows
    segment_labels = {k: v.split(" (")[0].replace("primary mirror segment ", "") for k, v in names.items() if "primary mirror segment" in v and k.startswith(tuple(spec["atlas"]["mirror_roots"]))}
    figures.append(atlas.plan(stage_file, sorted(segment_labels), mirror_rows, (primary, v2, v3), f"{spot['label']} and figure_c3: primary mirror seen from the front (+V2 right, +V3 up), segments by flight label, every mirror damage site",
                              "plan_primary_mirror.png", atlas_dir, segment_labels))
    shield_rows = [r for r in atlas_rows if r["family_class"] in ("film_perforation", "membrane_or_panel_tear")]
    figures.append(atlas.plan(stage_file, spec["atlas"]["sunshield_roots"], shield_rows, (primary, v2, v1), f"{spot['label']}: sunshield seen from the Sun side (+V2 right, +V1 up), every perforation and tear site",
                              "plan_sunshield.png", atlas_dir, {}))
    for row in atlas_rows:
        figures.append(atlas.site_panel(renders, lwir_dir, lwir_table, out / "combined" / spot["label"], family_presets[row["anomaly_key"]], row, atlas_dir))
    figures.append(atlas.gallery(renders, out / "combined" / spot["label"], family_presets, atlas_rows, atlas_dir, spot["label"]))
    table(atlas.difference_audit(renders, out / "combined" / spot["label"], family_presets, atlas_rows, spot["label"]), labels_dir / "difference_audit")
    figures.append(atlas.lwir_overview(lwir_dir, lwir_table, atlas_rows, atlas_dir, spot["label"]))
    lwir_record = lwir_whole_telescope(spec, spot, renders, lwir_dir, atlas_rows, atlas_dir, labels_dir, figures)
    pd.DataFrame(figures).to_csv(atlas_dir / "ATLAS_INDEX.csv", index=False)
    if GUIDE.is_file():
        shutil.copy2(GUIDE, out / "GUIDE.md")

    families = sorted({r["family_class"] for r in labels if r["drawn"]})
    entry = write_entry_stage(out, spot, deliverable)
    readme = render_readme(spec, pin, scenes, labels, checks, figures, families, commit, on_main)
    (out / "README.md").write_text(readme, encoding="utf-8")
    sealed_all = all(e["is_sealed"] for e in entries)
    entry_point = (f"git-temu clone && cd jwst_inspect/digital_twin && git checkout {commit} && srun -p interactive --gres=shard:user:1 --cpus-per-task=4 --mem=32G "
                   f"python tools/assemble_anomaly_scenes.py --release {args.release} --out <dir>")
    reproduce = scene_lib.reproduce_record("jwst-inspect/jwst_inspect", commit, entry_point=entry_point,
                                           environment=f"kernel jwst-dt from the shared Miniforge; Python {sys.version.split()[0]}", inputs=[stage_file], run_record=f"slurm:{job}",
                                           extra={"deliverable": deliverable, "version": version, "release_spec": str(args.release), "scene_pin": pin,
                                                  "scene_runs": [{k: s[k] for k in ("scene", "source_attempt", "sealed_record", "slurm_job", "run_mode", "commit", "scene_manifest_sha256")} for s in scenes],
                                                  "label_map": spec["label_map"], "lwir": lwir_record, "entry_stage": entry["entry"], "commit_state": "on canonical main" if on_main else ("dirty working tree" if dirty else "topic branch"),
                                                  "publishable": bool(sealed_all and on_main and not dirty),
                                                  "not_publishable_because": [*([] if sealed_all else ["a source attempt is not sealed yet"]), *([] if on_main else ["commit not yet on canonical main"]), *(["dirty working tree"] if dirty else [])]})
    scene_lib.write_json_atomic(out / "REPRODUCE.json", reproduce)
    leaks = scene_lib.private_path_scan(out)
    for name, found in leaks.items():
        print(f"[assemble private path] file={name} paths={found[:3]}", flush=True)
    manifest = scene_lib.write_manifest(out, "DELIVERABLE_MANIFEST.csv")
    print(f"[assemble done] scenes={len(scenes)} labels={len(labels)} masks={len(masks)} figures={len(figures)} families={families} sealed_all={sealed_all} on_main={on_main} "
          f"private_path_files={len(leaks)} files={manifest['files']} bytes={manifest['total_bytes']} manifest_sha256={manifest['manifest_sha256'][:12]} elapsed_s={time.perf_counter() - t0:.0f} out={out}", flush=True)
    if leaks:
        raise RuntimeError(f"{len(leaks)} files name private paths; fix them at the generating run, not here")


def lwir_whole_telescope(spec: dict, spot: dict, renders: Path, lwir_dir: Path, rows: list[dict], atlas_dir: Path, labels_dir: Path, figures: list[dict]) -> dict:
    """Rebuild the flagship's LWIR scene under both rules, refuse unless the rule its run of record used reproduces every recorded window, then render the whole telescope and the detection matrix."""
    from dtlib import lwir_scene  # Warp traces on the granted GPU

    hot = json.loads((spot["root"] / "thermal/hot_spots.json").read_text(encoding="utf-8"))
    cp3_source, cp3_sealed, cp3_is_sealed = resolve(spec["study"], hot["cp3_attempt"])
    truth = json.loads((spot["root"] / "truth/simulator_truth.json").read_text(encoding="utf-8"))
    views = json.loads((spot["root"] / "views.json").read_text(encoding="utf-8"))
    recorded = pd.read_csv(spot["source"] / "outputs/tables/observability_lwir.csv")
    case_path = spot["source"] / "outputs/tables/lwir_boundary_case.json"
    case_doc = json.loads(case_path.read_text(encoding="utf-8")) if case_path.is_file() else {"case": "none", "boundaries": {}}
    boundaries = lwir_scene.recorded_boundaries(case_doc, cp3_source, THERMAL_CONFIG)
    print(f"[assemble lwir boundaries] case={case_doc['case']} { {k: (v['temperature_k'], v['emittance']) for k, v in boundaries.items()} } recorded_in={case_path.name if case_path.is_file() else 'none'}", flush=True)
    scenes, port_rows = {}, []
    for rule in lwir_scene.RULES:
        scenes[rule] = lwir_scene.LwirScene(spot["root"], truth, cp3_source, THERMAL_CONFIG, LWIR_SPEC, PACKAGE_ROOT / spec["combined_config"], rule, boundaries=boundaries)
        port_rows += lwir_scene.port_check(scenes[rule], lwir_dir, recorded, views)
    rule_of_record = lwir_scene.run_rule(spot["source"] / "outputs/tables")
    record_rows = [r for r in port_rows if r["rule"] == rule_of_record]
    reproduced = sum(r["reproduces"] for r in record_rows)
    print(f"[assemble lwir port] run of record used the {rule_of_record} rule, which reproduces {reproduced} of {len(record_rows)} recorded windows; "
          f"{ {rule: sum(not r['reproduces'] for r in port_rows if r['rule'] == rule) for rule in lwir_scene.RULES if rule != rule_of_record} } windows change under the other rule", flush=True)
    if reproduced != len(record_rows):
        raise RuntimeError(f"the LWIR scene does not reproduce the run of record: {[(r['key'], r['view']) for r in record_rows if not r['reproduces']]}")
    table(port_rows, labels_dir / "lwir_port_check")
    whole_rows = []
    for sidecar in sorted(renders.glob("combined__*__calibration.sidecar.json")):
        made, verdicts = atlas.lwir_whole(scenes, renders, sidecar.name.split("__")[1], rows, atlas_dir, spot["label"], rule_of_record)
        figures.extend(made)
        whole_rows += verdicts
    table(whole_rows, labels_dir / "lwir_whole_telescope")
    made, cells = atlas.detection_matrix(spot["source"] / "outputs/tables/observability.csv", spot["source"] / "outputs/tables/observability_lwir.csv", port_rows, whole_rows, rows, atlas_dir, spot["label"], rule_of_record)
    figures.append(made)
    table(cells, labels_dir / "detection_matrix")
    return {"cp3_record": str(cp3_sealed.parent), "cp3_read_from": "sealed record" if cp3_is_sealed else "attempt", "rules": lwir_scene.RULES, "detect_sigma": lwir_scene.DETECT_SIGMA,
            "rule_of_record": rule_of_record, "record_rule_reproduces": f"{reproduced} of {len(record_rows)}", "port_tolerance_k": lwir_scene.PORT_TOL_K,
            "boundary_case": case_doc["case"], "boundaries": boundaries}


def write_entry_stage(out: Path, spot: dict, deliverable: str) -> dict:
    """One stage at the version root that opens the flagship scene with its damage labels, the file a launcher or a consumer opens without knowing the layout."""
    from pxr import Sdf, Usd, UsdGeom

    target = out / "combined" / spot["label"] / ENTRY_SCENE
    if not target.is_file():
        raise RuntimeError(f"the flagship has no {ENTRY_SCENE} to open from the version root")
    flagship = Usd.Stage.Open(str(target))
    path = out / f"{deliverable.split('/')[-1]}.usda"
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths.append(f"./{target.relative_to(out).as_posix()}")
    layer.defaultPrim = flagship.GetDefaultPrim().GetName() if flagship.GetDefaultPrim() else "World"
    layer.customLayerData = {"scene": spot["label"], "opens": target.relative_to(out).as_posix(), "note": "the flagship combined anomaly scene with its damage labels; open this file from the version root"}
    layer.Save()
    stage = Usd.Stage.Open(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, UsdGeom.GetStageMetersPerUnit(flagship))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.GetStageUpAxis(flagship))
    stage.GetRootLayer().Save()
    reopened = Usd.Stage.Open(str(path))
    prims = sum(1 for _ in reopened.Traverse())
    print(f"[assemble entry] {path.name} -> {target.relative_to(out)} default_prim={reopened.GetRootLayer().defaultPrim} prims={prims}", flush=True)
    if prims == 0:
        raise RuntimeError(f"{path} composes no prims")
    return {"entry": path.name, "opens": target.relative_to(out).as_posix(), "prims": prims}


def render_readme(spec: dict, pin: dict, scenes: list[dict], labels: list[dict], checks: list[dict], figures: list[dict], families: list[str], commit: str, on_main: bool) -> str:
    """The deliverable README: what is in this version, where every damage is, its labels, images, loading and reproduction."""
    drawn = [r for r in labels if r["drawn"]]
    flagship = spec["atlas"]["scene"]
    damage_lines = "\n".join(
        f"- **{r['anomaly_key']} {r['family_class']}:** {float(r['characteristic_size_m']) * 1e3:.3g} mm on {r['location']}, centroid ({float(r['x_m']):.3f}, {float(r['y_m']):.3f}, {float(r['z_m']):.3f}) m; "
        f"severity {r.get('severity_band') or 'not banded'}; approval {r.get('approval_state') or 'none'} ({r.get('approval_decision') or 'no decision'}); label id `{r['label_id']}`."
        for r in drawn if r["scene"] == flagship)
    not_drawn = "\n".join(f"- **{r.get('family_class')} ({r['scene']}):** {r.get('reason')}" for r in labels if not r["drawn"] and r["scene"] == flagship)
    scene_lines = "\n".join(f"- **{s['scene']}:** {s['kind']}, {s['drawn']} drawn and {s['not_drawn']} not drawn ({s['families'].replace(';', ', ')}); run `{s['source_attempt']}`, job {s['slurm_job']}; sealed record `{s['sealed_record']}`." for s in scenes)
    family_lines = "\n".join(f"- **{f}:** {sum(1 for r in drawn if r['family_class'] == f)} drawn records across {len({r['scene'] for r in drawn if r['family_class'] == f})} scenes." for f in families)
    figure_lines = "\n".join(f"- `atlas/{f['figure'] if '/' in f['figure'] else f['figure']}`" for f in figures if not f["figure"].startswith("site_")) + "\n- `atlas/sites/site_<key>.png`: one panel per damage site of the flagship scene, survey and close-up visible frames and the LWIR frames where rendered."
    return f"""# JWST Anomaly Scenes {spec['version']}

## Contents

- [1. What This Version Is](#1-what-this-version-is)
- [2. Layout](#2-layout)
- [3. Scenes](#3-scenes)
- [4. Damages In The Flagship Scene](#4-damages-in-the-flagship-scene)
- [5. Labels For Supervised Training](#5-labels-for-supervised-training)
- [6. Damage Atlas](#6-damage-atlas)
- [7. Loading A Scene](#7-loading-a-scene)
- [8. Swapping Versions](#8-swapping-versions)
- [9. Reproduction](#9-reproduction)

## 1. What This Version Is

- **Deliverable:** `{spec['deliverable']}` {spec['version']}, task cards {', '.join(spec['task_cards'])}, decisions {', '.join(spec['decisions'])}.
- **Base scene:** every scene sublayers `{pin['stage']}` (`{pin['deliverable']}` {pin['version']}, manifest `{pin['manifest_sha256']}`); the damage is added in its own layers and never edits the base.
- **Families drawn:** {', '.join(families)}; damage is true scale, from features below any camera's resolution to ones visible at survey range.
- **Guide:** `GUIDE.md` explains what each damage is, how it was simulated, how it can be detected and with which sensor, what this version leaves out, and the realism improvements planned.

## 2. Layout

- **{spec['deliverable'].split('/')[-1]}.usda:** the version's entry stage; it sublayers `combined/{flagship}/anomaly_scene_labeled.usda`, so opening it from the version root loads the flagship with its damage labels.
- **combined/:** multi-damage scenes over the pinned stage; `{flagship}` is the flagship with every drawn site.
- **single/:** the scene each damage run of record wrote, one family per scene.
- **labels/:** `damage_labels.csv` and `.parquet` (one row per damage, drawn or not), `masks.csv` and `.parquet` (every mask file with its view, preset, footprint, pixel count and digest), `{Path(spec['label_map']).name}` (frozen ids), `label_overlay_checks.csv`, `difference_audit.csv` (per flagship damage and view, RGB and normals changes inside and outside the dilated mask, showing why difference images are not labels), `lwir_port_check.csv` (every recorded LWIR window re-rendered under both LWIR rules against the run of record), `lwir_whole_telescope.csv` (each sunshield site's verdict in the inspector LWIR camera's whole-telescope frame per pose and rule), `detection_matrix.csv` (every damage against every channel, range and rule), `repeat_verdicts.csv` (each repeated footprint's states and contrast counts across launches, and the marginal verdict) and `retired_label_ids.csv` (every earlier id this version does not carry, and why).
- **atlas/:** annotated whole-observatory views, plan maps of the mirror and sunshield, per-site panels, the LWIR overview, the whole-telescope visible and LWIR comparisons and the detection matrix, each beside a sidecar; `atlas/lwir_whole/` holds the whole-telescope LWIR maps and inspector frames as arrays.
- **previews/:** the combined runs' own figures with their sidecars.
- **SCENES.csv, ANOMALIES.csv:** one row per scene and per damage; `RELEASE.json` in each scene names its sealed record.

## 3. Scenes

{scene_lines}

## 4. Damages In The Flagship Scene

{family_lines}

{damage_lines}

Not drawn in `{flagship}`, each a truth row with its reason:

{not_drawn or '- None.'}

## 5. Labels For Supervised Training

- **Rows:** `labels/damage_labels.csv` holds every damage with its stable `label_id`, `damage_id` from the frozen map, family, host prim, location, centroid and normal in metres, size and its meaning, physical quantities, severity band, physics run, scene run, approval, gaps and the best visible-camera label per footprint.
- **Masks:** `labels/masks.csv` indexes every `masks/*.npy` (boolean, image rows by columns) by scene, damage, footprint, lighting preset and view, for the views each scene declares in `views.json`.
- **Any camera:** open `anomaly_scene_labeled.usda` (`anomaly_scene_recorded_labeled.usda` and `anomaly_scene_arrested_labeled.usda` for tears) to get the same scene with `semantics:labels:damage`, `:damage_part` and `:anomaly` on every damage subtree beside the host's own `semantics:labels:class`; a semantic annotator asked for type `damage` returns damage pixels from any viewpoint. Every labeled root was opened and checked: {sum(1 for c in checks if c['status'] == 'PASS')} of {len(checks)} pass (`labels/label_overlay_checks.csv`).
- **Below resolution:** a damage whose footprint label is `damaged_below_resolution` or `damaged_unresolved` in a view is present in the scene and in the mask but is not an observable positive in that image; train image-only detectors on the observable labels and keep the rest as hard negatives or as truth for range-aware evaluation.
- **Access:** truth is supervision and evaluation only; it never reaches a sensor-conditioned policy input.

## 6. Damage Atlas

{figure_lines}

## 7. Loading A Scene

- **Entry:** open `{spec['deliverable'].split('/')[-1]}.usda` at the version root for the flagship with its labels; the digital-twin-demo launcher opens the same file.
- **Damaged:** open `anomaly_scene.usda` in USD Composer or Isaac Sim; tears carry `anomaly_scene_recorded.usda` (the recorded tear) and `anomaly_scene_arrested.usda` (arrested at the rip-stop).
- **Healthy:** `healthy_scene.usda` is the same stage and cameras without damage, for matched pairs.
- **Cameras and lighting:** `views.json` names each damage's survey, close-up and diagnostic views; the stage's `/World/Environment` lighting variants carry the presets in `lighting_presets.json`.
- **Thermal:** `thermal/hot_spots.json` and its profiles carry the sunshield hot spots the LWIR channel reads.

## 8. Swapping Versions

- **Pin:** build on `/data/shared/assets/digital_twin/jwst_anomaly_scenes/current/`, and record the resolved `versions/<version>/` path and its `manifest_sha256` in every run.
- **Stable across versions:** scene labels in `SCENES.csv`, each `label_id` (form `<deliverable>@<version>:<scene>:<key>`, minted once) for as long as its damage exists, the column names of `labels/`, and the label map, whose ids are only ever appended; `labels/retired_label_ids.csv` lists every earlier id this version does not keep.
- **Changes between versions:** a new version lists what changed here and keeps the previous version readable under `versions/`.
{chr(10).join(f"- **Changed in {spec['version']}:** {change}." for change in spec.get('changes') or ['first version'])}

## 9. Reproduction

- **Record:** `REPRODUCE.json` names commit `{commit}` ({'on canonical main' if on_main else 'not yet on canonical main'}), the release spec, the pinned stage and every scene run's sealed record.
- **Scene runs:** each scene's own `REPRODUCE.json` is its run's record at the time it ran; `RELEASE.json` beside it names the sealed record this version reads.
"""


if __name__ == "__main__":
    main()
