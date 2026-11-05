"""Cycle C part 2 (findings 12-17): offline HTML scrub, reproduction inputs into the run tree, registry coverage enforced over the final manifest, packaging report written before the bundle, detached release index binding everything the bundle cannot cover, and packaging telemetry running through the MLflow close. Anchored insertions on the generated package_run.py; no long transcriptions."""
import ast
import json
import re
from pathlib import Path

p = Path("/data/groups/digital_twin/phase_1_week_1_2/phase1_weeks1_2.ipynb")
nb = json.loads(p.read_text())


def cell(i):
    return "".join(nb["cells"][i]["source"])


def put(i, s):
    nb["cells"][i]["source"] = s.splitlines(keepends=True)


# ---- notebook side: versions record for the bundle (cell 7, after the harness has everything measured) ----
s7 = cell(7)
anchor = 'step_done("harness", telemetry_cols=len(TEL.rows[-1]), plan=PLAN_HASH_STATE, mlflow="on" if MLFLOW_ON else "off")'
assert s7.count(anchor) == 1
s7 = s7.replace(anchor, '''versions_record = {
    "python": platform.python_version(), "interpreter": sys.executable, "kernel": platform.release(), "os": platform.platform(),
    "nvidia_driver": pynvml.nvmlSystemGetDriverVersion(), "gpus": _gpus, "container": _isaac_img.name, "container_sha256": _isaac_digest,
    "renderer": "Omniverse RTX (PathTracing and RealTimePathTracing) inside the pinned Isaac Sim container", "ffmpeg": _ffmpeg_ver,
}
atomic_write_text(RUN_ROOT / "baseline/versions.json", json.dumps(versions_record, indent=2, default=str), producer="3 harness", note="driver, CUDA runtime container, OS, kernel, and renderer versions for the reproduction bundle")
''' + anchor)
put(7, s7)

s27 = cell(27)
i0 = s27.find("PACKAGE_SCRIPT = '''")
i1 = s27.find("'''", i0 + len("PACKAGE_SCRIPT = '''"))
assert i0 > 0 and i1 > i0, "PACKAGE_SCRIPT literal not found"
ps = s27[i0 + len("PACKAGE_SCRIPT = '''"):i1]

# 1. Imports the additions need.
m = re.search(r"\nimport tarfile\n", ps) or re.search(r"\nimport tempfile\n", ps)
assert m, "import anchor missing"
ps = ps[:m.end()] + "import platform\nimport re\nimport shutil\n" + ps[m.end():]

# 2. Offline HTML scrub right after the export step.
a = 'step("html_export", t0, bytes=html_out.stat().st_size)'
assert ps.count(a) == 1
ps = ps.replace(a, a + '''
    # A reproduction bundle renders with zero network access: plots are embedded images, so the CDN loaders (RequireJS, MathJax) are dropped and the export becomes the static rendered record.
    html_text = html_out.read_text()
    cdn_tags = re.findall(r"<script[^>]*src=\\"https?://[^\\"]*\\"[^>]*>\\\\s*</script>|<link[^>]*href=\\"https?://[^\\"]*\\"[^>]*/?>", html_text)
    for tag in cdn_tags:
        html_text = html_text.replace(tag, "")
    html_out.write_text(html_text)
    leftovers = re.findall(r"https?://cdn[^\\"\\')]+", html_text)
    assert not leftovers, f"HTML still references a network host after the scrub: {leftovers[:3]}"
    step("html_offline", t0, cdn_tags_removed=len(cdn_tags))''')

# 3. Reproduction inputs into the run tree after the PDF step (before the manifest walks the tree).
b = 'step("review_pdf", t0, bytes=pdf_out.stat().st_size)'
assert ps.count(b) == 1
ps = ps.replace(b, b + '''

    t0 = time.time()
    baseline = run_root / "baseline"
    import nbformat
    source_nb = nbformat.read(str(p1_root / "phase1_weeks1_2.ipynb"), as_version=4)
    for nb_cell in source_nb.cells:
        if nb_cell.cell_type == "code":
            nb_cell.outputs, nb_cell.execution_count = [], None
    nbformat.write(source_nb, str(run_root / "src/phase1_weeks1_2_source.ipynb"))
    for name in ("requirements.txt", "run_full.sbatch", "README.md"):
        shutil.copy2(p1_root / name, baseline / name)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True)
    (baseline / "environment_lock.txt").write_text(freeze.stdout)
    step("reproduction_inputs", t0, source_notebook=True, environment_lock=len(freeze.stdout.splitlines()))''')

# 4. Move the telemetry stop to the very end (keep the sacct capture pre-manifest) and enforce registry coverage before the manifest.
tel_block = re.search(r"\n    # 2\. Packaging telemetry.*?step\(\"packaging_telemetry\", t0, samples=len\(tel_rows\)\)\n", ps, re.S)
assert tel_block, "telemetry block not found"
ps = ps.replace(tel_block.group(0), '''
    # Slurm accounting snapshot lands in the tree before the manifest; the packaging telemetry itself keeps sampling until after the MLflow close and binds through the release index.
    t0 = time.time()
    sacct_env = os.environ.get("SLURM_JOB_ID", "")
    if sacct_env:
        sacct = subprocess.run(["sacct", "-j", sacct_env, "--format=JobID,MaxRSS,CPUTime,Elapsed,State", "-P"], capture_output=True, text=True)
        (run_root / "outputs/logs" / f"sacct_packaging_{args.run_id}.txt").write_text(sacct.stdout)
    step("sacct_snapshot", t0, captured=bool(sacct_env))
''')

c = re.search(r"\n(    t0 = time\.time\(\)\n\s+manifest_csv = run_root / \"outputs/final_manifest\.csv\")", ps) or re.search(r"\n(    manifest_csv = run_root / \"outputs/final_manifest\.csv\")", ps)
assert c, "manifest anchor missing"
coverage_block = '''
    # Registry coverage is a release gate (review finding 13): every final-manifest path carries exactly one current provenance record, exports included; orphans and references to missing files fail packaging.
    t0 = time.time()
    registry_file = reports / "artifact_registry.jsonl"
    registry_rows = [json.loads(line) for line in open(registry_file)] if registry_file.exists() else []
    def register(path, note):
        row = {"path": str(path.relative_to(run_root)), "run_id": args.run_id, "producer": "13 package_run", "sha256": sha256_file(path),
               "bytes": path.stat().st_size, "parameter_hash": registry_rows[0]["parameter_hash"] if registry_rows else "", "created_utc": utc_now(), "sources": [], "note": note}
        registry_rows.append(row)
        with open(registry_file, "a") as handle:
            handle.write(json.dumps(row, default=str) + "\\n")
    for produced, why in ((html_out, "offline executed HTML"), (pdf_out, "concise review PDF"), (run_root / "src/phase1_weeks1_2_source.ipynb", "unexecuted source notebook"),
                          (baseline / "requirements.txt", "requirements lock copy"), (baseline / "run_full.sbatch", "Slurm entry point copy"),
                          (baseline / "README.md", "run-matched README copy"), (baseline / "environment_lock.txt", "explicit environment export")):
        if produced.exists():
            register(produced, why)
    if (exports / "phase1_weeks1_2_executed.ipynb").exists():
        register(exports / "phase1_weeks1_2_executed.ipynb", "executed notebook copy")
''' + c.group(1)
ps = ps.replace("\n" + c.group(1), coverage_block, 1)

d = 'step("final_manifest", t0, files=len(rows))'
assert ps.count(d) == 1
ps = ps.replace(d, d + '''

    t0 = time.time()
    volatile = tuple(g.strip() for g in os.environ.get("DT_P1_REGISTRY_VOLATILE_GLOBS", "**/.ipynb_checkpoints/**,**/*.tmp,**/cufile.log,outputs/logs/run_*.log").split(","))
    import fnmatch
    manifest_paths = {r["path"] for r in rows if not any(fnmatch.fnmatch(r["path"], g) for g in volatile)}
    latest_registry = {}
    versioned = 0
    for row in registry_rows:
        if row["path"] in latest_registry:
            versioned += 1
        latest_registry[row["path"]] = row
    missing_provenance = sorted(manifest_paths - set(latest_registry))
    orphan_refs = sorted(path for path in latest_registry if not (run_root / path).exists())
    coverage = (len(manifest_paths) - len(missing_provenance)) / len(manifest_paths) if manifest_paths else 0.0
    step("registry_coverage", t0, coverage=round(coverage, 6), missing=len(missing_provenance), orphans=len(orphan_refs), versioned_rows=versioned)
    assert not orphan_refs, f"registry references {len(orphan_refs)} missing file(s): {orphan_refs[:5]}"
    assert coverage == 1.0, f"registry coverage {coverage:.4f} below 1.0; {len(missing_provenance)} manifest path(s) carry no provenance record: {missing_provenance[:8]}"''')

# 5. Packaging report before the bundle; detached release index after verification; telemetry stop after the MLflow close.
e = re.search(r"\n(    bundles = p1_root / \"bundles\")", ps)
assert e, "bundle anchor missing"
report_block = '''
    # The packaging report is written before the bundle so the bundle can carry it; post-bundle facts bind through the detached release index instead.
    report_path = reports / "packaging_report.json"
    record["report_written_before_bundle"] = True
    with open(report_path, "w") as handle:
        json.dump(record, handle, indent=2, default=str)
    register(report_path, "packaging report, pre-bundle")
    manifest_sha_pre = None
''' + e.group(1)
ps = ps.replace("\n" + e.group(1), report_block, 1)

f_anchor = 'step("extract_verify", t0, verified=len(rows), mismatched=0)'
assert ps.count(f_anchor) == 1
ps = ps.replace(f_anchor, f_anchor + '''

    t0 = time.time()
    manifest_sha = sha256_file(manifest_csv)
    release_index = {
        "run_id": args.run_id, "written_utc": utc_now(),
        "bundle": bundle_path.name, "bundle_sha256": bundle_sha, "bundle_bytes": bundle_path.stat().st_size,
        "sha256sums_sha256": sha256_file(sums_path), "final_manifest_sha256": manifest_sha,
        "executed_html_sha256": sha256_file(html_out), "review_pdf_sha256": sha256_file(pdf_out),
        "packaging_report_sha256": sha256_file(report_path),
        "note": "detached attestation: binds the verified bundle to the exports and the packaging report; anything outside the bundle is covered here",
    }
    release_index_path = bundles / f"phase1_{args.run_id}.release_index.json"
    with open(str(release_index_path) + ".tmp", "w") as handle:
        json.dump(release_index, handle, indent=2)
    os.replace(str(release_index_path) + ".tmp", release_index_path)
    step("release_index", t0, sha256=sha256_file(release_index_path)[:16])''')

g = re.search(r"\n(    record\.update\(\{\"finished_utc\": utc_now\(\).*)", ps)
assert g, "record.update anchor missing"
ps = ps[:g.start(1)] + '''    # Telemetry stops only now, after manifest, bundle, verification, and the MLflow close, so the reported runtime is verified-release runtime; the file lands outside the bundle and binds through the release index.
    tel_rows = tel.stop()
    tel_json = run_root / "outputs/logs" / f"telemetry_packaging_{args.run_id}.json"
    with open(str(tel_json) + ".tmp", "w") as handle:
        json.dump(tel_rows, handle, indent=2)
    os.replace(str(tel_json) + ".tmp", tel_json)
    release_index["packaging_telemetry_sha256"] = sha256_file(tel_json)
    release_index["packaging_telemetry_samples"] = len(tel_rows)
    with open(str(release_index_path) + ".tmp", "w") as handle:
        json.dump(release_index, handle, indent=2)
    os.replace(str(release_index_path) + ".tmp", release_index_path)
''' + ps[g.start(1):]

s27 = s27[:i0 + len("PACKAGE_SCRIPT = '''")] + ps + s27[i1:]
put(27, s27)

compile(ps, "<package_run>", "exec")
for i in (7, 27):
    ast.parse(cell(i))
p.write_text(json.dumps(nb, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
print("cycle C part 2 applied; package_run compiles")
