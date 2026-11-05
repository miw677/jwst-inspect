"""The publication assembler and the hydration of a private attempt from the package, on a synthetic attempt with the same receipt shapes."""

import csv
import json
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from observatory.common import sha256
from observatory.launching import file_identity
from observatory.layout import package_root
from observatory.publication import (
    assemble,
    checked_suites,
    checked_sweep,
    closed_log_receipts,
    finalize,
    hydrate,
    parse_issues,
    parse_requirements,
    substitute,
    suite_test_identity,
    verify_publication,
)
from observatory.presentation import VERITAS_TRANSFER_DISCLOSURE
from observatory.readiness import source_identity

SESSION = "a" * 32


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n")


def minimal_pdf(text):
    """A valid one-page PDF that draws text, built byte by byte so pdftotext reads it as it reads an exported proof."""
    stream = f"BT /F1 12 Tf 20 100 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 200] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = bytearray(b"%PDF-1.4\n"), []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1) + b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objects) + 1, xref)
    return bytes(out)


def synthetic_attempt(root):
    """A miniature attempt: config, a pointer-selected manifest with absolute paths, a raw input, a stage with an absolute asset reference, a mission archive and a VERITAS manifest."""
    from pxr import Sdf

    (root / "inputs/sky").mkdir(parents=True)
    catalog = root / "inputs/sky/stars.csv"
    catalog.write_text("ra,dec\n0,0\n")
    write_json(catalog.with_name(catalog.name + ".source.json"), {"url": "https://example.invalid/stars.csv", "path": str(catalog)})
    write_json(root / "outputs/config.json", {"year": 2026, "epoch_utc": "2026-06-10T00:00:00", "star_ra_offset_deg": 0.0})
    texture = root / "outputs/textures/earth.png"
    texture.parent.mkdir(parents=True)
    texture.write_bytes(b"\x89PNG synthetic")
    write_json(root / "outputs/sky/abc/manifest.json", {"catalog": str(catalog), "texture": str(texture), "package": str(package_root() / "assets/materials/observatory")})
    write_json(root / "outputs/sky/latest.json", {"directory": str(root / "outputs/sky/abc"), "sha256": sha256(root / "outputs/sky/abc/manifest.json")})
    stage_dir = root / "outputs/validation/scene_adapter/s1/scene"
    stage_dir.mkdir(parents=True)
    stage = stage_dir / "solar_system_observatory.usdc"
    layer = Sdf.Layer.CreateNew(str(stage))
    prim = Sdf.CreatePrimInLayer(layer, "/World/Earth")
    attribute = Sdf.AttributeSpec(prim, "inputs:texture", Sdf.ValueTypeNames.Asset)
    attribute.default = Sdf.AssetPath(str(texture))
    layer.Save()
    write_json(root / "outputs/assets/veritas/v1/manifest.json", {"schema": "veritas", "engineering": str(root / "outputs/assets/veritas/v1/engineering.json")})
    write_json(root / "outputs/assets/veritas/v1/engineering.json", {"mass_kg": 1.0})
    archive = root / "outputs/mission/veritas_mission_v1/sequence/q1/archive/mission_archive.json"
    write_json(archive, {"coverage": {"start_utc": "2026-06-10T11:30:00", "end_utc": "2026-11-13T19:08:41"}, "segments": [{"name": "ascent"}, {"name": "leg_a"}], "first_leg_record": str(root / "outputs/mission/veritas_mission_v1/legs/leg_a/l1/leg.json")})
    write_json(root / "outputs/mission/veritas_mission_v1/legs/leg_a/l1/leg.json", {"delta_v_m_s": 300.2})
    write_json(archive.parent / "latest.json", {"path": str(archive), "sha256": sha256(archive)})
    dependencies = {str(p): sha256(p) for p in (root / "outputs/config.json", root / "outputs/sky/latest.json", root / "outputs/sky/abc/manifest.json", catalog, catalog.with_name(catalog.name + ".source.json"), texture, stage)}
    write_json(root / "logs" / SESSION / "workload_inputs.json", {"runtime_image_sha256": "i" * 64, "source_runtime_sha256": "s" * 64, "scene_sha256": sha256(stage), "dependencies_sha256": "d" * 64, "dependencies": dependencies, "image_bound_mdl_modules": []})
    write_json(root / "logs" / SESSION / "launch.json", {"session": SESSION, "stage": str(stage), "stage_sha256": sha256(stage), "image": "/data/shared/containers/fixture.sqsh"})
    write_json(root / "logs" / SESSION / "status.json", {"session": SESSION, "status": "completed", "scheduler_job_id": "4242"})
    # the publication the attempt was hydrated from, outside the attempt as a shared version is
    publication = root.parents[3] / "shared/assets/fixture/versions/v1"
    write_json(publication / "handoff/manifest.json", {"schema": "fixture", "files": {}})
    write_json(root / "hydration.json", {"schema": "observatory-hydration-v1", "publication_root": str(publication), "publication_manifest_sha256": sha256(publication / "handoff/manifest.json")})
    (root / "logs" / SESSION / "isaac.log").write_text("[observatory] ready\n")
    write_json(root / "logs" / SESSION / "source_identity.json", source_identity(package_root()))
    return stage, archive


def synthetic_sweep(root, target):
    directory = root / "outputs/sequences" / target
    capture = root / "outputs/scientific" / target
    capture.mkdir(parents=True)
    buffer = capture / "data.bin"
    buffer.write_bytes(b"retained fixture pixels")
    manifest = capture / "manifest.json"
    write_json(manifest, {"files": [{"path": str(buffer), "sha256": sha256(buffer), "bytes": buffer.stat().st_size}]})
    components = [f"fixture_{index}" for index in range(8)]
    write_json(directory / "manifest.json", {"id": target, "count": 1, "status": "completed", "source_sha256": "fixture", "coverage": {"target": target}, "frames": [{"index": 0, "manifest": str(manifest), "manifest_sha256": sha256(manifest)}]})
    tables = {"coverage_summary.csv": [{"target": target, "component": label, "frames": 1, "frames_resolved": 1} for label in components], "coverage_frames.csv": [{"target": target, "component": label, "frame": 0, "pixels": 64, "resolved": True} for label in components]}
    for name, rows in tables.items():
        with (directory / name).open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    write_json(directory / "coverage_manifest.json", {"sequence": target, "target": target, "frames": 1, "components": components, "minimum_pixels": 64, "resolved_components": len(components), "files": {name: {"sha256": sha256(directory / name), "bytes": (directory / name).stat().st_size} for name in tables}})
    return directory


def synthetic_release_evidence(root):
    logs = root / "fixture_logs"
    logs.mkdir()
    log = logs / "implementation.md"
    log.write_text("Closed implementation fixture\n")
    index = logs / "index.csv"
    with index.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=["log_path", "sha256", "ended_pacific"])
        writer.writeheader()
        writer.writerow({"log_path": str(log), "sha256": sha256(log), "ended_pacific": "closed fixture"})
    source, tests = source_identity(package_root()), suite_test_identity(package_root())
    suites = []
    for lane in ("container", "venv", "mcp"):
        directory = root / "outputs/validation/component_suite" / lane
        identity = {"lane": lane, "source_identity": source, "test_identity": tests}
        write_json(directory / "command.json", {**identity, "selection": {"complete_lane": True}})
        write_json(directory / "result.json", {**identity, "source_unchanged": True, "tests_unchanged": True, "passed": True, "returncode": 0, "tests": 10, "skips": 0, "errors": 0, "failures": 0})
        suites.append(directory)
    mcp = root / "outputs/validation/mcp_live/fixture/result.json"
    write_json(mcp, {"status": "passed", "identity": {"session": SESSION}})
    targets = json.loads((package_root() / "config/observatory/reconstructed_targets.json").read_text())["targets"]
    reproduction = {"repository": "http://gittemu.invalid/jwst-inspect/jwst_inspect.git", "commit": "c" * 40}
    return {"closed_logs": [log], "log_index": index, "suite_receipts": suites, "sweeps": [synthetic_sweep(root, target["name"]) for target in targets], "mcp_receipt": mcp, "reproduction": reproduction}


def capabilities_receipt(path):
    write_json(
        path,
        {
            "result": {
                "session": SESSION,
                "presentation": {"schema": "observatory-director-catalog-v1", "controls": [{"section": "Transport", "label": "Play", "action": "play", "params": {}, "help": "Advance time.", "prerequisite": None}]},
                "actions": ["play", "focus"],
                "action_parameters": {"play": {"parameters": []}, "focus": {"parameters": [{"name": "target", "required": True}, {"name": "preset", "required": False, "default": "body"}]}},
                "commands": ["observatory.action", "observatory.capabilities"],
            }
        },
    )


class LedgerParsing(unittest.TestCase):
    def test_requirements_ledger_has_six_axes_per_entry(self):
        entries = parse_requirements(package_root() / "docs/handoffs/solar_system_observatory/handoff.md")
        self.assertGreaterEqual(len(entries), 20)
        for entry in entries:
            self.assertEqual(sorted(entry["status_axes"]), ["accepted", "component", "implemented", "loaded", "native", "published"])
            self.assertTrue(entry["id"].startswith("OBS-"))

    def test_issue_bullets_carry_their_section(self):
        issues = parse_issues(package_root() / "docs/handoffs/solar_system_observatory/warning_inventory.md")
        self.assertTrue(issues)
        self.assertTrue(all(issue["section"] and issue["title"] and issue["disposition"] for issue in issues))

    def test_substitution_prefers_the_longest_prefix_and_leaves_other_paths(self):
        subs = sorted({"/a": "/x", "/a/b": "/y"}.items(), key=lambda item: -len(item[0]))
        self.assertEqual(substitute({"p": "/a/b/c", "q": "/a/d", "r": "/ab/c", "s": ["/a"]}, subs), {"p": "/y/c", "q": "/x/d", "r": "/ab/c", "s": ["/x"]})


class RetainedDependencies(unittest.TestCase):
    def test_a_dependency_a_hydrated_attempt_already_retains_is_not_copied_again(self):
        from observatory.publication import portable_dependencies

        with tempfile.TemporaryDirectory() as temporary:
            root, source = Path(temporary) / "attempt", Path(temporary) / "package"
            root.mkdir()
            source.mkdir()
            checksum = "c" * 64
            files = {
                "inside": {f"inputs/publication_dependencies/{checksum}/bodies.csv": checksum},
                "external": {"/data/scratch/private/bodies.csv": checksum, "/data/scratch/private/other.csv": "d" * 64},
            }
            with patch.dict(os.environ, {"OBS_PUBLICATION_EXTERNAL_ROOTS": "/data/shared/assets"}):
                dependencies = portable_dependencies(root, source, files)
        self.assertEqual(dependencies["relocated"]["/data/scratch/private/bodies.csv"], f"inputs/publication_dependencies/{checksum}/bodies.csv")
        self.assertEqual(sorted(dependencies["copies"]), [f"inputs/publication_dependencies/{'d' * 64}/other.csv"])


class ReferencePathRekey(unittest.TestCase):
    def relocated(self, attempt, cache_manifest):
        import hashlib

        source = {"year": 2026, "kernels": {str(attempt / "inputs/kernels/de440s.bsp"): "k" * 64}}
        key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
        stale = "0" * 64
        old = attempt / "outputs/reference_paths/2026" / stale
        old.mkdir(parents=True)
        (old / "paths.npz").write_bytes(b"npz")
        manifest = {"schema": "observatory-reference-paths-v2", "year": 2026, "key": stale, "source": source, "path": str(old / "paths.npz"), "sha256": sha256(old / "paths.npz")}
        if cache_manifest:
            write_json(old / "manifest.json", manifest)
        write_json(attempt / "outputs/reference_paths.json", manifest)
        write_json(attempt / "outputs/reference_paths/selections/s1/result.json", {"manifest": manifest})
        return stale, key, old

    def check(self, cache_manifest):
        from observatory.publication import rekey_reference_paths

        with tempfile.TemporaryDirectory() as temporary:
            attempt = Path(temporary)
            stale, key, old = self.relocated(attempt, cache_manifest)
            rekeyed = rekey_reference_paths(attempt)
            new = attempt / "outputs/reference_paths/2026" / key
            self.assertEqual(rekeyed, {stale: {"key": key, "from": f"outputs/reference_paths/2026/{stale}", "to": f"outputs/reference_paths/2026/{key}"}})
            self.assertFalse(old.exists())
            records = [json.loads((attempt / "outputs/reference_paths.json").read_text()), json.loads((attempt / "outputs/reference_paths/selections/s1/result.json").read_text())["manifest"]]
            if cache_manifest:
                records.append(json.loads((new / "manifest.json").read_text()))
            for record in records:
                self.assertEqual(record["key"], key)
                self.assertEqual(record["path"], str(new / "paths.npz"))
            self.assertEqual(rekey_reference_paths(attempt), {})

    def test_the_selected_manifest_re_keys_its_cache_when_the_payload_carries_only_the_archive(self):
        self.check(cache_manifest=False)

    def test_a_cache_manifest_travelling_beside_its_archive_is_re_keyed_with_the_selection(self):
        self.check(cache_manifest=True)


class AssembleAndHydrate(unittest.TestCase):
    def setUp(self):
        try:
            import pxr  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("the layer rewrite needs pxr; run under the attempt validation environment")
        if shutil.which("git") is None:
            raise unittest.SkipTest("assembly commits through git, absent in this lane's container")
        # the synthetic package carries every raw subject itself; the shared datasets hold the real publication's bytes, not the fixture's
        environment = patch.dict(os.environ, {"OBS_KERNEL_ROOT": "attempt", "OBS_INPUT_ROOT_SKY": "attempt", "OBS_INPUT_ROOT_SURFACES": "attempt", "OBS_INPUT_ROOT_OCEAN": "attempt", "OBS_INPUT_ROOT_SOLAR": "attempt"})
        environment.start()
        self.addCleanup(environment.stop)
        self.temporary = tempfile.TemporaryDirectory()
        base = Path(self.temporary.name)
        self.source = base / "scratch/publisher/executions/att1"
        self.source.mkdir(parents=True)
        self.stage, self.archive = synthetic_attempt(self.source)
        self.capabilities = base / "capabilities.json"
        capabilities_receipt(self.capabilities)
        self.out = base / "scratch/publisher/publish/pkg"
        self.member_scratch = base / "scratch/member"
        self.attempt = self.member_scratch / "digital_twin/executions/att2"
        self.attempt.mkdir(parents=True)
        write_json(self.attempt / "attempt.json", {"schema": "digital-twin-attempt-v1"})
        self.evidence = synthetic_release_evidence(self.source)

    def tearDown(self):
        self.temporary.cleanup()

    def test_film_payload_preserves_required_survey_target_names(self):
        film = self.source / "outputs/film/take"
        film.mkdir(parents=True)
        (film / "mission.mp4").write_bytes(b"fixture recording")
        out = assemble(self.source, SESSION, self.out, self.source / "outputs/assets/veritas/v1/manifest.json", self.archive, self.capabilities, Path("/data/shared/assets/digital_twin/test_pkg"), films=[film], **self.evidence)
        publication = json.loads((out / "handoff/publication.json").read_text())
        self.assertEqual(sorted(publication["required_targets"]), sorted(item.name for item in self.evidence["sweeps"]))
        self.assertEqual((out / "film/take/mission.mp4").read_bytes(), b"fixture recording")
        verify_publication(out)

    def assemble_with(self, **changes):
        return assemble(self.source, SESSION, self.out, self.source / "outputs/assets/veritas/v1/manifest.json", self.archive, self.capabilities, Path("/data/shared/assets/digital_twin/test_pkg"), **{**self.evidence, **changes})

    def test_a_target_published_without_its_survey_carries_the_recorded_omission(self):
        *kept, left = self.evidence["sweeps"]
        out = self.assemble_with(sweeps=kept, omitted_surveys=[(left.name, "D-fixture-001 surveyed separately")])
        publication = json.loads((out / "handoff/publication.json").read_text())
        self.assertEqual(publication["omitted_surveys"], [{"target": left.name, "reason": "D-fixture-001 surveyed separately"}])
        self.assertEqual([item["target"] for item in publication["surveys"]], [path.name for path in kept])
        self.assertIn(f"{left.name} carries no survey in this version (D-fixture-001 surveyed separately)", (out / "README.md").read_text())
        verify_publication(out)

    def test_every_target_needs_one_survey_or_one_recorded_omission(self):
        *kept, left = self.evidence["sweeps"]
        refused = (
            (kept, ()),
            (kept, ((left.name, "  "),)),
            (kept, ((left.name, "D-x"), (left.name, "D-y"))),
            (self.evidence["sweeps"], ((left.name, "D-x"),)),
            (self.evidence["sweeps"], (("Hubble", "D-x"),)),
        )
        for sweeps, omitted in refused:
            with self.subTest(sweeps=[path.name for path in sweeps], omitted=omitted), self.assertRaises(ValueError):
                self.assemble_with(sweeps=sweeps, omitted_surveys=omitted)
        self.assertFalse(self.out.exists())

    def test_reproduction_record_pins_the_commit_job_image_and_hydrated_publication(self):
        out = self.assemble_with()
        record = json.loads((out / "REPRODUCE.json").read_text())
        hydration = json.loads((self.source / "hydration.json").read_text())
        self.assertEqual(record["schema"], "jwst-asset-reproduce-v1")
        self.assertEqual(record["commit"], "c" * 40)
        self.assertEqual(record["run_record"], "slurm:4242")
        self.assertTrue(record["environment"].startswith("/data/shared/containers/fixture.sqsh"))
        self.assertEqual(record["inputs"], [{"path": str(Path(hydration["publication_root"]).resolve() / "handoff/manifest.json"), "sha256": hydration["publication_manifest_sha256"]}])
        self.assertIn("REPRODUCE.json", json.loads((out / "handoff/manifest.json").read_text())["files"])

    def test_reproduction_refuses_a_missing_commit_a_missing_job_or_a_changed_source_publication(self):
        with self.assertRaisesRegex(ValueError, "full commit"):
            self.assemble_with(reproduction=None)
        status = self.source / "logs" / SESSION / "status.json"
        write_json(status, {"session": SESSION, "status": "completed"})
        with self.assertRaisesRegex(ValueError, "no scheduler job"):
            self.assemble_with()
        write_json(status, {"session": SESSION, "status": "completed", "scheduler_job_id": "4242"})
        hydration = json.loads((self.source / "hydration.json").read_text())
        write_json(Path(hydration["publication_root"]) / "handoff/manifest.json", {"schema": "changed"})
        with self.assertRaisesRegex(ValueError, "changed since"):
            self.assemble_with()
        self.assertFalse(self.out.exists())

    def test_package_carries_payload_receipts_and_manifest_and_hydrates_with_relocated_paths(self):
        out = assemble(self.source, SESSION, self.out, self.source / "outputs/assets/veritas/v1/manifest.json", self.archive, self.capabilities, Path("/data/shared/assets/digital_twin/test_pkg"), **self.evidence)
        manifest = json.loads((out / "handoff/manifest.json").read_text())
        files = set(manifest["files"])
        self.assertIn("attempt/outputs/config.json", files)
        self.assertIn("attempt/inputs/sky/stars.csv", files)
        self.assertIn("attempt/outputs/mission/veritas_mission_v1/legs/leg_a/l1/leg.json", files)
        self.assertIn("attempt/outputs/assets/veritas/v1/engineering.json", files)
        self.assertIn(f"session_{SESSION[:8]}/launch.json", files)
        self.assertIn("component_suite/venv/result.json", files)
        self.assertIn("component_suite/container/command.json", files)
        self.assertIn("handoff/agent_logs/implementation.md", files)
        self.assertIn("docs/docs/guides/solar_system_observatory.md", files)
        for name in ("requirements.json", "controls.json", "control_catalog.md", "issues.json", "publication.json"):
            self.assertIn(f"handoff/{name}", files)
        self.assertNotIn("handoff/manifest.json", files)
        # a running session keeps appending to its log, so the package holds its own bytes rather than a link into the live file
        self.assertNotEqual((out / f"session_{SESSION[:8]}/isaac.log").stat().st_ino, (self.source / "logs" / SESSION / "isaac.log").stat().st_ino)
        self.assertTrue(json.loads((out / "handoff/publication.json").read_text())["source"]["session_live_at_staging"])
        readme = (out / "README.md").read_text()
        # the package README carries the VERITAS transfer disclosure the session shows on screen
        self.assertIn(VERITAS_TRANSFER_DISCLOSURE, readme)
        launch_commands = [line for line in readme.splitlines() if line.startswith("/usr/bin/python3 tools/observatory/launch.py")]
        self.assertEqual(launch_commands, [
            '/usr/bin/python3 tools/observatory/launch.py --attempt "$R" --from-publication /data/shared/assets/digital_twin/test_pkg --dry-run',
            '/usr/bin/python3 tools/observatory/launch.py --attempt "$R"',
        ])
        self.assertIn("Transport: Play", (out / "handoff/control_catalog.md").read_text())
        verify_publication(out)
        with patch.dict(os.environ, {"DT_PRIVATE_SCRATCH": str(self.member_scratch)}):
            receipt = hydrate(out, self.attempt, target_package_root=package_root(), interpreter=sys.executable)
        hydrated_manifest = json.loads((self.attempt / "outputs/sky/abc/manifest.json").read_text())
        self.assertEqual(hydrated_manifest["catalog"], str(self.attempt / "inputs/sky/stars.csv"))
        self.assertEqual(hydrated_manifest["texture"], str(self.attempt / "outputs/textures/earth.png"))
        self.assertTrue((self.attempt / "inputs/sky/stars.csv").is_symlink())
        self.assertTrue((self.attempt / "inputs/sky/stars.csv").is_file())
        self.assertFalse((self.attempt / "inputs/sky/stars.csv.source.json").is_symlink())
        self.assertEqual(json.loads((self.attempt / "inputs/sky/stars.csv.source.json").read_text())["path"], str(self.attempt / "inputs/sky/stars.csv"))
        pointer = json.loads((self.attempt / "outputs/sky/latest.json").read_text())
        self.assertEqual(pointer["directory"], str(self.attempt / "outputs/sky/abc"))
        self.assertEqual(pointer["sha256"], sha256(self.attempt / "outputs/sky/abc/manifest.json"))
        self.assertEqual(receipt["repointed"]["outputs/sky/latest.json"], {"sha256": pointer["sha256"]})
        from pxr import Sdf

        layer = Sdf.Layer.FindOrOpen(str(self.attempt / "outputs/solar_system_observatory.usdc"))
        texture = layer.GetPrimAtPath("/World/Earth").attributes["inputs:texture"].default.path
        self.assertTrue(texture.startswith(("./", "../")), "a package layer names package files by relative path")
        self.assertEqual(Path(layer.ComputeAbsolutePath(texture)).resolve(), (self.attempt / "outputs/textures/earth.png").resolve())
        self.assertEqual(receipt["dangling_references"], [])
        cache = json.loads((self.attempt / "runtime/input_hash_cache.json").read_text())
        self.assertEqual(cache[str((self.attempt / "outputs/config.json").resolve())]["sha256"], sha256(self.attempt / "outputs/config.json"))
        self.assertEqual(cache[str((self.attempt / "inputs/sky/stars.csv").resolve())]["sha256"], sha256(self.attempt / "inputs/sky/stars.csv"))
        with patch.dict(os.environ, {"DT_PRIVATE_SCRATCH": str(self.member_scratch)}), self.assertRaises(FileExistsError):
            hydrate(out, self.attempt, target_package_root=package_root(), interpreter=sys.executable)

    def test_staged_survey_evidence_verifies_from_the_package_after_relocation(self):
        out = assemble(self.source, SESSION, self.out, self.source / "outputs/assets/veritas/v1/manifest.json", self.archive, self.capabilities, Path("/data/shared/assets/digital_twin/test_pkg"), **self.evidence)
        publication = json.loads((out / "handoff/publication.json").read_text())
        self.assertTrue(publication["surveys"])
        for item in publication["surveys"]:
            survey = checked_sweep(out / item["package_directory"], out / publication["survey_evidence_root"], item["minimum_components"], source_attempt=publication["source"]["attempt_root"])
            self.assertEqual((survey["manifest_sha256"], survey["coverage_sha256"]), (item["manifest_sha256"], item["coverage_sha256"]))
            capture = out / "evidence/attempt" / f"outputs/scientific/{item['target']}/manifest.json"
            self.assertNotIn(str(self.source), capture.read_text())
        # a reader ties each relocated payload file to the digest its session recorded
        rewritten = publication["relocation"]["rewritten"]
        self.assertIn(publication["stage"], rewritten)
        for relative, item in rewritten.items():
            self.assertEqual(item["after"], sha256(out / "attempt" / relative))
        self.assertEqual(rewritten[publication["stage"]]["before"], sha256(self.stage))

    def test_every_seeded_cache_digest_matches_its_file_after_a_reference_path_re_key(self):
        import hashlib

        kernel = self.source / "inputs/kernels/de440s.bsp"
        kernel.parent.mkdir(parents=True)
        kernel.write_bytes(b"fixture kernel bytes")
        source = {"year": 2026, "kernels": {str(kernel): sha256(kernel)}}
        key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
        archive = self.source / "outputs/reference_paths/2026" / key / "paths.npz"
        archive.parent.mkdir(parents=True)
        archive.write_bytes(b"fixture npz")
        write_json(self.source / "outputs/reference_paths.json", {"schema": "observatory-reference-paths-v2", "year": 2026, "key": key, "source": source, "path": str(archive), "sha256": sha256(archive)})
        inputs = self.source / "logs" / SESSION / "workload_inputs.json"
        data = json.loads(inputs.read_text())
        data["dependencies"].update({str(path): sha256(path) for path in (self.source / "outputs/reference_paths.json", archive)})
        write_json(inputs, data)
        out = assemble(self.source, SESSION, self.out, self.source / "outputs/assets/veritas/v1/manifest.json", self.archive, self.capabilities, Path("/data/shared/assets/digital_twin/test_pkg"), **self.evidence)
        with patch.dict(os.environ, {"DT_PRIVATE_SCRATCH": str(self.member_scratch)}):
            receipt = hydrate(out, self.attempt, target_package_root=package_root(), interpreter=sys.executable)
        self.assertTrue(receipt["rekeyed_reference_paths"])
        cache = json.loads((self.attempt / "runtime/input_hash_cache.json").read_text())
        self.assertEqual({path: entry["sha256"] for path, entry in cache.items()}, {path: sha256(path) for path in cache})
        self.assertEqual(receipt["rewritten"]["outputs/reference_paths.json"]["after"], sha256(self.attempt / "outputs/reference_paths.json"))

    def test_hydration_seeds_the_launch_cache_with_the_external_dependencies_it_verified(self):
        shared = Path(self.temporary.name) / "shared/raw"
        shared.mkdir(parents=True)
        external = shared / "ocean.nc4"
        external.write_bytes(b"fixture shared raw input")
        inputs = self.source / "logs" / SESSION / "workload_inputs.json"
        data = json.loads(inputs.read_text())
        data["dependencies"][str(external)] = sha256(external)
        write_json(inputs, data)
        with patch.dict(os.environ, {"OBS_PUBLICATION_EXTERNAL_ROOTS": f"/data/shared/assets,/data/shared/raw,/data/shared/containers,{shared}"}):
            out = self.assemble_with()
        self.assertIn(str(external), json.loads((out / "handoff/publication.json").read_text())["external_dependencies"])
        with patch.dict(os.environ, {"DT_PRIVATE_SCRATCH": str(self.member_scratch)}):
            hydrate(out, self.attempt, target_package_root=package_root(), interpreter=sys.executable)
        cache = json.loads((self.attempt / "runtime/input_hash_cache.json").read_text())
        self.assertEqual(cache[str(external.resolve())]["sha256"], sha256(external))
        with patch("observatory.launching.sha256", side_effect=AssertionError("a verified external dependency was hashed again at launch")):
            self.assertEqual(file_identity(external, cache), sha256(external))

    def test_a_read_only_published_package_hydrates_into_writable_copies(self):
        out = assemble(self.source, SESSION, self.out, self.source / "outputs/assets/veritas/v1/manifest.json", self.archive, self.capabilities, Path("/data/shared/assets/digital_twin/test_pkg"), **self.evidence)
        # the asset publisher lands every file root-owned 0444
        for path in out.rglob("*"):
            if path.is_file():
                path.chmod(0o444)
        with patch.dict(os.environ, {"DT_PRIVATE_SCRATCH": str(self.member_scratch)}):
            receipt = hydrate(out, self.attempt, target_package_root=package_root(), interpreter=sys.executable)
        self.assertEqual(receipt["dangling_references"], [])
        config = self.attempt / "outputs/sky/abc/manifest.json"
        self.assertTrue(config.stat().st_mode & 0o200)
        self.assertEqual(json.loads(config.read_text())["catalog"], str(self.attempt / "inputs/sky/stars.csv"))

    def test_a_shared_session_root_links_unrewritten_outputs_to_the_publication(self):
        out = assemble(self.source, SESSION, self.out, self.source / "outputs/assets/veritas/v1/manifest.json", self.archive, self.capabilities, Path("/data/shared/assets/digital_twin/test_pkg"), **self.evidence)
        for path in out.rglob("*"):
            if path.is_file():
                path.chmod(0o444)
        # the member's private scratch is elsewhere: the explicit parent admits the shared root on its own
        with patch.dict(os.environ, {"DT_PRIVATE_SCRATCH": str(self.member_scratch / "elsewhere")}):
            receipt = hydrate(out, self.attempt, target_package_root=package_root(), interpreter=sys.executable, parent=self.attempt.parent, link_payload=True)
        texture = self.attempt / "outputs/textures/earth.png"
        self.assertTrue(texture.is_symlink())
        self.assertEqual(texture.resolve(), (out / "attempt/outputs/textures/earth.png").resolve())
        for relocated in ("outputs/sky/abc/manifest.json", "outputs/solar_system_observatory.usdc"):
            self.assertFalse((self.attempt / relocated).is_symlink(), relocated)
        self.assertEqual(json.loads((self.attempt / "outputs/sky/abc/manifest.json").read_text())["texture"], str(texture))
        self.assertTrue(receipt["linked_payload"])
        self.assertEqual(receipt["attempt_parent"], str(self.attempt.parent.resolve()))
        self.assertEqual(receipt["dangling_references"], [])
        cache = json.loads((self.attempt / "runtime/input_hash_cache.json").read_text())
        self.assertEqual({path: entry["sha256"] for path, entry in cache.items()}, {path: sha256(path) for path in cache})

    def test_a_package_whose_stage_is_the_default_stage_hydrates(self):
        # a hydrated attempt serves its session from outputs/solar_system_observatory.usdc, so a package assembled from it names that path as its stage
        default = self.source / "outputs/solar_system_observatory.usdc"
        shutil.copy2(self.stage, default)
        inputs = self.source / "logs" / SESSION / "workload_inputs.json"
        data = json.loads(inputs.read_text())
        data["dependencies"] = {str(default) if path == str(self.stage) else path: checksum for path, checksum in data["dependencies"].items()}
        write_json(inputs, data)
        launch = self.source / "logs" / SESSION / "launch.json"
        write_json(launch, {**json.loads(launch.read_text()), "stage": str(default), "stage_sha256": sha256(default)})
        out = assemble(self.source, SESSION, self.out, self.source / "outputs/assets/veritas/v1/manifest.json", self.archive, self.capabilities, Path("/data/shared/assets/digital_twin/test_pkg"), **self.evidence)
        self.assertEqual(json.loads((out / "handoff/publication.json").read_text())["stage"], "outputs/solar_system_observatory.usdc")
        with patch.dict(os.environ, {"DT_PRIVATE_SCRATCH": str(self.member_scratch)}):
            receipt = hydrate(out, self.attempt, target_package_root=package_root(), interpreter=sys.executable)
        from pxr import Sdf

        layer = Sdf.Layer.FindOrOpen(str(self.attempt / "outputs/solar_system_observatory.usdc"))
        texture = layer.GetPrimAtPath("/World/Earth").attributes["inputs:texture"].default.path
        self.assertTrue(texture.startswith(("./", "../")), "a package layer names package files by relative path")
        self.assertEqual(Path(layer.ComputeAbsolutePath(texture)).resolve(), (self.attempt / "outputs/textures/earth.png").resolve())
        self.assertEqual(receipt["dangling_references"], [])

    def test_hydration_refuses_a_root_outside_private_scratch_and_a_tampered_package(self):
        out = assemble(self.source, SESSION, self.out, self.source / "outputs/assets/veritas/v1/manifest.json", self.archive, self.capabilities, Path("/data/shared/assets/digital_twin/test_pkg"), **self.evidence)
        with patch.dict(os.environ, {"DT_PRIVATE_SCRATCH": str(self.member_scratch / "elsewhere")}), self.assertRaises(ValueError):
            hydrate(out, self.attempt, target_package_root=package_root(), interpreter=sys.executable)
        (out / "attempt/outputs/config.json").write_text("{}\n")
        with patch.dict(os.environ, {"DT_PRIVATE_SCRATCH": str(self.member_scratch)}), self.assertRaises(ValueError):
            hydrate(out, self.attempt, target_package_root=package_root(), interpreter=sys.executable)

    def test_manifest_refuses_extra_and_path_escaping_files(self):
        self.out.mkdir(parents=True)
        keep = self.out / "keep.bin"
        keep.write_bytes(b"kept")
        manifest = {"files": {"keep.bin": {"sha256": sha256(keep), "bytes": 4}}, "count": 1, "bytes": 4}
        write_json(self.out / "handoff/manifest.json", manifest)
        (self.out / "extra.bin").write_bytes(b"unexpected")
        with self.assertRaisesRegex(ValueError, "inventory mismatch"):
            verify_publication(self.out)
        (self.out / "extra.bin").unlink()
        manifest["files"] = {str(keep): {"sha256": sha256(keep), "bytes": 4}}
        write_json(self.out / "handoff/manifest.json", manifest)
        with self.assertRaises(ValueError):
            verify_publication(self.out)

    def test_component_gate_rejects_errors_missing_lanes_targeted_runs_and_stale_source(self):
        directories = self.evidence["suite_receipts"]
        source, tests = source_identity(package_root()), suite_test_identity(package_root())
        self.assertEqual(len(checked_suites(directories, source, tests)), 3)
        with self.assertRaises(ValueError):
            checked_suites(directories[:1], source, tests)
        result_path = directories[0] / "result.json"
        original = json.loads(result_path.read_text())
        for changed in ({"errors": 1}, {"source_unchanged": False}, {"source_identity": {"sha256": "stale"}}, {"tests": 1, "skips": 1}):
            write_json(result_path, {**original, **changed})
            with self.assertRaises(ValueError):
                checked_suites(directories, source, tests)
        write_json(result_path, original)
        command_path = directories[0] / "command.json"
        command = json.loads(command_path.read_text())
        command["selection"]["complete_lane"] = False
        write_json(command_path, command)
        with self.assertRaises(ValueError):
            checked_suites(directories, source, tests)

    def test_closed_log_gate_rejects_open_or_changed_logs(self):
        log = self.evidence["closed_logs"][0]
        self.assertEqual(len(closed_log_receipts([log], self.evidence["log_index"])), 1)
        with self.assertRaises(ValueError):
            closed_log_receipts([], self.evidence["log_index"])
        log.write_text("changed after close")
        with self.assertRaises(ValueError):
            closed_log_receipts([log], self.evidence["log_index"])

    def test_survey_gate_rejects_partial_capture_tampering_and_missing_coverage(self):
        sweep = self.evidence["sweeps"][0]
        self.assertEqual(checked_sweep(sweep, self.source, 8)["frames"], 1)
        manifest_path = sweep / "manifest.json"
        original = json.loads(manifest_path.read_text())
        write_json(manifest_path, {**original, "status": "stopped"})
        with self.assertRaises(ValueError):
            checked_sweep(sweep, self.source, 8)
        write_json(manifest_path, original)
        capture = Path(original["frames"][0]["manifest"]).parent
        (capture / "data.bin").write_bytes(b"different buffer")
        with self.assertRaisesRegex(ValueError, "artifact missing or changed"):
            checked_sweep(sweep, self.source, 8)

    def test_survey_ending_before_frame_bound_requires_matching_terminal_proof(self):
        sweep = self.evidence["sweeps"][0]
        path = sweep / "manifest.json"
        record = json.loads(path.read_text())
        identity = {"branch": "fixture", "environment_branch": "world", "source": {"implementation_sha256": "fixture"}, "solver_owner": "fixture"}
        record.update(count=2, sampling="encounter", encounter_identity=identity)
        record["frames"][0]["et"] = 100.0
        write_json(path, record)
        with self.assertRaisesRegex(ValueError, "verified encounter completion"):
            checked_sweep(sweep, self.source, 8)
        record["completion"] = {"reason": "encounter_complete", "frames": 1, "packet": {**identity, "status": "complete", "phase": "retreat", "et": 100.5}}
        write_json(path, record)
        self.assertEqual(checked_sweep(sweep, self.source, 8)["frames"], 1)
        record["completion"]["packet"]["branch"] = "other"
        write_json(path, record)
        with self.assertRaisesRegex(ValueError, "verified encounter completion"):
            checked_sweep(sweep, self.source, 8)

    def test_survey_closing_its_capture_window_needs_its_last_photograph_inside_the_window(self):
        sweep = self.evidence["sweeps"][0]
        path = sweep / "manifest.json"
        record = json.loads(path.read_text())
        identity = {"branch": "fixture", "environment_branch": "world", "source": {"implementation_sha256": "fixture"}, "solver_owner": "fixture"}
        capture = Path(record["frames"][0]["manifest"])
        state = capture.parent / "state.json"
        buffers = json.loads(capture.read_text())["files"]

        def write_capture(packet):
            write_json(state, {"state": {"encounter": {"packet": packet}}})
            write_json(capture, {"files": buffers + [{"path": str(state), "sha256": sha256(state), "bytes": state.stat().st_size}]})
            record["frames"][0]["manifest_sha256"] = sha256(capture)
            write_json(path, record)

        # the one photograph is epoch 1: epoch 0 was an approach epoch skipped outside the window
        coverage = json.loads((sweep / "coverage_manifest.json").read_text())
        with (sweep / "coverage_frames.csv").open() as stream:
            rows = [{**row, "frame": 1} for row in csv.DictReader(stream)]
        with (sweep / "coverage_frames.csv").open("w") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        coverage["files"]["coverage_frames.csv"] = {"sha256": sha256(sweep / "coverage_frames.csv"), "bytes": (sweep / "coverage_frames.csv").stat().st_size}
        write_json(sweep / "coverage_manifest.json", coverage)
        record.update(
            count=4, sampling="encounter", encounter_identity=identity, initial_et=100.0, step_tdb_seconds=0.5,
            capture_window={"phases": ["survey"], "require_target_in_frame": True}, next_index=2,
            skipped=[{"index": 0, "et": 100.0, "phase": "approach", "target_in_frame": False}],
            completion={"reason": "capture_window_closed", "et": 101.0, "phase": "retreat"},
        )
        record["frames"][0].update(index=1, et=100.5)
        packet = {**identity, "status": "running", "phase": "survey", "et": 100.5}
        write_capture(packet)
        self.assertEqual(checked_sweep(sweep, self.source, 8)["completion"], {"reason": "capture_window_closed", "phase": "retreat", "et": 101.0, "closing_packet": False})
        record["completion"]["phase"] = "survey"
        write_json(path, record)
        with self.assertRaisesRegex(ValueError, "closed in phase 'survey'"):
            checked_sweep(sweep, self.source, 8)
        record["completion"]["phase"] = "retreat"
        write_capture({**packet, "branch": "other"})
        with self.assertRaisesRegex(ValueError, "last photograph"):
            checked_sweep(sweep, self.source, 8)
        write_capture(packet)
        record["next_index"] = 3
        write_json(path, record)
        with self.assertRaisesRegex(ValueError, "frame ids are missing"):
            checked_sweep(sweep, self.source, 8)

    def test_finalization_binds_the_green_notebook_to_its_unchanged_candidate(self):
        if shutil.which(os.environ.get("OBS_AUDIT_PDFTOTEXT", "pdftotext")) is None:
            raise unittest.SkipTest("finalization audits the proof PDF through pdftotext (poppler-utils), absent in this lane's interpreter")
        out = assemble(self.source, SESSION, self.out, self.source / "outputs/assets/veritas/v1/manifest.json", self.archive, self.capabilities, Path("/data/shared/assets/digital_twin/test_pkg"), **self.evidence)
        digest = sha256(out / "handoff/manifest.json")
        proof = self.source / "proof_sets/verified"
        proof.mkdir(parents=True)
        write_json(proof / "native_observatory_v1.ipynb", {"cells": [{"cell_type": "code", "execution_count": 1, "outputs": [{"output_type": "stream", "text": "verified fixture"}]}]})
        (proof / "native_observatory_v1.html").write_text("fixture export")
        (proof / "native_observatory_v1.pdf").write_bytes(minimal_pdf("verified fixture export"))
        files = [{"path": f"verified/{path.name}", "kind": path.suffix[1:], "sha256": sha256(path), "bytes": path.stat().st_size, "run_id": "fixture_run", "run_mode": "full", "slurm_job_id": "fixture_job"} for path in sorted(proof.iterdir())]
        write_json(proof / "manifest.json", {"schema": "dt-notebook-proof-set-v1", "files": files})
        summary = self.source / "verification_summary.json"
        payload = {"run_id": "fixture_run", "slurm_job_id": "fixture_job", "run_mode": "full", "acceptance_green": True, "publication_manifest_sha256": "stale", "source_identity_now": source_identity(package_root())["sha256"]}
        write_json(summary, payload)
        with self.assertRaisesRegex(ValueError, "exact candidate"):
            finalize(out, proof, summary)
        write_json(summary, {**payload, "publication_manifest_sha256": digest})
        finalize(out, proof, summary)
        self.assertEqual(sha256(out / "verification_notebook/verified/verified_candidate_manifest.json"), digest)
        verify_publication(out)
        with self.assertRaises(FileExistsError):
            finalize(out, proof, summary)

    def test_private_provenance_is_hydrated_from_retained_bytes(self):
        asset = self.source / "outputs/assets/veritas/v1"
        upstream = self.source.parent / "private_source.usdz"
        upstream.write_bytes(b"fixture source asset")
        shutil.copy2(upstream, asset / "source.usdz")
        manifest_path = asset / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["source"] = {"path": str(upstream), "sha256": sha256(upstream), "retained_path": "source.usdz"}
        manifest["specification"] = str(package_root() / "config/observatory/director_palette.json")
        write_json(manifest_path, manifest)
        out = assemble(self.source, SESSION, self.out, manifest_path, self.archive, self.capabilities, Path("/data/shared/assets/digital_twin/test_pkg"), **self.evidence)
        publication = json.loads((out / "handoff/publication.json").read_text())
        self.assertNotIn(str(upstream), publication["external_dependencies"])
        self.assertIn("config/observatory/director_palette.json", publication["source_dependencies"])
        upstream.unlink()
        with patch.dict(os.environ, {"DT_PRIVATE_SCRATCH": str(self.member_scratch)}):
            hydrate(out, self.attempt, target_package_root=package_root(), interpreter=sys.executable)
        hydrated = json.loads((self.attempt / "outputs/assets/veritas/v1/manifest.json").read_text())
        self.assertEqual(hydrated["source"]["path"], str(self.attempt / "outputs/assets/veritas/v1/source.usdz"))

    def test_hydration_rebinds_nested_design_and_veritas_specification_hashes(self):
        import numpy as np
        from pxr import Usd, UsdGeom

        from observatory.design_paths import DesignPaths
        from observatory.veritas_asset import build_adapter, compose_veritas

        specification = package_root() / "config/observatory/veritas_engineering.json"
        source = json.loads(specification.read_text())["source"]["path"]
        adapter = build_adapter(source, self.source / "outputs/assets/veritas/real", specification)
        directory = self.source / "outputs/mission_design/target"
        directory.mkdir(parents=True)
        trajectory = directory / "trajectory.npz"
        np.savez(trajectory, et=np.arange(2, dtype=float))
        design = directory / "manifest.json"
        write_json(design, {"body": "fixture", "path": str(trajectory), "sha256": sha256(trajectory), "audit": {"retained_rows": 2}})
        index = directory.parent / "latest.json"
        write_json(index, {"schema": "observatory-design-path-index-v1", "trajectories": [{"body": "fixture", "manifest": str(design), "sha256": sha256(design)}]})
        receipt = self.source / "logs" / SESSION / "workload_inputs.json"
        data = json.loads(receipt.read_text())
        data["dependencies"].update({str(path): sha256(path) for path in (trajectory, design, index)})
        write_json(receipt, data)
        out = assemble(self.source, SESSION, self.out, adapter["manifest"], self.archive, self.capabilities, Path("/data/shared/assets/digital_twin/test_pkg"), **self.evidence)
        with patch.dict(os.environ, {"DT_PRIVATE_SCRATCH": str(self.member_scratch)}):
            hydrate(out, self.attempt, target_package_root=package_root(), interpreter=sys.executable)
        self.assertEqual(len(DesignPaths(self.attempt).records), 1)
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(stage, 1)
        UsdGeom.SetStageUpAxis(stage, "Z")
        compose_veritas(stage, "/Inspector", self.attempt / "outputs/assets/veritas/real/manifest.json")
        self.assertTrue(stage.GetPrimAtPath("/Inspector/MetersToStage/VeritasH"))
        self.assertEqual(sha256(source), json.loads(specification.read_text())["source"]["sha256"])


if __name__ == "__main__":
    unittest.main()
