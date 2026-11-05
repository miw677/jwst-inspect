"""A publication names no private folder: string attributes follow the relocation, the closure follows the stage's path strings, the audit finds every private path it must refuse, and a relocated package hydrates."""

import getpass
import json
import marshal
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from test_publication import SESSION, capabilities_receipt, minimal_pdf, synthetic_attempt, synthetic_release_evidence, write_json

from observatory.common import sha256
from observatory.layout import package_root
from observatory.publication import (
    assemble,
    finalize,
    hydrate,
    private_path_findings,
    publication_audit,
    rewrite_marshalled,
    rewrite_usd_layers,
    stage_path_targets,
    verify_publication,
)

PUBLICATION_ROOT = Path("/data/shared/assets/digital_twin/test_pkg")


def require_pxr():
    try:
        import pxr  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("the layer scan and rewrite need pxr; run under the attempt validation environment") from None


class UsdStrings(unittest.TestCase):
    def setUp(self):
        require_pxr()
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name) / "attempt"
        self.root.mkdir()

    def test_string_attributes_time_samples_and_custom_data_follow_the_relocation(self):
        from pxr import Sdf

        layer_path = self.root / "stage.usdc"
        layer = Sdf.Layer.CreateNew(str(layer_path))
        prim = Sdf.CreatePrimInLayer(layer, "/World/Tile")
        manifest = Sdf.AttributeSpec(prim, "observatory:terrainManifest", Sdf.ValueTypeNames.String)
        manifest.default = f"{self.root}/outputs/terrain/tile/manifest.json"
        history = Sdf.AttributeSpec(prim, "observatory:history", Sdf.ValueTypeNames.String)
        layer.SetTimeSample(history.path, 1.0, f"{self.root}/outputs/history/a.json")
        prim.customData = {"source": f"{self.root}/inputs/source.json", "count": 3}
        other = Sdf.AttributeSpec(prim, "observatory:elsewhere", Sdf.ValueTypeNames.String)
        other.default = "/data/shared/assets/digital_twin/untouched.json"
        layer.Save()
        counts = rewrite_usd_layers([layer_path], [(str(self.root), "/published/attempt")], sys.executable)
        self.assertEqual(counts[str(layer_path)], {"asset_paths": 0, "strings": 3})
        layer = Sdf.Layer.FindOrOpen(str(layer_path))
        layer.Reload()
        prim = layer.GetPrimAtPath("/World/Tile")
        self.assertEqual(prim.attributes["observatory:terrainManifest"].default, "/published/attempt/outputs/terrain/tile/manifest.json")
        self.assertEqual(layer.QueryTimeSample(prim.attributes["observatory:history"].path, 1.0), "/published/attempt/outputs/history/a.json")
        self.assertEqual(prim.customData["source"], "/published/attempt/inputs/source.json")
        self.assertEqual(prim.customData["count"], 3)
        self.assertEqual(prim.attributes["observatory:elsewhere"].default, "/data/shared/assets/digital_twin/untouched.json")

    def test_the_closure_follows_stage_strings_into_a_manifest_and_its_sibling_products(self):
        from pxr import Sdf

        tile = self.root / "outputs/terrain/tiles/k/Earth/0_0_0"
        tile.mkdir(parents=True)
        write_json(tile / "manifest.json", {"tile": [0, 0, 0]})
        for name in ("descriptor.json", "geometry.npz", "ocean_coverage.npy"):
            (tile / name).write_bytes(b"retained tile product")
        stage = self.root / "stage.usdc"
        layer = Sdf.Layer.CreateNew(str(stage))
        prim = Sdf.CreatePrimInLayer(layer, "/World/Earth/T_0_0_0")
        attribute = Sdf.AttributeSpec(prim, "observatory:terrainManifest", Sdf.ValueTypeNames.String)
        attribute.default = str(tile / "manifest.json")
        root = Sdf.AttributeSpec(Sdf.CreatePrimInLayer(layer, "/World"), "observatory:root", Sdf.ValueTypeNames.String)
        root.default = str(self.root)
        layer.Save()
        named = stage_path_targets(self.root, stage, sys.executable)
        self.assertEqual({path.name for path in named["seeds"]}, {"manifest.json", "descriptor.json", "geometry.npz", "ocean_coverage.npy"})


class PrivatePathAudit(unittest.TestCase):
    def setUp(self):
        require_pxr()
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.account = getpass.getuser()

    def test_every_kind_of_private_path_is_found_and_foreign_build_paths_are_not(self):
        from pxr import Sdf

        (self.root / "receipt.json").write_text(json.dumps({"attempt": f"/data/scratch/{self.account}/digital_twin/executions/x"}))
        (self.root / "rio").write_text(f"#!/home/{self.account}/venv/bin/python\nprint('cli')\n")
        with zipfile.ZipFile(self.root / "arrays.npz", "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("meta.txt", f"/home/{self.account}/jwst_inspect/digital_twin")
        # a JPL kernel comment names the builder's own machine, not an account here
        (self.root / "kernel.cmt").write_text("Created from /home/sat/Ephemerides/Saturn/sat441.bsp\n")
        layer = Sdf.Layer.CreateNew(str(self.root / "stage.usdc"))
        attribute = Sdf.AttributeSpec(Sdf.CreatePrimInLayer(layer, "/World"), "observatory:root", Sdf.ValueTypeNames.String)
        attribute.default = f"/data/scratch/{self.account}/digital_twin/executions/x"
        layer.Save()
        findings = private_path_findings(self.root, sys.executable, accounts={self.account})["findings"]
        by_file = {row["path"]: row["kind"].split(":")[0] for row in findings}
        self.assertEqual(by_file, {"receipt.json": "bytes", "rio": "bytes", "arrays.npz": "zip", "stage.usdc": "usd_string"})

    def test_pdf_text_is_read_through_pdftotext(self):
        if shutil.which("pdftotext") is None:
            raise unittest.SkipTest("PDF text needs pdftotext (poppler-utils), absent in this lane's interpreter")
        (self.root / "proof.pdf").write_bytes(minimal_pdf(f"attempt /data/scratch/{self.account}/digital_twin/executions/x"))
        findings = private_path_findings(self.root, sys.executable, accounts={self.account})["findings"]
        self.assertIn("pdf_text", {row["kind"] for row in findings})

    def test_an_unreadable_pdf_refuses_the_audit(self):
        (self.root / "proof.pdf").write_bytes(minimal_pdf("attempt"))
        with patch.dict(os.environ, {"OBS_AUDIT_PDFTOTEXT": "no-such-pdftotext"}), self.assertRaisesRegex(RuntimeError, "OBS_AUDIT_PDFTOTEXT"):
            private_path_findings(self.root, sys.executable, accounts={self.account})

    def test_marshalled_code_names_the_relocated_source(self):
        code = compile("def start():\n    return 1\n", f"/data/scratch/{self.account}/attempt/runtime/source/recorder.py", "exec")
        path = self.root / "start.code"
        path.write_bytes(marshal.dumps(code))
        rewrite_marshalled([path], [(f"/data/scratch/{self.account}/attempt", "/published/attempt")], sys.executable)
        loaded = marshal.loads(path.read_bytes())
        self.assertEqual(loaded.co_filename, "/published/attempt/runtime/source/recorder.py")
        self.assertEqual(next(item for item in loaded.co_consts if hasattr(item, "co_filename")).co_filename, "/published/attempt/runtime/source/recorder.py")


class RelocatedPackage(unittest.TestCase):
    def setUp(self):
        require_pxr()
        if shutil.which("git") is None:
            raise unittest.SkipTest("assembly commits through git, absent in this lane's container")
        # the synthetic package carries every raw subject itself; the shared datasets hold the real publication's bytes, not the fixture's
        environment = patch.dict(os.environ, {"OBS_KERNEL_ROOT": "attempt", "OBS_INPUT_ROOT_SKY": "attempt", "OBS_INPUT_ROOT_SURFACES": "attempt", "OBS_INPUT_ROOT_OCEAN": "attempt", "OBS_INPUT_ROOT_SOLAR": "attempt"})
        environment.start()
        self.addCleanup(environment.stop)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        base = Path(self.temporary.name)
        self.source = base / "scratch/publisher/executions/att1"
        self.source.mkdir(parents=True)
        self.stage, self.archive = synthetic_attempt(self.source)
        self.add_stage_strings()
        self.capabilities = base / "capabilities.json"
        capabilities_receipt(self.capabilities)
        self.out = base / "scratch/publisher/publish/pkg"
        self.member_scratch = base / "scratch/member"
        self.attempt = self.member_scratch / "digital_twin/executions/att2"
        self.attempt.mkdir(parents=True)
        write_json(self.attempt / "attempt.json", {"schema": "digital-twin-attempt-v1"})
        self.evidence = synthetic_release_evidence(self.source)

    def add_stage_strings(self):
        """The stage names a terrain tile manifest and the attempt root by string, as build.py authors them; the launch closure lists neither."""
        from pxr import Sdf

        tile = self.source / "outputs/terrain/tiles/k/Earth/0_0_0"
        tile.mkdir(parents=True)
        write_json(tile / "manifest.json", {"tile": [0, 0, 0], "descriptor": str(tile / "descriptor.json")})
        (tile / "descriptor.json").write_text("{}\n")
        (tile / "geometry.npz").write_bytes(b"retained tile geometry")
        layer = Sdf.Layer.FindOrOpen(str(self.stage))
        world = layer.GetPrimAtPath("/World")
        Sdf.AttributeSpec(world, "observatory:root", Sdf.ValueTypeNames.String).default = str(self.source)
        prim = Sdf.CreatePrimInLayer(layer, "/World/Earth/T_0_0_0")
        Sdf.AttributeSpec(prim, "observatory:terrainManifest", Sdf.ValueTypeNames.String).default = str(tile / "manifest.json")
        layer.Save()
        launch = self.source / "logs" / SESSION / "workload_inputs.json"
        receipt = json.loads(launch.read_text())
        receipt["dependencies"][str(self.stage)] = sha256(self.stage)
        receipt["scene_sha256"] = sha256(self.stage)
        write_json(launch, receipt)

    def assemble(self):
        return assemble(self.source, SESSION, self.out, self.source / "outputs/assets/veritas/v1/manifest.json", self.archive, self.capabilities, PUBLICATION_ROOT, **self.evidence)

    def test_the_package_names_only_the_publication_and_hydrates_to_the_member(self):
        from pxr import Sdf

        out = self.assemble()
        publication = json.loads((out / "handoff/publication.json").read_text())
        self.assertEqual(publication["source"]["attempt_root"], str(PUBLICATION_ROOT / "attempt"))
        self.assertEqual(publication["source"]["attempt_id"], "att1")
        files = set(json.loads((out / "handoff/manifest.json").read_text())["files"])
        self.assertIn("attempt/outputs/terrain/tiles/k/Earth/0_0_0/geometry.npz", files, "a product named only through the stage travels with the payload")
        self.assertIn("solar_system_observatory.usdc", files)
        audit = publication_audit(out, PUBLICATION_ROOT, sys.executable)
        self.assertEqual((audit["private"]["findings"], audit["usd_closure"], audit["records"]), ([], [], []))
        self.assertNotIn(str(self.source), (out / "attempt/outputs/sky/abc/manifest.json").read_text())
        staged = Sdf.Layer.FindOrOpen(str(out / "attempt" / publication["stage"]))
        self.assertEqual(staged.GetPrimAtPath("/World").attributes["observatory:root"].default, str(PUBLICATION_ROOT / "attempt"))
        wrapper = Sdf.Layer.FindOrOpen(str(out / "solar_system_observatory.usdc"))
        self.assertEqual(list(wrapper.subLayerPaths), [f"./attempt/{publication['stage']}"])
        verify_publication(out)
        with patch.dict(os.environ, {"DT_PRIVATE_SCRATCH": str(self.member_scratch)}):
            receipt = hydrate(out, self.attempt, target_package_root=package_root(), interpreter=sys.executable)
        self.assertEqual(receipt["dangling_references"], [])
        hydrated = Sdf.Layer.FindOrOpen(str(self.attempt / publication["stage"]))
        hydrated.Reload()
        self.assertEqual(hydrated.GetPrimAtPath("/World").attributes["observatory:root"].default, str(self.attempt))
        self.assertEqual(hydrated.GetPrimAtPath("/World/Earth/T_0_0_0").attributes["observatory:terrainManifest"].default, str(self.attempt / "outputs/terrain/tiles/k/Earth/0_0_0/manifest.json"))
        self.assertEqual(json.loads((self.attempt / "outputs/sky/abc/manifest.json").read_text())["catalog"], str(self.attempt / "inputs/sky/stars.csv"))

    def plant_provenance(self, rel):
        """A tile manifest naming a raw input inside the attempt that fetched it and a folder the group has sealed, as chained hydration left them."""
        account = getpass.getuser()
        foreign = f"/data/scratch/{account}/digital_twin/executions/native_observatory_v1__20260918T014101Z__{account}__c3fe99"
        records = Path(self.temporary.name) / "records/runs"
        record = records / "reuse_reproduction/snapshots_20260927/demo_stages/directory"
        (record / "solar_v6").mkdir(parents=True)
        (record / "solar_v6/current.json").write_text("{}\n")
        seal = {"source": "${DT_PRIVATE_SCRATCH}/digital_twin/demo_stages", "sealed_by": account, "relocation": {"targets": [str(record)]}}
        write_json(record.parent / "seal.json", seal)
        manifest = self.source / "outputs/terrain/tiles/k/Earth/0_0_0/manifest.json"
        data = json.loads(manifest.read_text())
        data["provenance"] = {"catalog": f"{foreign}/inputs/{rel}", "stages": f"/data/scratch/{account}/digital_twin/demo_stages/solar_v6/current.json"}
        write_json(manifest, data)
        return records, record

    def test_provenance_names_the_publication_copy_and_the_sealed_record(self):
        records, record = self.plant_provenance("sky/stars.csv")
        with patch.dict(os.environ, {"OBS_PUBLICATION_RECORDS": str(records)}):
            out = self.assemble()
            audit = publication_audit(out, PUBLICATION_ROOT, sys.executable)
        provenance = json.loads((out / "attempt/outputs/terrain/tiles/k/Earth/0_0_0/manifest.json").read_text())["provenance"]
        self.assertEqual(provenance, {"catalog": str(PUBLICATION_ROOT / "attempt/inputs/sky/stars.csv"), "stages": str(record / "solar_v6/current.json")})
        self.assertEqual((audit["private"]["findings"], audit["records"]), ([], []))
        relocation = json.loads((out / "handoff/publication.json").read_text())["relocation"]
        self.assertEqual((relocation["sealed_folders"], relocation["retained_foreign_inputs"]), ([str(record)], [f"native_observatory_v1__20260918T014101Z__{getpass.getuser()}__c3fe99"]))

    def test_foreign_inputs_this_attempt_lacks_are_left_for_the_audit(self):
        records, _ = self.plant_provenance("sky/not_retained_here.csv")
        with patch.dict(os.environ, {"OBS_PUBLICATION_RECORDS": str(records)}):
            out = self.assemble()
            audit = publication_audit(out, PUBLICATION_ROOT, sys.executable)
        self.assertEqual({row["path"] for row in audit["private"]["findings"]}, {"attempt/outputs/terrain/tiles/k/Earth/0_0_0/manifest.json"})

    def test_retained_records_show_private_folders_as_tokens(self):
        account = getpass.getuser()
        receipt = self.evidence["suite_receipts"][0] / "command.json"
        command = json.loads(receipt.read_text())
        command["notes"] = [f"/home/{account}/notes/run.txt", f"/data/scratch/{account}/other_run/log.txt", "/data/scratch/ov-pool/demo_data/truescale_dual.usdc"]
        write_json(receipt, command)
        out = self.assemble()
        packaged = json.loads((out / "component_suite/container/command.json").read_text())
        self.assertEqual(packaged["notes"], ["${HOME}/notes/run.txt", "${DT_PRIVATE_SCRATCH}/other_run/log.txt", "${DT_SCRATCH}/ov-pool/demo_data/truescale_dual.usdc"])
        self.assertEqual(json.loads(receipt.read_text())["notes"][0], f"/home/{account}/notes/run.txt", "the retained source record is never edited")
        publication = json.loads((out / "handoff/publication.json").read_text())
        self.assertGreaterEqual(publication["provenance_redaction"]["files"], 1)

    def test_legacy_aliases_move_to_pinned_versions_and_unnamed_retained_copies_stay_behind(self):
        versions = Path(self.temporary.name) / "assets/digital_twin/scene/versions/v1_1"
        (versions / "layers").mkdir(parents=True)
        mapping = Path(self.temporary.name) / "assets/LEGACY_PATHS.csv"
        mapping.write_text(f"old_path,new_path,kind,alias_kept,reason,review_by\nscene_v1_1,{versions},version,yes,fixture,\n")
        predecessor = self.source / "inputs/predecessor"
        predecessor.mkdir(parents=True)
        alias = f"{Path(self.temporary.name) / 'assets'}/scene_v1_1/layers/environment_epoch.usda"
        write_json(predecessor / "flight_state_jwst.json", {"environment_layer": alias, "attitude": {"roll_deg": 0.0}})
        write_json(self.source / "inputs/publication_dependencies" / ("0" * 64) / "inspector_materials_v2.json", {"measured_source_layer": "an earlier release's input"})
        out = self.assemble()
        files = set(json.loads((out / "handoff/manifest.json").read_text())["files"])
        self.assertIn("attempt/inputs/predecessor/flight_state_jwst.json", files)
        self.assertFalse([name for name in files if "/publication_dependencies/" in name], "a retained copy nothing names does not travel")
        with patch.dict(os.environ, {"DT_PRIVATE_SCRATCH": str(self.member_scratch), "OBS_LEGACY_PATHS": str(mapping), "OBS_ASSETS_ROOT": str(Path(self.temporary.name) / "assets")}):
            receipt = hydrate(out, self.attempt, target_package_root=package_root(), interpreter=sys.executable)
        self.assertEqual(receipt["legacy_aliases"]["pairs"], 1)
        self.assertEqual(receipt["dangling_references"], [])
        hydrated = json.loads((self.attempt / "inputs/predecessor/flight_state_jwst.json").read_text())
        self.assertEqual(hydrated, {"environment_layer": str(versions / "layers/environment_epoch.usda"), "attitude": {"roll_deg": 0.0}})

    def test_finalization_refuses_a_proof_that_names_a_private_folder(self):
        if shutil.which(os.environ.get("OBS_AUDIT_PDFTOTEXT", "pdftotext")) is None:
            raise unittest.SkipTest("finalization audits the proof PDF through pdftotext (poppler-utils), absent in this lane's interpreter")
        out = self.assemble()
        proof = self.source / "proof_sets/verified"
        proof.mkdir(parents=True)
        write_json(proof / "native_observatory_v1.ipynb", {"cells": [{"cell_type": "code", "execution_count": 1, "outputs": [{"output_type": "stream", "text": "verified fixture"}]}]})
        (proof / "native_observatory_v1.html").write_text("verified fixture export")
        (proof / "native_observatory_v1.pdf").write_bytes(minimal_pdf(f"candidate /data/scratch/{getpass.getuser()}/publish/pkg"))
        files = [{"path": f"verified/{path.name}", "kind": path.suffix[1:], "sha256": sha256(path), "bytes": path.stat().st_size, "run_id": "fixture_run", "run_mode": "full", "slurm_job_id": "fixture_job"} for path in sorted(proof.iterdir())]
        write_json(proof / "manifest.json", {"schema": "dt-notebook-proof-set-v1", "files": files})
        summary = self.source / "verification_summary.json"
        from observatory.readiness import source_identity

        write_json(summary, {"run_id": "fixture_run", "slurm_job_id": "fixture_job", "run_mode": "full", "acceptance_green": True, "publication_manifest_sha256": sha256(out / "handoff/manifest.json"), "source_identity_now": source_identity(package_root())["sha256"]})
        with self.assertRaisesRegex(ValueError, "finalization refused"):
            finalize(out, proof, summary)
        self.assertFalse((out / "handoff/finalization.json").exists())


if __name__ == "__main__":
    unittest.main()
