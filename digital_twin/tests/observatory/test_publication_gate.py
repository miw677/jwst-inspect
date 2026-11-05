"""What the asset gate refuses never reaches a staged package: published versions are not walked for inputs, legacy aliases move to pinned versions, unnamed retained copies stay behind, package layers name package files by relative path, and record paths and redactions survive prose conventions."""

import getpass
import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from test_publication import write_json

from observatory.common import environment_flight_state, package_configuration
from observatory.launching import manifest_closure
from observatory.publication import (
    FOREIGN_INPUT,
    OTHER_SCRATCH,
    OTHER_SCRATCH2,
    OTHER_SCRATCH2_TOKEN,
    OTHER_SCRATCH_TOKEN,
    brace_alternatives,
    cited_file_present,
    digest_citation,
    private_matches,
    record_reference_findings,
    record_substitutions,
    redaction_pairs,
    rewrite_usd_layers,
    usd_closure_findings,
)


def require_pxr():
    try:
        import pxr  # noqa: F401
    except ImportError:
        raise unittest.SkipTest("the layer rewrite and scan need pxr; run under the attempt validation environment") from None


class ClosureTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)

    def test_a_published_manifest_is_included_but_not_followed(self):
        record = self.base / "records/run/package/scene.usda"
        record.parent.mkdir(parents=True)
        record.write_text("#usda 1.0\n")
        published = self.base / "assets/scene/versions/v2"
        write_json(published / "acceptance_report.json", {"package": str(record)})
        seed = self.base / "attempt/outputs/assets/manifest.json"
        write_json(seed, {"report": str(published / "acceptance_report.json")})
        self.assertIn(record.resolve(), manifest_closure([seed]))
        walked = manifest_closure([seed], leaves=[published])
        self.assertIn((published / "acceptance_report.json").resolve(), walked)
        self.assertNotIn(record.resolve(), walked)


class RecordPathTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.records = self.base / "records/runs"
        self.reports = self.records / "reuse_reproduction/run_a/attempt/reports"
        self.reports.mkdir(parents=True)

    def test_a_brace_list_stands_for_each_of_its_paths(self):
        self.assertEqual(brace_alternatives("r/{a,b}/x{1,2}.csv"), ["r/a/x1.csv", "r/a/x2.csv", "r/b/x1.csv", "r/b/x2.csv"])
        self.assertEqual(brace_alternatives("r/{only}.csv"), ["r/{only}.csv"])

    def test_every_path_of_a_brace_list_is_checked(self):
        (self.reports / "acceptance.csv").write_text("a\n")
        package = self.base / "package"
        package.mkdir()
        (package / "log.md").write_text(f"Reports in `{self.reports}/{{acceptance,black_floor}}.csv` (LD-01 passed).\n")
        with patch.dict(os.environ, {"OBS_PUBLICATION_RECORDS": str(self.records)}):
            findings = record_reference_findings(package)
        self.assertEqual(findings, [{"record_path": f"{self.reports}/black_floor.csv", "named_in": "log.md"}])
        (self.reports / "black_floor.csv").write_text("b\n")
        with patch.dict(os.environ, {"OBS_PUBLICATION_RECORDS": str(self.records)}):
            self.assertEqual(record_reference_findings(package), [])

    def test_a_digest_citation_names_its_file_and_must_match_its_bytes(self):
        selection = self.reports / "payload_selection.json"
        selection.write_text('{"selected": true}\n')
        digest = hashlib.sha256(selection.read_bytes()).hexdigest()
        package = self.base / "package"
        package.mkdir()
        record = package / "engineering.json"
        write_json(record, {"selection": f"{selection}@{digest[:16]}"})
        with patch.dict(os.environ, {"OBS_PUBLICATION_RECORDS": str(self.records)}):
            self.assertEqual(record_reference_findings(package), [])
        write_json(record, {"selection": f"{selection}@{'0' * 16}"})
        with patch.dict(os.environ, {"OBS_PUBLICATION_RECORDS": str(self.records)}):
            self.assertEqual(record_reference_findings(package), [{"record_path": f"{selection}@{'0' * 16}", "named_in": "engineering.json"}])

    def test_hydration_reads_a_digest_citation_as_its_file_and_bytes(self):
        selection = self.reports / "payload_selection.json"
        selection.write_text('{"selected": true}\n')
        digest = hashlib.sha256(selection.read_bytes()).hexdigest()[:16]
        self.assertEqual(digest_citation(f"{selection}@{digest}"), (str(selection), digest))
        self.assertEqual(digest_citation(str(selection)), (str(selection), None))
        self.assertTrue(cited_file_present(*digest_citation(f"{selection}@{digest}")))
        self.assertFalse(cited_file_present(*digest_citation(f"{selection}@{'0' * 16}")))
        self.assertFalse(cited_file_present(*digest_citation(f"{selection}.missing@{digest}")))

    def test_a_seal_naming_its_source_by_id_maps_the_private_executions_folder(self):
        account = getpass.getuser()
        record = self.records / "reuse_reproduction/target_build_v1__x__abc123"
        write_json(record / "seal.json", {"source": "target_build_v1__x__abc123", "sealed_by": account, "relocation": {"targets": [str(record / "attempt")]}})
        (record / "attempt").mkdir()
        executions = self.base / "scratch/{account}/executions"
        with patch.dict(os.environ, {"OBS_PRIVATE_EXECUTIONS": str(executions)}):
            pairs = record_substitutions(self.base / "scratch/elsewhere/attempt", self.records)
        self.assertEqual(pairs, [(str(self.base / f"scratch/{account}/executions/target_build_v1__x__abc123"), str(record / "attempt"))])

    def test_an_empty_snapshot_of_a_sealed_attempt_neither_maps_nor_displaces_its_record(self):
        account = getpass.getuser()
        record = self.records / "study/run__x__abc123"
        write_json(record / "seal.json", {"source": "run__x__abc123", "sealed_by": account, "copy": "attempt", "relocation": {"targets": [str(record / "attempt")]}})
        (record / "attempt").mkdir()
        # a directory seal that copied nothing writes its seal but no record folder; it sorts after the attempt record
        empty = self.records / "study/snapshots_20261008/run__x__abc123"
        write_json(empty / "seal.json", {"source": "run__x__abc123", "sealed_by": account, "copy": "directory", "files": 0, "relocation": {"targets": [str(empty / "directory")]}})
        executions = self.base / "scratch/{account}/executions"
        with patch.dict(os.environ, {"OBS_PRIVATE_EXECUTIONS": str(executions)}):
            pairs = record_substitutions(self.base / "scratch/elsewhere/attempt", self.records)
        self.assertEqual(pairs, [(str(self.base / f"scratch/{account}/executions/run__x__abc123"), str(record / "attempt"))])

    def test_another_scratch_folder_in_a_record_becomes_a_token(self):
        text = "stages in /data/scratch/ov-pool/demo_data/truescale_dual.usdc and ${DT_PRIVATE_SCRATCH}/run/log.txt"
        redacted = OTHER_SCRATCH.sub(OTHER_SCRATCH_TOKEN, text)
        self.assertEqual(redacted, "stages in ${DT_SCRATCH}/ov-pool/demo_data/truescale_dual.usdc and ${DT_PRIVATE_SCRATCH}/run/log.txt")
        self.assertNotIn("/data/scratch/", redacted)

    def test_a_scratch2_folder_in_a_record_becomes_its_own_token(self):
        text = "captures in /data/scratch2/ov-pool/captures/a.png beside /data/scratch/ov-pool/demo_data/b.usdc"
        redacted = OTHER_SCRATCH2.sub(OTHER_SCRATCH2_TOKEN, OTHER_SCRATCH.sub(OTHER_SCRATCH_TOKEN, text))
        self.assertEqual(redacted, "captures in ${DT_SCRATCH2}/ov-pool/captures/a.png beside ${DT_SCRATCH}/ov-pool/demo_data/b.usdc")

    def test_a_scratch2_private_folder_is_found_and_redacted_by_its_own_token(self):
        account = getpass.getuser()
        data = f"run at /data/scratch2/{account}/digital_twin/executions/x and /data/scratch/{account}/old".encode()
        self.assertEqual(len(private_matches(data, {account}, 5)), 2)
        self.assertIn((f"/data/scratch2/{account}", "${DT_PRIVATE_SCRATCH2}"), redaction_pairs([account]))
        self.assertIn((f"/data/scratch/{account}", "${DT_PRIVATE_SCRATCH}"), redaction_pairs([account]))
        foreign = b"/data/scratch2/member_1/digital_twin/executions/run_v1__20261030T120000Z__member_1__abc123/inputs/scene.usdc"
        self.assertEqual(FOREIGN_INPUT.findall(foreign), [foreign])

    def test_a_seal_naming_a_scratch2_source_maps_the_scratch2_folder(self):
        account = getpass.getuser()
        record = self.records / "reuse_reproduction/run_v1__x__abc123"
        write_json(record / "seal.json", {"source": "${DT_PRIVATE_SCRATCH2}/digital_twin/executions/run_v1__x__abc123", "sealed_by": account, "relocation": {"targets": [str(record / "attempt")]}})
        (record / "attempt").mkdir()
        pairs = record_substitutions(self.base / "scratch/elsewhere/attempt", self.records)
        self.assertEqual(pairs, [(f"/data/scratch2/{account}/digital_twin/executions/run_v1__x__abc123", str(record / "attempt"))])

    def test_an_id_only_seal_names_the_scratch_area_that_holds_the_attempt(self):
        account = getpass.getuser()
        record = self.records / "reuse_reproduction/run_v1__x__def456"
        write_json(record / "seal.json", {"source": "run_v1__x__def456", "sealed_by": account, "relocation": {"targets": [str(record / "attempt")]}})
        (record / "attempt").mkdir()
        templates = f"{self.base}/s2/{{account}}/executions,{self.base}/s1/{{account}}/executions"
        with patch.dict(os.environ, {"OBS_PRIVATE_EXECUTIONS": templates}):
            absent = record_substitutions(self.base / "scratch/elsewhere/attempt", self.records)
            (self.base / f"s2/{account}/executions/run_v1__x__def456").mkdir(parents=True)
            held = record_substitutions(self.base / "scratch/elsewhere/attempt", self.records)
        self.assertEqual(absent, [(str(self.base / f"s1/{account}/executions/run_v1__x__def456"), str(record / "attempt"))])
        self.assertEqual(held, [(str(self.base / f"s2/{account}/executions/run_v1__x__def456"), str(record / "attempt"))])


class LayerTests(unittest.TestCase):
    def setUp(self):
        require_pxr()
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)

    def test_asset_paths_into_the_package_become_layer_relative(self):
        from pxr import Sdf

        staged = self.base / "out/attempt"
        layer_path = staged / "outputs/stage.usda"
        layer_path.parent.mkdir(parents=True)
        layer = Sdf.Layer.CreateNew(str(layer_path))
        prim = Sdf.CreatePrimInLayer(layer, "/World/Mars")
        Sdf.AttributeSpec(prim, "inputs:texture", Sdf.ValueTypeNames.Asset).default = Sdf.AssetPath("/src/attempt/outputs/textures/Mars.png")
        Sdf.AttributeSpec(prim, "inputs:lut", Sdf.ValueTypeNames.Asset).default = Sdf.AssetPath("/src/attempt/inputs/renderer/lut.exr")
        Sdf.AttributeSpec(prim, "inputs:stars", Sdf.ValueTypeNames.Asset).default = Sdf.AssetPath("/data/shared/raw/env_lighting/starmap.exr")
        Sdf.AttributeSpec(prim, "observatory:manifest", Sdf.ValueTypeNames.String).default = "/src/attempt/outputs/solar/manifest.json"
        layer.Save()
        rewrite_usd_layers([layer_path], [("/src/attempt", "/pub/attempt")], sys.executable, within={"published": "/pub/attempt", "staged": str(staged)})
        layer = Sdf.Layer.FindOrOpen(str(layer_path))
        layer.Reload()
        attributes = layer.GetPrimAtPath("/World/Mars").attributes
        self.assertEqual(attributes["inputs:texture"].default.path, "./textures/Mars.png")
        self.assertEqual(attributes["inputs:lut"].default.path, "../inputs/renderer/lut.exr")
        self.assertEqual(attributes["inputs:stars"].default.path, "/data/shared/raw/env_lighting/starmap.exr")
        self.assertEqual(attributes["observatory:manifest"].default, "/pub/attempt/outputs/solar/manifest.json")

    def test_a_renderer_module_path_is_not_a_missing_file(self):
        from pxr import Sdf

        root = self.base / "package"
        layer_path = root / "attempt/outputs/assets/Roman.usda"
        layer_path.parent.mkdir(parents=True)
        layer = Sdf.Layer.CreateNew(str(layer_path))
        prim = Sdf.CreatePrimInLayer(layer, "/Roman/Looks/Panel/Shader")
        Sdf.AttributeSpec(prim, "info:mdl:sourceAsset", Sdf.ValueTypeNames.Asset).default = Sdf.AssetPath("gltf/pbr.mdl")
        Sdf.AttributeSpec(prim, "inputs:missing", Sdf.ValueTypeNames.Asset).default = Sdf.AssetPath("./layers/absent.usda")
        layer.Save()
        findings = usd_closure_findings(root, Path("/data/shared/assets/digital_twin/test_pkg"), sys.executable)
        self.assertEqual([(row["asset"], row["reason"]) for row in findings], [("./layers/absent.usda", "missing")])


class FlightStateTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "flight_state_jwst.json"
        self.path.write_text(json.dumps({"environment_layer": "/data/shared/assets/x/versions/v2/layers/environment_epoch.usda"}))

    def entry(self, **change):
        data = self.path.read_bytes()
        return {"path": str(self.path), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(), **change}

    def test_the_pinned_flight_state_is_read_only_at_its_digest(self):
        self.assertEqual(environment_flight_state({"environment_flight_state": self.entry()})["environment_layer"], "/data/shared/assets/x/versions/v2/layers/environment_epoch.usda")
        with self.assertRaisesRegex(ValueError, "pinned digest"):
            environment_flight_state({"environment_flight_state": self.entry(sha256="0" * 64)})

    def test_an_earlier_configuration_defers_to_the_package_pin(self):
        pinned = package_configuration()["environment_flight_state"]
        if not Path(pinned["path"]).is_file():
            raise unittest.SkipTest(f"the pinned flight state {pinned['path']} is not mounted in this lane")
        self.assertIn("/flight_stages/versions/", pinned["path"])
        self.assertEqual(environment_flight_state({}), json.loads(Path(pinned["path"]).read_text()))


if __name__ == "__main__":
    unittest.main()
