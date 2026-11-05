"""The frozen G1-21, G1-23 and G1-25 files: every frozen version is frozen, supersedes a file that still exists and names who signs it, and the newest of each validates with no problems against the current published sources."""

from __future__ import annotations

import csv
import hashlib
import json
import re
from pathlib import Path

import pytest
import readable  # missing and untraversable paths both read as not mounted
import yaml

from dtlib import inspector_spec as spec_lib
from dtlib import mission_contract as mc
from programs import fault_inject

ROOT = Path(__file__).resolve().parents[1]
V2 = ROOT / "interface" / "v2"
# the newest frozen version of each family; a superseded version keeps its identity but is not validated against sources that moved after it froze
CURRENT = {"mission": V2 / "mission_contract_v1_3.yaml", "measurement": V2 / "inspector_spec_v1_1.yaml", "adapter": V2 / "target_adapter_schema_v1_2.yaml"}
FAMILIES = {"mission": "mission_contract_v", "measurement": "inspector_spec_v", "adapter": "target_adapter_schema_v"}
SIGNED = ["mission_contract_v1.yaml", "mission_contract_v1_1.yaml", "mission_contract_v1_2.yaml", "mission_contract_v1_3.yaml", "inspector_spec_v1.yaml", "inspector_spec_v1_1.yaml", "target_adapter_schema_v1.yaml"]
HISTORICAL_MISSION = V2 / "mission_contract_v1.yaml"
LIVE = Path("/data/shared/assets/digital_twin/jwst_inspect_scene/versions/v2").is_dir()


def version(path: Path, prefix: str) -> tuple[int, ...]:
    """The version tuple of an interface file name, so v1_2 sorts after v1_1."""
    return tuple(int(part) for part in path.stem.removeprefix(prefix).split("_"))


@pytest.mark.parametrize("family", sorted(FAMILIES))
def test_the_current_file_of_each_family_is_its_newest_version(family: str) -> None:
    newest = max(V2.glob(f"{FAMILIES[family]}*.yaml"), key=lambda p: version(p, FAMILIES[family]))
    assert newest == CURRENT[family]


@pytest.mark.parametrize("name", SIGNED)
def test_each_frozen_file_is_frozen_supersedes_its_predecessor_and_names_its_signers(name: str) -> None:
    doc = yaml.safe_load((V2 / name).read_text(encoding="utf-8"))
    assert doc["status"] == "frozen" and re.fullmatch(r"2026-\d\d-\d\d", str(doc["frozen_on"]))
    assert (ROOT / doc["supersedes"]).is_file()
    signers = doc["authority"]["sign_off"]
    assert signers and all(s["name"] and s["role"] and s["status"] for s in signers)
    # every signer is named in full, and the file says how an approval or a requested change is recorded
    assert all(len(s["name"].split()) >= 2 for s in signers), [s["name"] for s in signers]
    assert "recorded on the canonical request" in doc["authority"]["sign_off_rule"]


def test_the_current_adapter_schema_is_frozen_and_names_its_owner() -> None:
    doc = yaml.safe_load(CURRENT["adapter"].read_text(encoding="utf-8"))
    assert doc["status"] == "frozen" and (ROOT / doc["supersedes"]).is_file()
    assert len(doc["authority"]["owner"].split()) >= 2 and doc["authority"]["sign_off_rule"]


@pytest.mark.skipif(not LIVE, reason="published assets not mounted on this host")
def test_the_current_mission_contract_validates_with_every_scenario_instantiable() -> None:
    contract = mc.load(CURRENT["mission"])
    report = mc.validate(contract, ROOT)
    awaiting, waiting = mc.awaiting_approval(contract, report)
    assert mc.problems_beyond_approval(report, waiting) == []
    assert report["verdict"]["frozen"] and report["verdict"]["instantiable"] + len(waiting) == report["verdict"]["scenarios"] == 4
    if waiting:
        pytest.skip(f"scenarios {sorted(waiting)} instantiate once the approval lands {sorted(awaiting)}")


@readable.needs_records
@pytest.mark.skipif(not LIVE, reason="published assets not mounted on this host")
def test_the_current_measurement_specification_validates() -> None:
    spec = spec_lib.load(CURRENT["measurement"])
    if not spec_lib.register_path(spec, ROOT).is_file():
        pytest.skip("no Group 2 measurement register beside this package; set DT_MEASUREMENT_REGISTER")
    assert spec_lib.validate(spec, ROOT) == []


def test_the_current_damaged_target_reads_the_published_anomaly_scenes_not_the_retracted_injector() -> None:
    scenario = next(s for s in mc.load(CURRENT["mission"])["scenarios"] if s["id"] == "damaged_target")
    assert any("/jwst_anomaly_scenes/versions/" in i for i in scenario["inputs"])
    assert not any("fault_registry" in i or "fault_pack" in i for i in scenario["inputs"])
    assert all((Path(i) if Path(i).is_absolute() else ROOT / i).is_file() for i in scenario["inputs"]) or not LIVE


def test_the_frozen_footprint_sidecar_records_its_inputs() -> None:
    spec = spec_lib.load(CURRENT["measurement"])
    table = ROOT / spec["observability"]["footprint_table"]
    sidecar = json.loads(table.with_suffix(".sidecar.json").read_text(encoding="utf-8"))
    assert sidecar["extends"] == spec["extends"]
    assert sidecar["table_sha256"] == hashlib.sha256(table.read_bytes()).hexdigest()
    with table.open(encoding="utf-8") as handle:
        assert all(row["range_source"].startswith(("interface/v2/mission_contract_v1.yaml", "inspector_spec.yaml")) for row in csv.DictReader(handle))


def test_the_historical_damaged_target_command_still_parses_as_written() -> None:
    contract = mc.load(HISTORICAL_MISSION)
    scenario = next(s for s in contract["scenarios"] if s["id"] == "damaged_target")
    command = scenario["note"].split("python -m programs.fault_inject ", 1)[1].split(" authors ", 1)[0]
    filled = command.replace("<band>", "minor").replace("<episode seed>", "50").replace("<episode directory>", "/tmp/episode")
    args = fault_inject.build_parser().parse_args(filled.split())
    assert args.command == "inject" and args.family == "mli_missing" and args.seed == 50
    assert str(args.registry) in {i.split("#", 1)[0] for i in scenario["inputs"]} and str(args.stage) in scenario["inputs"]


def test_the_footprint_sidecar_command_rebuilds_the_frozen_specification() -> None:
    table = ROOT / spec_lib.load(CURRENT["measurement"])["observability"]["footprint_table"]
    sidecar = json.loads(table.with_suffix(".sidecar.json").read_text(encoding="utf-8"))
    assert sidecar["generated_by"] == f"python -m dtlib.inspector_spec --spec {sidecar['specification']} --write-footprint"
    assert (ROOT / sidecar["specification"]) == CURRENT["measurement"]


def test_every_sampling_latency_follows_its_rule() -> None:
    chart = spec_lib.load(CURRENT["measurement"])["timing"]["sampling_chart"]
    for sensor in ("range", "inertial", "attitude_estimate"):
        assert chart[sensor]["latency_s"]["value"] == pytest.approx(1.0 / chart[sensor]["rate_hz"]["value"])
    exposure = spec_lib.load(CURRENT["measurement"])["sensors"]["camera"]["exposure_s"]["value"]
    assert chart["camera"]["latency_s"]["value"] == pytest.approx(exposure / 2 + 1.0 / chart["camera"]["device_maximum_hz"]["value"], abs=5e-5)
    assert chart["camera"]["capture_cadence_hz"]["value"] < chart["camera"]["device_maximum_hz"]["value"]
