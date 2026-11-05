"""The mission-frames check judges the releases the newest contract names and rejects a frames document, calibration, frame graph or contract that disagrees with the release."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import pytest
import yaml

from dtlib import gatefixtures, gaterows
from programs import mission_frames_check

TEAM = Path(__file__).resolve().parents[1]
ASSETS = Path("/data/shared/assets/digital_twin")
FRAME_GRAPH = ASSETS / "frame_reference/versions/v1/interface/frame_graph.json"
CONTRACT = mission_frames_check.newest_contract(TEAM / "interface" / "v2")
# each target with the release root the newest frozen contract names; a release named before its approval is judged once it lands
RELEASES = {name: Path(entry["release"]) for name, entry in yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))["mission"]["targets"].items()}
NAMES = sorted(RELEASES)
TARGETS = [pytest.param(name, marks=pytest.mark.skipif(not RELEASES[name].is_file(), reason=f"{RELEASES[name]} is not yet published")) for name in NAMES]
# published release roots, for a calibration or destination derived from a scene other than the one under judgement
SCENES = [
    ASSETS / "roman_inspect_scene/versions/v4/roman_inspect_scene_v4.usda",
    ASSETS / "jwst_inspect_scene/versions/v2/jwst_inspect_scene_v2.usda",
]
OTHER_SCENE = SCENES[0]


def other_scene(target: str) -> Path:
    """A published release root that is not the target's named release."""
    return next(path for path in SCENES if path != RELEASES[target])

pytestmark = pytest.mark.skipif(not (FRAME_GRAPH.is_file() and OTHER_SCENE.is_file() and RELEASES["jwst"].is_file()), reason="published releases or frame reference not mounted")


def judge(target: str, **replaced: Path) -> dict:
    """Judge a target's published release with any of its inputs replaced."""
    return mission_frames_check.check_release(target, root=TEAM, release_root=RELEASES[target], frame_graph=replaced.pop("frame_graph", FRAME_GRAPH), **replaced)


def naming(target: str, tmp_path: Path) -> Path:
    """The mission contract with this target's release set to the release under judgement, so one other fault can be isolated."""
    return gatefixtures.contract_with(CONTRACT, tmp_path / "control" / CONTRACT.name, target=target, release=str(RELEASES[target]))


def calibration_of(target: str) -> Path:
    """A target's mission-frame calibration."""
    return TEAM / "data" / "calibration" / f"mission_frames_{target}.json"


@pytest.mark.parametrize("target", TARGETS)
def test_a_published_release_agrees_with_its_document_calibration_and_graph(target: str) -> None:
    result = judge(target)
    assert all({"check", "expected", "measured", "threshold", "status"} <= set(row) for row in result["rows"])
    # the newest frozen contract names the current releases, so every row passes on the published bytes
    assert gaterows.failed(result["rows"]) == []
    assert [row["status"] for row in result["rows"]] == ["PASS"] * 6


@pytest.mark.parametrize("target", TARGETS)
def test_a_contract_that_names_the_release_under_judgement_passes_every_row(tmp_path: Path, target: str) -> None:
    result = judge(target, contract=naming(target, tmp_path))
    assert result["passed"] and gaterows.failed(result["rows"]) == []


@pytest.mark.parametrize("target", TARGETS)
def test_a_contract_that_names_another_release_fails_that_row_and_nothing_else(tmp_path: Path, target: str) -> None:
    other = next(name for name in NAMES if name != target)
    wrong = gatefixtures.contract_with(CONTRACT, tmp_path / CONTRACT.name, target=target, release=str(RELEASES[other]))
    assert gaterows.failed(judge(target, contract=wrong)["rows"]) == ["mission_frames.contract_names_release"]


@pytest.mark.parametrize("target", TARGETS)
def test_a_frames_document_in_another_convention_fails_its_row_and_nothing_else(tmp_path: Path, target: str) -> None:
    document = RELEASES[target].parent / "coordinate_frames.md"
    stated = mission_frames_check.document_convention(document)["up_axis"]
    other = next(axis for axis in ("Y", "Z") if axis != stated)
    broken = gatefixtures.text_replaced(document, tmp_path / "coordinate_frames.md", old=f"- **up_axis:** {stated}", new=f"- **up_axis:** {other}")
    result = judge(target, frames_document=broken, contract=naming(target, tmp_path))
    assert gaterows.failed(result["rows"]) == ["mission_frames.document_matches_stage"]


@pytest.mark.parametrize("target", TARGETS)
def test_a_calibration_from_another_scene_fails_its_row_and_nothing_else(tmp_path: Path, target: str) -> None:
    broken = gatefixtures.json_with(calibration_of(target), tmp_path / calibration_of(target).name, scene_package_sha256=hashlib.sha256(other_scene(target).read_bytes()).hexdigest())
    result = judge(target, calibration=broken, contract=naming(target, tmp_path))
    assert gaterows.failed(result["rows"]) == ["mission_frames.calibration_pins_release"]


@pytest.mark.parametrize("target", TARGETS)
def test_a_frame_graph_without_the_asset_frame_or_with_it_misplaced_fails_its_row_and_nothing_else(tmp_path: Path, target: str) -> None:
    asset = f"{target.upper()}_ASSET"
    removed = gatefixtures.frame_graph_with(FRAME_GRAPH, tmp_path / "removed" / FRAME_GRAPH.name, frame=asset, remove=True)
    moved = gatefixtures.frame_graph_with(FRAME_GRAPH, tmp_path / "moved" / FRAME_GRAPH.name, frame=asset, parent="ECLIPJ2000_SUN")
    for broken in (removed, moved):
        result = judge(target, frame_graph=broken, contract=naming(target, tmp_path))
        assert gaterows.failed(result["rows"]) == ["mission_frames.graph_places_asset"]


def test_a_contract_citing_a_source_that_is_not_there_fails_contract_sources(tmp_path: Path) -> None:
    contract = yaml.safe_load(CONTRACT.read_text(encoding="utf-8"))
    entry = next(name for name, value in contract["frames_and_time"].items() if isinstance(value, dict) and value.get("source"))
    control = naming("jwst", tmp_path)
    broken = gatefixtures.contract_with(control, tmp_path / "broken" / CONTRACT.name, frame_source=(entry, "research/not_there.md"))
    assert gaterows.failed(judge("jwst", contract=broken)["rows"]) == ["mission_frames.contract_sources"]


def test_a_fixture_never_touches_what_it_is_derived_from(tmp_path: Path) -> None:
    sources = [CONTRACT, FRAME_GRAPH, calibration_of("jwst"), RELEASES["jwst"].parent / "coordinate_frames.md"]
    before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources]
    naming("jwst", tmp_path)
    gatefixtures.frame_graph_with(FRAME_GRAPH, tmp_path / "g.json", frame="JWST_ASSET", remove=True)
    gatefixtures.json_with(calibration_of("jwst"), tmp_path / "c.json", scene_package_sha256="0")
    gatefixtures.text_replaced(sources[3], tmp_path / "d.md", old="- **up_axis:** Z", new="- **up_axis:** Y")
    assert [hashlib.sha256(path.read_bytes()).hexdigest() for path in sources] == before


def test_a_draft_contract_fails_contract_frozen_and_nothing_else(tmp_path: Path) -> None:
    control = naming("jwst", tmp_path)
    draft = gatefixtures.yaml_with(control, tmp_path / "draft" / CONTRACT.name, lambda content: content.update(status="draft"))
    assert gaterows.failed(judge("jwst", contract=draft)["rows"]) == ["mission_frames.contract_frozen"]


def test_a_relative_release_resolves_against_the_package_root_not_the_working_directory(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    relative = gatefixtures.contract_with(CONTRACT, tmp_path / "relative" / CONTRACT.name, target="jwst", release=os.path.relpath(RELEASES["jwst"], TEAM))
    monkeypatch.chdir(tmp_path)
    assert gaterows.failed(judge("jwst", contract=relative)["rows"]) == []


def staged_copy(target: str, tmp_path: Path) -> Path:
    """A byte-identical staged copy of a target's release root and frames document, as the gate stages a version before approval."""
    staged = tmp_path / "publish" / Path(*RELEASES[target].parts[-5:])
    staged.parent.mkdir(parents=True)
    staged.write_bytes(RELEASES[target].read_bytes())
    (staged.parent / "coordinate_frames.md").write_bytes((RELEASES[target].parent / "coordinate_frames.md").read_bytes())
    return staged


def test_a_contract_naming_the_empty_destination_of_a_staged_root_passes_through_the_staged_copy(tmp_path: Path) -> None:
    staged = staged_copy("jwst", tmp_path)
    destination = tmp_path / "custody" / Path(*RELEASES["jwst"].parts[-5:])
    contract = gatefixtures.contract_with(CONTRACT, tmp_path / "control" / CONTRACT.name, target="jwst", release=str(destination))
    judged = mission_frames_check.check_release("jwst", root=TEAM, release_root=staged, frame_graph=FRAME_GRAPH, contract=contract, published_root=destination)
    assert gaterows.failed(judged["rows"]) == []
    # without the destination the named path does not exist yet, so only the contract row fails
    unbound = mission_frames_check.check_release("jwst", root=TEAM, release_root=staged, frame_graph=FRAME_GRAPH, contract=contract)
    assert gaterows.failed(unbound["rows"]) == ["mission_frames.contract_names_release"]


def test_a_destination_that_already_holds_other_bytes_is_judged_by_those_bytes(tmp_path: Path) -> None:
    staged = staged_copy("jwst", tmp_path)
    destination = tmp_path / "custody" / Path(*RELEASES["jwst"].parts[-5:])
    destination.parent.mkdir(parents=True)
    destination.write_bytes(other_scene("jwst").read_bytes())
    contract = gatefixtures.contract_with(CONTRACT, tmp_path / "control" / CONTRACT.name, target="jwst", release=str(destination))
    judged = mission_frames_check.check_release("jwst", root=TEAM, release_root=staged, frame_graph=FRAME_GRAPH, contract=contract, published_root=destination)
    assert gaterows.failed(judged["rows"]) == ["mission_frames.contract_names_release"]
