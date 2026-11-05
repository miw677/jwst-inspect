"""The handoff checks see what a consumer would miss, whoever runs them: out-of-root references, undeclared label classes and receipts that must not say accepted."""

from __future__ import annotations

from pathlib import Path

import pytest

pxr = pytest.importorskip("pxr")

from dtlib import handoff  # noqa: E402
from programs import receiving_load  # noqa: E402

CONTRACT = {"up_axis": "Z", "meters_per_unit": 1.0, "default_prim": "World", "native_modules": {"OmniPBR.mdl"}}


def layer(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("#usda 1.0\n" + body, encoding="utf-8")
    return path


def package(tmp_path: Path, *, outside: bool) -> tuple[Path, Path]:
    """A package whose stage references one in-package layer and, when asked, one layer outside every allowed root."""
    root = tmp_path / "shared" / "pkg"
    layer(root / "layers" / "part.usda", 'def Mesh "Part"\n{\n    point3f[] points = [(0, 0, 0)]\n}\n')
    arcs = ['def Xform "Inside" (\n        prepend references = @./layers/part.usda@</Part>\n    )\n    {\n    }']
    if outside:
        layer(tmp_path / "private" / "geometry.usda", 'def Mesh "Geo"\n{\n    point3f[] points = [(1, 0, 0)]\n}\n')
        arcs.append(f'def Xform "Outside" (\n        prepend references = @{tmp_path / "private" / "geometry.usda"}@</Geo>\n    )\n    {{\n    }}')
        arcs.append(f'def Xform "Missing" (\n        prepend references = @{tmp_path / "private" / "absent.usda"}@</Geo>\n    )\n    {{\n    }}')
    body = '(\n    defaultPrim = "World"\n    metersPerUnit = 1\n    upAxis = "Z"\n)\ndef Xform "World" {\n    ' + "\n    ".join(arcs) + "\n}\n"
    return root, layer(root / "stage.usda", body)


def test_a_reference_outside_the_published_roots_is_flagged_even_when_it_resolves(tmp_path: Path) -> None:
    root, stage = package(tmp_path, outside=True)
    receipt = receiving_load.receive(stage, "/World/envs/env_0/T", package_root=root, allowed_roots=(str((tmp_path / "shared").resolve()),))
    prims = sorted(site["prim"] for site in receipt["out_of_root_sites"])
    assert prims == ["/World/Missing", "/World/Outside"]
    assert str(tmp_path / "private" / "geometry.usda") in receipt["out_of_root"]
    locked = {Path(item["path"]).name: item for item in receipt["dependency_lock"]}
    assert locked["geometry.usda"]["allowed"] is False and len(locked["geometry.usda"]["sha256"]) == 64
    row = handoff.stage_check(receipt, declared=None, **CONTRACT)
    assert row["published_roots_ok"] is False and row["out_of_root_sites"] == 2
    assert not handoff.stage_passes(row)
    assert "outside the published roots" in handoff.stage_issues("stage.usda", row)[0]


def test_a_package_that_stays_inside_the_published_roots_passes(tmp_path: Path) -> None:
    root, stage = package(tmp_path, outside=False)
    receipt = receiving_load.receive(stage, "/World/envs/env_0/T", package_root=root, allowed_roots=(str((tmp_path / "shared").resolve()),))
    assert receipt["out_of_root_sites"] == [] and receipt["out_of_root"] == [] and receipt["dependency_lock"] == []
    row = handoff.stage_check(receipt, declared=None, **CONTRACT)
    assert handoff.stage_passes(row)


def test_a_dependency_inside_the_renderer_install_is_native_not_a_miss(tmp_path: Path) -> None:
    root = tmp_path / "shared" / "pkg"
    module = layer(tmp_path / "isaac-sim" / "kit" / "mdl" / "base.usda", 'def Mesh "Base"\n{\n    point3f[] points = [(0, 0, 1)]\n}\n')
    stage = layer(root / "stage.usda", f'(\n    defaultPrim = "World"\n)\ndef Xform "World"\n{{\n    def Xform "Look" (\n        prepend references = @{module}@</Base>\n    )\n    {{\n    }}\n}}\n')
    shared, native = (str((tmp_path / "shared").resolve()),), (str((tmp_path / "isaac-sim").resolve()),)
    receipt = receiving_load.receive(stage, "/World/envs/env_0/T", package_root=root, allowed_roots=shared, native_roots=native)
    assert receipt["out_of_root"] == [] and receipt["out_of_root_sites"] == []
    assert [item["origin"] for item in receipt["dependency_lock"]] == ["renderer"]
    flagged = receiving_load.receive(stage, "/World/envs/env_0/T", package_root=root, allowed_roots=shared, native_roots=())
    assert flagged["out_of_root"] == [str(module)] and len(flagged["out_of_root_sites"]) == 1


def received(classes: dict[str, int], **extra) -> dict:
    """A minimal clean receipt carrying the given label classes."""
    return {"up_axis": "Z", "meters_per_unit": 1.0, "default_prim": "/World", "composition_errors": 0, "unresolved": [], "semantic_classes": classes, "out_of_root": [], "out_of_root_sites": [], **extra}


def test_an_undeclared_label_class_fails_the_label_rule_and_is_named() -> None:
    declared = handoff.declared_classes({"classes": {"mirror": {}, "truss": {}}, "zone_classes": {"keep_out": {}}})
    row = handoff.stage_check(received({"mirror": 3, "keep_out": 1, "antenna": 2}), declared=declared, **CONTRACT)
    assert row["labels_ok"] is False and row["undeclared_classes"] == "antenna"
    clean = handoff.stage_check(received({"mirror": 3, "keep_out": 1}), declared=declared, **CONTRACT)
    assert clean["labels_ok"] is True and handoff.stage_passes(clean)


def test_the_label_rule_survives_a_table_round_trip() -> None:
    import numpy as np

    assert handoff.labels_failed(np.False_) and handoff.labels_failed(False)
    assert not handoff.labels_failed(np.True_) and not handoff.labels_failed(None) and not handoff.labels_failed(float("nan"))


def test_a_receipt_is_accepted_only_when_every_stage_and_file_passes() -> None:
    clean = handoff.stage_check(received({}), declared=None, **CONTRACT)
    broken = handoff.stage_check(received({}, out_of_root=["/data/scratch/x.usdc"], out_of_root_sites=[{"layer": "l", "prim": "/World/Bus", "arc": "reference", "target": "/data/scratch/x.usdc"}]), declared=None, **CONTRACT)
    assert handoff.receipt_result([("a.usda", clean)], 0) == ("accepted", [])
    result, issues = handoff.receipt_result([("a.usda", clean), ("b.usda", broken)], 0)
    assert result == "issues" and len(issues) == 1 and "/World/Bus" in issues[0]
    result, issues = handoff.receipt_result([("a.usda", clean)], 3)
    assert result == "issues" and issues == ["3 files fail fixity"]


def test_only_a_listed_search_relative_module_path_is_native() -> None:
    listed = {**CONTRACT, "native_modules": {"OmniPBR.mdl", "gltf/pbr.mdl"}}
    for search_path in ("OmniPBR.mdl", "gltf/pbr.mdl"):
        row = handoff.stage_check(received({}, unresolved=[search_path]), declared=None, **listed)
        assert row["dependencies_ok"] and row["native_unresolved"] == 1, search_path
    for private in ("Base/OmniPBR.mdl", "pbr.mdl", "/gltf/pbr.mdl", "/data/scratch/someone/materials/OmniPBR.mdl", "./materials/OmniPBR.mdl", "../OmniPBR.mdl", "file:/data/scratch/nobody/OmniPBR.mdl", "omniverse://host/Library/OmniPBR.mdl", "https://example.org/OmniPBR.mdl"):
        row = handoff.stage_check(received({}, unresolved=[private]), declared=None, **listed)
        assert not row["dependencies_ok"] and row["real_misses"] == private


def test_a_container_receipt_exempts_nothing() -> None:
    row = handoff.stage_check(received({}, unresolved=["OmniPBR.mdl"]), declared=None, **{**CONTRACT, "native_modules": set()})
    assert not row["dependencies_ok"] and row["real_misses"] == "OmniPBR.mdl" and row["native_unresolved"] == 0
