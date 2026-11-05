"""Host replacement: a damage layer holes the replaced faces of its host, hides the host instead when the replacement covers every face (a mesh whose every face is a hole is invalid topology to the RTX renderer), and the isolation and composed checks accept exactly that change."""

from __future__ import annotations

from pathlib import Path

from pxr import Sdf, Usd, UsdGeom

from dtlib import damage_layer as dl

HOST = "/World/Film/Geom"
SUBTREE = "/World/Film/Damage_X/Patch"


def grid_stage(path: Path, n: int = 3) -> Path:
    """A film of n by n quads under /World/Film."""
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.Xform.Define(stage, "/World")
    UsdGeom.Xform.Define(stage, "/World/Film")
    mesh = UsdGeom.Mesh.Define(stage, HOST)
    mesh.CreatePointsAttr([(x, y, 0.0) for y in range(n + 1) for x in range(n + 1)])
    faces = [[y * (n + 1) + x, y * (n + 1) + x + 1, (y + 1) * (n + 1) + x + 1, (y + 1) * (n + 1) + x] for y in range(n) for x in range(n)]
    mesh.CreateFaceVertexCountsAttr([4] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([i for f in faces for i in f])
    stage.SetDefaultPrim(stage.GetPrimAtPath("/World"))
    stage.Save()
    return path


def damage_layer(path: Path, source_path: Path, removed: list[int]) -> tuple[Path, list[int], str]:
    """Write the host override the damage writers author, plus a patch under the damage subtree."""
    source_stage = Usd.Stage.Open(str(source_path))
    source = UsdGeom.Mesh(source_stage.GetPrimAtPath(HOST))
    layer = Sdf.Layer.CreateNew(str(path))
    # ancestors stay overs, as in a damage layer authored over the composed scene
    for prim_path, type_name in (("/World/Film/Damage_X", "Xform"), (SUBTREE, "Mesh")):
        spec = Sdf.CreatePrimInLayer(layer, Sdf.Path(prim_path))
        spec.specifier, spec.typeName = Sdf.SpecifierDef, type_name
    stage = Usd.Stage.Open(layer)
    holes, change = dl.override_host_faces(stage, Sdf.Path(HOST), source, removed)
    layer.Save()
    return path, holes, change


def root(path: Path, sublayers: list[Path]) -> Path:
    layer = Sdf.Layer.CreateNew(str(path))
    layer.subLayerPaths = [str(p) for p in sublayers]
    layer.Save()
    return path


def test_partial_replacement_holes_the_replaced_faces(tmp_path: Path) -> None:
    source = grid_stage(tmp_path / "source.usda")
    layer, holes, change = damage_layer(tmp_path / "damage.usda", source, [4])
    assert (holes, change) == ([4], "holes")
    damaged = Usd.Stage.Open(str(root(tmp_path / "damaged.usda", [layer, source])))
    mesh = UsdGeom.Mesh(damaged.GetPrimAtPath(HOST))
    assert list(mesh.GetHoleIndicesAttr().Get()) == [4]
    assert UsdGeom.Imageable(mesh).ComputeVisibility() == UsdGeom.Tokens.inherited
    assert dl.layer_isolation(layer, "/World/Film/Damage_X", HOST)["status"] == "PASS"
    assert dl.composed_diff(root(tmp_path / "healthy.usda", [source]), tmp_path / "damaged.usda", ["/World/Film/Damage_X"], {HOST: [4]})["status"] == "PASS"


def test_full_replacement_hides_the_host_and_passes_the_checks(tmp_path: Path) -> None:
    source = grid_stage(tmp_path / "source.usda")
    every = list(range(9))
    layer, holes, change = damage_layer(tmp_path / "damage.usda", source, every)
    assert (holes, change) == ([], "hidden")
    damaged = Usd.Stage.Open(str(root(tmp_path / "damaged.usda", [layer, source])))
    mesh = UsdGeom.Mesh(damaged.GetPrimAtPath(HOST))
    assert not mesh.GetHoleIndicesAttr().HasAuthoredValue()
    assert UsdGeom.Imageable(mesh).ComputeVisibility() == UsdGeom.Tokens.invisible
    assert dl.layer_isolation(layer, "/World/Film/Damage_X", HOST)["status"] == "PASS"
    assert dl.composed_diff(root(tmp_path / "healthy.usda", [source]), tmp_path / "damaged.usda", ["/World/Film/Damage_X"], {HOST: every})["status"] == "PASS"


def test_hidden_host_without_full_declaration_is_refused(tmp_path: Path) -> None:
    source = grid_stage(tmp_path / "source.usda")
    damage_layer(tmp_path / "damage.usda", source, list(range(9)))
    root(tmp_path / "damaged.usda", [tmp_path / "damage.usda", source])
    diff = dl.composed_diff(root(tmp_path / "healthy.usda", [source]), tmp_path / "damaged.usda", ["/World/Film/Damage_X"], {HOST: [0, 1]})
    assert diff["status"] == "FAIL"
    assert {"path": HOST, "what": "attribute visibility"} in diff["changed_outside_declared"]
