"""Publication staging: release names split into deliverable and version, provenance paths rewrite to the sealed record and the commit, the manifest follows, and the reproduction record refuses private paths."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from dtlib import publication as pub


def test_split_release() -> None:
    assert pub.split_release("jwst_inspect_scene_v1_3") == ("jwst_inspect_scene", "v1_3")
    assert pub.split_release("roman_inspect_scene_v0_3") == ("roman_inspect_scene", "v0_3")
    with pytest.raises(ValueError):
        pub.split_release("jwst_inspect_scene")


def test_rewrite_and_manifest(tmp_path: Path) -> None:
    package = tmp_path / "pkg"
    package.mkdir()
    attempt = "/data/scratch/someone/digital_twin/executions/target_build_v1__x"
    (package / "report.json").write_text(json.dumps({"stage": f"{attempt}/outputs/runs/r/package/x.usda", "spec": "/home/someone/clone/digital_twin/config/a.yaml"}))
    (package / "render.npy").write_bytes(b"\0" * 8)
    pd.DataFrame([{"path": "report.json", "sha256": pub.sha256_file(package / "report.json"), "bytes": 1}, {"path": "render.npy", "sha256": pub.sha256_file(package / "render.npy"), "bytes": 8}]).to_csv(package / "asset_manifest.csv", index=False)
    staged = pub.stage_version(package, tmp_path / "publish", group="digital_twin", deliverable="jwst_inspect_scene", version="v1_3")
    assert staged == tmp_path / "publish" / "digital_twin" / "jwst_inspect_scene" / "versions" / "v1_3"
    (staged / "physics.usda").write_text('string p = "/home/someone/worktrees/other/digital_twin/config/b.yaml"\n')
    rows = pub.rewrite_tree(staged, [(attempt, "/data/groups/digital_twin/records/runs/reuse_reproduction/target_build_v1__x/attempt")], max_bytes=1 << 20, patterns=[(pub.clone_pattern("digital_twin"), f"git:{'a' * 40}:digital_twin/")])
    assert sorted(r["path"] for r in rows) == ["physics.usda", "report.json"]
    assert f"git:{'a' * 40}:digital_twin/config/b.yaml" in (staged / "physics.usda").read_text()
    assert not pub.private_mentions(staged, max_bytes=1 << 20)
    assert pub.refresh_manifest(staged, "asset_manifest.csv") == 1
    frame = pd.read_csv(staged / "asset_manifest.csv")
    assert frame.loc[frame["path"] == "report.json", "sha256"].iloc[0] == pub.sha256_file(staged / "report.json")


def test_a_sealed_package_path_becomes_the_commit_and_records_stay(tmp_path: Path) -> None:
    record = "/data/groups/digital_twin/records/runs/reuse_reproduction/target_build_v1__x/attempt/outputs/runs/r/report.json"
    (tmp_path / "physics_v1.usda").write_text(f'string p = "/data/groups/digital_twin/config/targets/roman/mass_budget.yaml"\nstring r = "{record}"\n')
    pattern = pub.published_root_pattern("/data/groups/digital_twin", ["records"])
    rows = pub.rewrite_tree(tmp_path, [], max_bytes=1 << 20, patterns=[(pattern, f"git:{'b' * 40}:digital_twin/")])
    text = (tmp_path / "physics_v1.usda").read_text()
    assert [r["path"] for r in rows] == ["physics_v1.usda"]
    assert f"git:{'b' * 40}:digital_twin/config/targets/roman/mass_budget.yaml" in text
    assert record in text


def test_private_mention_is_found(tmp_path: Path) -> None:
    (tmp_path / "note.md").write_text("see /data/scratch/other/run for details")
    assert pub.private_mentions(tmp_path, max_bytes=1 << 20)[0]["mention"] == "/data/scratch/other"


def test_reproduce_refuses_private_paths(tmp_path: Path) -> None:
    source = tmp_path / "input.bin"
    source.write_bytes(b"x")
    with pytest.raises(ValueError, match="private"):
        pub.write_reproduce(tmp_path, repository="r", commit="a" * 40, entry_point="cd /home/someone && run", environment="e", run_record="slurm:1", inputs=[])
    path = pub.write_reproduce(tmp_path, repository="r", commit="a" * 40, entry_point="run", environment="e", run_record="slurm:1", inputs=[source])
    assert json.loads(path.read_text())["inputs"][0]["sha256"] == pub.sha256_file(source)


def test_manifest_row_requires_provenance(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "REPRODUCE.json").write_text("{}")
    pd.DataFrame([{"path": "a.txt", "role": "root", "bytes": 1, "sha256": pub.sha256_file(tmp_path / "a.txt"), "source": "s", "license": "l", "retrieved_at_utc": "t", "intended_use": "u"}]).to_csv(tmp_path / "m.csv", index=False)
    with pytest.raises(ValueError, match="blank"):
        pub.add_manifest_row(tmp_path, "m.csv", "REPRODUCE.json", role="root", source="s")
    pub.add_manifest_row(tmp_path, "m.csv", "REPRODUCE.json", role="root", source="s", license="l", retrieved_at_utc="t", intended_use="u")
    frame = pd.read_csv(tmp_path / "m.csv")
    assert list(frame["path"]) == ["a.txt", "REPRODUCE.json"]
    assert frame.loc[1, "sha256"] == pub.sha256_file(tmp_path / "REPRODUCE.json")


def test_a_private_path_inside_a_binary_layer_is_found(tmp_path: Path) -> None:
    from pxr import Sdf

    layer = Sdf.Layer.CreateNew(str(tmp_path / "overlay.usdc"))
    layer.customLayerData = {"source": "/data/scratch/someone/run/scene.usda"}
    layer.Save()
    assert pub.private_mentions(tmp_path, max_bytes=1 << 20)[0]["path"] == "overlay.usdc"
