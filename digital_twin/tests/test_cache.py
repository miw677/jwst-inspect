"""The identity-keyed cache: keys change with any input, hits are validated file by file, misses say why."""

from __future__ import annotations

from pathlib import Path

from dtlib import cache


def _inputs(tmp_path: Path) -> list[Path]:
    a = tmp_path / "a.txt"
    a.write_text("alpha", encoding="utf-8")
    return [a]


def test_key_changes_with_inputs_knobs_image_and_code(tmp_path: Path) -> None:
    inputs = _inputs(tmp_path)
    base = cache.cache_key(inputs=inputs, knobs={"spp": 64}, image="img:1")
    assert base == cache.cache_key(inputs=inputs, knobs={"spp": 64}, image="img:1")
    assert base != cache.cache_key(inputs=inputs, knobs={"spp": 128}, image="img:1")
    assert base != cache.cache_key(inputs=inputs, knobs={"spp": 64}, image="img:2")
    inputs[0].write_text("beta", encoding="utf-8")
    assert base != cache.cache_key(inputs=inputs, knobs={"spp": 64}, image="img:1")


def test_key_is_stable_when_identical_inputs_move_between_run_directories(tmp_path: Path) -> None:
    first = tmp_path / "run_a" / "views.json"
    second = tmp_path / "run_b" / "views.json"
    first.parent.mkdir()
    second.parent.mkdir()
    first.write_text('{"views": 12}\n', encoding="utf-8")
    second.write_bytes(first.read_bytes())
    assert cache.cache_key(inputs=[first], knobs={"spp": 128}) == cache.cache_key(inputs=[second], knobs={"spp": 128})


def test_store_then_lookup_round_trips_and_materialises(tmp_path: Path, capsys) -> None:
    store = cache.Cache(tmp_path / "cache")
    artifact = tmp_path / "frame.npy"
    artifact.write_bytes(b"\x00" * 32)
    key = cache.cache_key(inputs=_inputs(tmp_path), knobs={"k": 1})
    assert store.lookup(key) is None
    assert "reason=absent" in capsys.readouterr().out
    entry = store.store(key, [artifact], meta={"producer": "test"}, elapsed_s=1.5)
    hit = store.lookup(key)
    assert hit is not None and hit.artifacts[0]["name"] == "frame.npy" and hit.meta["producer"] == "test"
    copies = cache.Cache.materialise(hit, tmp_path / "run")
    assert copies[0].read_bytes() == b"\x00" * 32
    assert entry.root == hit.root


def test_a_linked_hit_shares_the_entry_inode_and_the_default_still_copies(tmp_path: Path) -> None:
    store = cache.Cache(tmp_path / "cache", link=True)
    artifact = tmp_path / "frame.npy"
    artifact.write_bytes(b"\x03" * 16)
    key = cache.cache_key(inputs=_inputs(tmp_path), knobs={"k": 2})
    store.store(key, [artifact])
    hit = store.lookup(key)
    linked = cache.Cache.materialise(hit, tmp_path / "linked", link=store.link)[0]
    copied = cache.Cache.materialise(hit, tmp_path / "copied")[0]
    source = hit.root / "frame.npy"
    assert linked.stat().st_ino == source.stat().st_ino and linked.read_bytes() == b"\x03" * 16
    assert copied.stat().st_ino != source.stat().st_ino
    assert cache.Cache.materialise(hit, tmp_path / "linked", link=True)[0].stat().st_ino == source.stat().st_ino


def test_corrupt_entry_is_a_miss_with_a_reason(tmp_path: Path, capsys) -> None:
    store = cache.Cache(tmp_path / "cache")
    artifact = tmp_path / "frame.npy"
    artifact.write_bytes(b"\x01" * 8)
    key = cache.cache_key(inputs=_inputs(tmp_path))
    entry = store.store(key, [artifact])
    (entry.root / "frame.npy").write_bytes(b"\x02" * 8)
    assert store.lookup(key) is None
    assert "artifact_changed" in capsys.readouterr().out


def test_disabled_and_refresh_report_their_reason(tmp_path: Path, capsys) -> None:
    assert cache.Cache(tmp_path / "c", enabled=False).lookup("0" * 64) is None
    assert "disabled" in capsys.readouterr().out
    assert cache.Cache(tmp_path / "c2", refresh=True).lookup("0" * 64) is None
    assert "refresh_requested" in capsys.readouterr().out
