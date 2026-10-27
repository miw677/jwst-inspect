"""We check the per-worker Kit cache slots with real abstract sockets and real directories."""

from __future__ import annotations

import pytest

from r2p_harness import arms, base


@pytest.fixture(autouse=True)
def clean_cache_knobs(monkeypatch):
    """We clear the worker and Kit cache knobs so a member's shell cannot change which slots a test sees."""
    for name in ("R2P_ARM_WORKERS", "R2P_KIT_CACHE_ISOLATION", "R2P_KIT_CACHE_ROOT", "R2P_KIT_CACHE_SLOTS"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def cache_root(tmp_path, monkeypatch):
    """We point the slot root at a fresh directory so the test never touches a member's warm caches."""
    monkeypatch.setenv("R2P_KIT_CACHE_ROOT", str(tmp_path))
    return tmp_path


def test_concurrent_workers_get_distinct_slots(cache_root):
    with base.kit_cache_slot("worker=0/2") as first, base.kit_cache_slot("worker=1/2") as second:
        assert first != second
        assert first.parent == cache_root and second.parent == cache_root
        assert first.name.startswith(base.KIT_CACHE_SLOT_PREFIX) and second.name.startswith(base.KIT_CACHE_SLOT_PREFIX)
        assert first.is_dir() and second.is_dir()


def test_a_released_slot_is_reused(cache_root):
    with base.kit_cache_slot("worker=0/2") as first:
        held = first
    with base.kit_cache_slot("worker=1/2") as again:
        assert again == held


def test_slots_under_another_root_are_held_apart(cache_root, monkeypatch):
    # a held slot 0 under one root leaves slot 0 under another root free, so tests on a private root never take a live run's slot
    with base.kit_cache_slot("worker=0/2") as first:
        other = cache_root / "other_root"
        monkeypatch.setenv("R2P_KIT_CACHE_ROOT", str(other))
        with base.kit_cache_slot("worker=1/2") as second:
            assert first.name == second.name == f"{base.KIT_CACHE_SLOT_PREFIX}0" and second.parent == other


def test_fewer_slots_than_workers_is_refused_before_any_launch(cache_root, monkeypatch):
    # plan, run and doctor refuse concurrent isolated workers the slot count cannot seat, and let them through with isolation off or a single worker
    monkeypatch.setenv("R2P_KIT_CACHE_SLOTS", "1")
    with pytest.raises(ValueError, match="R2P_KIT_CACHE_SLOTS=1"):
        arms.check_kit_cache_slots(2)
    assert arms.check_kit_cache_slots(1)["slots"] is None
    monkeypatch.setenv("R2P_KIT_CACHE_ISOLATION", "0")
    assert arms.check_kit_cache_slots(2)["kit_cache_isolation"] is False


def test_a_relative_cache_root_is_refused(monkeypatch):
    # the harness would create the slot from its own working directory while the launcher resolves KIT_PORTABLE_ROOT from the base root
    monkeypatch.setenv("R2P_KIT_CACHE_ROOT", "kitcache")
    with pytest.raises(ValueError, match="relative path"):
        base.kit_cache_root()


def test_all_slots_held_refuses_by_name(cache_root, monkeypatch):
    monkeypatch.setenv("R2P_KIT_CACHE_SLOTS", "1")
    with base.kit_cache_slot("worker=0/2"):
        with pytest.raises(RuntimeError, match="slots under"):
            with base.kit_cache_slot("worker=1/2"):
                pass


def test_the_cache_root_refuses_the_shared_tree_and_records_trees(monkeypatch, tmp_path):
    # the slots and Kit's caches are written under the root, so it passes the same check as every other writer: the shared tree and any records tree are refused, a private directory is accepted
    monkeypatch.setenv("R2P_KIT_CACHE_ROOT", "/data/shared/anyone/kit")
    with pytest.raises(ValueError, match="R2P_KIT_CACHE_ROOT refuses"):
        base.kit_cache_root()
    monkeypatch.setenv("R2P_KIT_CACHE_ROOT", str(tmp_path / "records" / "slots"))
    with pytest.raises(ValueError, match="records tree"):
        base.kit_cache_root()
    monkeypatch.setenv("R2P_KIT_CACHE_ROOT", str(tmp_path / "slots"))
    assert base.kit_cache_root() == tmp_path / "slots"
