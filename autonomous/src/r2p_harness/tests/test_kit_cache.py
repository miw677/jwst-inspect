"""We check the per-worker Kit cache slots with real abstract sockets and real directories."""

from __future__ import annotations

import pytest

from r2p_harness import base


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


def test_all_slots_held_refuses_by_name(cache_root, monkeypatch):
    monkeypatch.setenv("R2P_KIT_CACHE_SLOTS", "1")
    with base.kit_cache_slot("worker=0/2"):
        with pytest.raises(RuntimeError, match="slots under"):
            with base.kit_cache_slot("worker=1/2"):
                pass
