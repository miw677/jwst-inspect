"""Digest checks of stage-card runs read from an attempt and from a sealed record whose seal rewrote private paths."""

import csv
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dtlib import stage_cards as sc  # noqa: E402


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sealed_record(tmp_path: Path, original: bytes, sealed: bytes) -> Path:
    attempt = tmp_path / "record/attempt"
    (attempt / "outputs").mkdir(parents=True)
    (attempt / "outputs/run_summary.json").write_bytes(sealed)
    with (tmp_path / "record/manifest.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["path", "type", "bytes", "sha256", "target", "source_sha256"])
        writer.writerow(["attempt/outputs/run_summary.json", "file", len(sealed), digest(sealed), "", digest(original)])
    return attempt


def test_an_unsealed_attempt_matches_its_file(tmp_path):
    (tmp_path / "a.json").write_bytes(b"{}")
    (row,) = sc.verify_digests(tmp_path, {"a.json": digest(b"{}")})
    assert row["match"] and row["via"] == "file"


def test_a_sealed_file_the_seal_rewrote_matches_through_its_source_digest(tmp_path):
    original, sealed = b'{"root": "/private/folder"}', b'{"root": "/records/runs/x"}'
    attempt = sealed_record(tmp_path, original, sealed)
    (row,) = sc.verify_digests(attempt, {"outputs/run_summary.json": digest(original)})
    assert row["match"] and row["via"] == "seal_manifest"


def test_a_sealed_file_changed_after_sealing_does_not_match(tmp_path):
    original, sealed = b'{"root": "/private/folder"}', b'{"root": "/records/runs/x"}'
    attempt = sealed_record(tmp_path, original, sealed)
    (attempt / "outputs/run_summary.json").write_bytes(b'{"root": "/records/runs/y"}')
    (row,) = sc.verify_digests(attempt, {"outputs/run_summary.json": digest(original)})
    assert not row["match"] and row["via"] == "file"


def test_a_digest_the_seal_never_saw_does_not_match(tmp_path):
    attempt = sealed_record(tmp_path, b"a", b"b")
    (row,) = sc.verify_digests(attempt, {"outputs/run_summary.json": digest(b"c")})
    assert not row["match"]
