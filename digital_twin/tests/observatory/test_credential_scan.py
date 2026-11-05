"""The privacy audit refuses a file that carries a credential-shaped token and never reports the token itself; a numeric array's sample bytes are not text and are not read for tokens."""

from pathlib import Path

import numpy as np

from observatory.publication import CREDENTIAL_PATTERN, scan_credentials, scan_file

TOKEN = b"hf_" + b"A1b2C3d4" * 5


def test_token_is_found_across_a_chunk_boundary_and_reported_by_offset(tmp_path: Path) -> None:
    capture = tmp_path / "validation_set_profile.nsys-rep"
    capture.write_bytes(b"\x00" * 1000 + b"HUGGING_FACE_HUB_TOKEN=" + TOKEN + b"\x00" * 1000)
    offset = 1000 + len(b"HUGGING_FACE_HUB_TOKEN=")
    assert scan_credentials(capture, chunk=offset + 7) == [offset]
    _, rows = scan_file(capture, accounts=set(), limit=5, chunk=64, pdftotext="pdftotext")
    assert rows == [("credential", f"credential-shaped token at byte {offset}")]
    assert all(TOKEN.decode() not in sample for _, sample in rows)


def test_credential_rows_survive_the_sample_limit(tmp_path: Path) -> None:
    log = tmp_path / "step.log"
    log.write_bytes(b"/home/someone/a /home/someone/b /home/someone/c " + TOKEN)
    _, rows = scan_file(log, accounts={"someone"}, limit=2, chunk=1 << 20, pdftotext="pdftotext")
    assert rows[0][0] == "credential" and len(rows) == 2


def test_a_clean_file_has_no_credential_rows(tmp_path: Path) -> None:
    table = tmp_path / "osrt_sum.csv"
    table.write_text("name,calls\nread,12\n")
    assert scan_credentials(table, chunk=8) == []


def test_an_8_bit_frame_whose_pixels_spell_a_token_shape_is_not_a_credential(tmp_path: Path) -> None:
    pixels = np.frombuffer(b"\x00" * 30 + TOKEN + b"\x00" * 23, dtype=np.uint8).reshape(4, 8, 3)
    frame = tmp_path / "StarboardTelephoto_f02.npy"
    np.save(frame, pixels)
    assert CREDENTIAL_PATTERN.search(frame.read_bytes())
    assert scan_credentials(frame, chunk=16) == []
    assert scan_file(frame, accounts=set(), limit=5, chunk=16, pdftotext="pdftotext")[1] == []


def test_an_array_that_can_hold_text_is_still_read_to_its_end(tmp_path: Path) -> None:
    names = tmp_path / "env_names.npy"
    np.save(names, np.array([TOKEN.decode()], dtype="S"))
    labels = tmp_path / "labels.npy"
    np.save(labels, np.array([{"token": TOKEN.decode()}], dtype=object), allow_pickle=True)
    assert len(scan_credentials(names, chunk=16)) == 1
    assert len(scan_credentials(labels, chunk=16)) == 1


def test_a_file_named_npy_that_is_not_an_array_is_read_to_its_end(tmp_path: Path) -> None:
    notes = tmp_path / "notes.npy"
    notes.write_bytes(b"HF_TOKEN=" + TOKEN)
    assert scan_credentials(notes, chunk=8) == [len(b"HF_TOKEN=")]
