"""The weekly share zip carries the whole week: every same-day revision, its asset folders, the documents, and each listed video with its companions and proof set."""

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("pack_weekly_status", ROOT / "tools/pack_weekly_status.py")
pack_weekly_status = importlib.util.module_from_spec(SPEC)
sys.modules["pack_weekly_status"] = pack_weekly_status
SPEC.loader.exec_module(pack_weekly_status)


def week(tmp_path: Path, video_present: bool = True) -> tuple[Path, Path]:
    """A two-revision report week with one figure, one document and one listed video."""
    reports, package = tmp_path / "reports", tmp_path / "package"
    for stem in ("2099-01-01_group1_weekly_status", "2099-01-01_r2_group1_weekly_status"):
        (reports / f"{stem}.md").parent.mkdir(parents=True, exist_ok=True)
        (reports / f"{stem}.md").write_text(f"# {stem}\n", encoding="utf-8")
        (reports / f"{stem}.pdf").write_bytes(b"%PDF-1.7 " + stem.encode())
    (reports / "2099-01-08_group1_weekly_status.md").write_text("# next week\n", encoding="utf-8")
    (reports / "assets/2099-01-01").mkdir(parents=True)
    (reports / "assets/2099-01-01/f01.png").write_bytes(b"\x89PNG figure")
    film = tmp_path / "run/film"
    film.mkdir(parents=True)
    if video_present:
        (film / "lane_film.mp4").write_bytes(b"\x00\x00\x00 ftyp film")
    (film / "lane_film.sidecar.json").write_text("{}", encoding="utf-8")
    proof = package / "docs/notebooks/lane_film_v1_full_000000"
    proof.mkdir(parents=True)
    (proof / "lane_film_v1.pdf").write_bytes(b"%PDF proof")
    (proof / "manifest.json").write_text("{}", encoding="utf-8")
    (proof / "lane_film_v1.ipynb").write_text("{}", encoding="utf-8")
    (package / "docs/reports").mkdir(parents=True)
    (package / "docs/reports/open_items.md").write_text("# open items\n", encoding="utf-8")
    items = {"report_stem": "2099-01-01_r2_group1_weekly_status", "report_date": "2099-01-01", "videos": [{"id": "lane_film", "path": str(film / "lane_film.mp4"), "companions": ["lane_film.sidecar.json"], "proof_set": "docs/notebooks/lane_film_v1_full_000000"}]}
    (reports / "assets/2099-01-01_r2").mkdir(parents=True)
    (reports / "assets/2099-01-01_r2/items.yaml").write_text(yaml.safe_dump(items), encoding="utf-8")
    return reports, package


def test_the_zip_carries_every_revision_asset_document_and_video(tmp_path, monkeypatch):
    """Both revisions, both asset folders, the document and the video with companion and proof set land in one zip with a manifest; the next week does not."""
    monkeypatch.setenv("DT_REPORT_VIDEO_ROOTS", str(tmp_path / "run"))
    reports, package = week(tmp_path)
    out = pack_weekly_status.pack("2099-01-01_r2", tmp_path / "out", reports, package)
    assert out == tmp_path / "out/weekly_status_2099-01-01_r2/2099-01-01_r2_group1_weekly_status.zip"
    with zipfile.ZipFile(out) as archive:
        names = {n.split("/", 1)[1] for n in archive.namelist()}
        manifest = json.loads(archive.read("2099-01-01_r2_group1_weekly_status/MANIFEST.json"))
    assert {"2099-01-01_group1_weekly_status.pdf", "2099-01-01_r2_group1_weekly_status.md", "assets/2099-01-01/f01.png", "assets/2099-01-01_r2/items.yaml", "docs/open_items.md"} <= names
    assert {"videos/lane_film/lane_film.mp4", "videos/lane_film/lane_film.sidecar.json", "videos/lane_film/lane_film_v1_full_000000/lane_film_v1.pdf", "videos/lane_film/lane_film_v1_full_000000/manifest.json"} <= names
    assert "videos/lane_film/lane_film_v1_full_000000/lane_film_v1.ipynb" not in names
    assert not any(n.startswith("2099-01-08") for n in names)
    roles = {row["path"]: row["role"] for row in manifest["files"]}
    assert roles["2099-01-01_r2_group1_weekly_status.md"] == "report" and roles["2099-01-01_group1_weekly_status.md"] == "earlier_revision"
    assert (out.parent / f"{out.name}.sha256").read_text().split()[0] == pack_weekly_status.digest(out)


def test_a_listed_video_that_is_missing_stops_the_pack(tmp_path, monkeypatch):
    """A week whose items list a video that is not on disk refuses to pack rather than ship without it."""
    monkeypatch.setenv("DT_REPORT_VIDEO_ROOTS", str(tmp_path / "run"))
    reports, package = week(tmp_path, video_present=False)
    with pytest.raises(FileNotFoundError, match="video lane_film"):
        pack_weekly_status.pack("2099-01-01_r2", tmp_path / "out", reports, package)


def test_a_video_outside_published_and_sealed_roots_stops_the_pack(tmp_path, monkeypatch):
    """A video from a private run is refused, so the shared package never names a private path."""
    monkeypatch.setenv("DT_REPORT_VIDEO_ROOTS", str(tmp_path / "sealed"))
    reports, package = week(tmp_path)
    with pytest.raises(ValueError, match="not published or sealed"):
        pack_weekly_status.pack("2099-01-01_r2", tmp_path / "out", reports, package)


def test_the_manifest_names_package_files_relatively_and_a_reproduction_record_rides_beside_the_zip(tmp_path, monkeypatch):
    """Package files are recorded by package-relative path, the sealed video by its record path, and REPRODUCE.json splits published and sealed-record inputs."""
    monkeypatch.setenv("DT_REPORT_VIDEO_ROOTS", str(tmp_path / "run"))
    monkeypatch.setenv("DT_REPORT_PUBLISHED_INPUT_ROOTS", str(tmp_path / "shared"))
    monkeypatch.delenv("SLURM_JOB_ID", raising=False)
    reports, package = week(tmp_path)
    out = pack_weekly_status.pack("2099-01-01_r2", tmp_path / "out", reports, package)
    with zipfile.ZipFile(out) as archive:
        sources = {row["path"]: row["source"] for row in json.loads(archive.read("2099-01-01_r2_group1_weekly_status/MANIFEST.json"))["files"]}
    assert sources["docs/open_items.md"] == "docs/reports/open_items.md"
    assert sources["2099-01-01_r2_group1_weekly_status.md"] == "docs/reports/weekly_status/2099-01-01_r2_group1_weekly_status.md"
    assert sources["videos/lane_film/lane_film.mp4"] == str(tmp_path / "run/film/lane_film.mp4")
    reproduce = json.loads((out.parent / "REPRODUCE.json").read_text())
    assert reproduce["schema"] == "jwst-asset-reproduce-v1" and reproduce["inputs"] == []
    assert {r["path"] for r in reproduce["record_inputs"]} == {str(tmp_path / "run/film/lane_film.mp4"), str(tmp_path / "run/film/lane_film.sidecar.json")}
    assert reproduce["run_record"].startswith("git:") and "tools/pack_weekly_status.py 2099-01-01_r2" in reproduce["entry_point"]


def test_text_members_name_private_folders_by_tokens_and_keep_the_source_digest(tmp_path, monkeypatch):
    """A document citing a scratch run and a home folder is carried with the account-neutral tokens; its original digest stays in the manifest."""
    monkeypatch.setenv("DT_REPORT_VIDEO_ROOTS", str(tmp_path / "run"))
    reports, package = week(tmp_path)
    doc = package / "docs/reports/open_items.md"
    doc.write_text("evidence /data/scratch/someone/logs/run.log and /home/someone/Desktop/sheet.png\n", encoding="utf-8")
    out = pack_weekly_status.pack("2099-01-01_r2", tmp_path / "out", reports, package)
    with zipfile.ZipFile(out) as archive:
        carried = archive.read("2099-01-01_r2_group1_weekly_status/docs/open_items.md").decode()
        rows = {r["path"]: r for r in json.loads(archive.read("2099-01-01_r2_group1_weekly_status/MANIFEST.json"))["files"]}
    assert carried == "evidence ${DT_PRIVATE_SCRATCH}/logs/run.log and ${HOME}/Desktop/sheet.png\n"
    row = rows["docs/open_items.md"]
    assert row["private_folders_tokenized"] == 2 and row["source_sha256"] == pack_weekly_status.digest(doc)
    assert row["sha256"] == pack_weekly_status.hashlib.sha256(carried.encode()).hexdigest()


def test_a_report_path_names_its_week():
    """The report markdown path and the week stamp name the same week."""
    assert pack_weekly_status.stamp_of("docs/reports/weekly_status/2026-09-26_r3_group1_weekly_status.md") == "2026-09-26_r3"
    assert pack_weekly_status.stamp_of("2026-09-26_r3") == "2026-09-26_r3"
