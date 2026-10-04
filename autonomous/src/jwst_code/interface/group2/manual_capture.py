"""Permanent one-shot RT/PT photos and their image-linked flight state, outside automatic retention."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import secrets
import shutil
import tempfile

from autonomous.evaluation.artifact_io import atomic_json
from interface.group2.group2_storage import (
    CSV_COLUMNS, RGB_FIELDS, append_flight_row, flight_data_row, initialize_flight_csv, validate_storage_path,
)


MANUAL_COLUMNS = ("capture_id", "captured_at", *CSV_COLUMNS)


class ManualCaptureStorage:
    """Publish complete photos atomically; the flight worker is the sole writer for its run directory."""

    def __init__(self, root):
        self.root = Path(root).expanduser().absolute()
        validate_storage_path(self.root.parent, self.root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.pending = None

    def prepare_frame(self):
        """Use a private staging directory so failed renders never appear as saved photos."""
        self.close()
        self.pending = Path(tempfile.mkdtemp(prefix=".pending_", dir=self.root))
        return self.pending

    def commit_pair(self, record, *, realtime_rgb, pathtraced_rgb):
        """Save both images and verified state, then append one CSV row and publish the latest pointer."""
        row = flight_data_row(record)
        sources = {"realtime_rgb": Path(realtime_rgb), "pathtraced_rgb": Path(pathtraced_rgb)}
        for source in sources.values():
            source = validate_storage_path(self.root, source)
            if (self.pending is None or not source.is_relative_to(self.pending)
                    or not source.is_file() or not source.stat().st_size):
                raise ValueError("Manual photo requires a complete RT/PT pair in its staging directory")
        captured_at = datetime.fromisoformat(record["captured_at"])
        if captured_at.utcoffset() is None:
            raise ValueError("Photo capture wall time must include its timezone")
        prefix = captured_at.strftime("%Y%m%d_%H%M%S_")
        # Exclusive reservation prevents overwrites, including two photos within the same second.
        suffixes = list(range(100))
        secrets.SystemRandom().shuffle(suffixes)
        for suffix in suffixes:
            folder = self.root / f"{prefix}{suffix:02d}"
            try:
                folder.mkdir()
                break
            except FileExistsError:
                continue
        else:
            raise RuntimeError("All 100 photo IDs for this second are used; take another photo next second")
        try:
            photo = dict(record, capture_id=folder.name, capture_kind="manual")
            for key, filename in RGB_FIELDS.items():
                photo[key] = str(folder / filename)
                shutil.copyfile(sources[key], self.pending / filename)
            photo["realtime"] = {**photo["realtime"], "rgb": f"{folder.name}/rgb_rt.png"}
            photo["pathtraced"] = {**photo["pathtraced"], "rgb": f"{folder.name}/rgb_pt.png"}
            # The final metadata is the completion marker; readers never use an empty reservation.
            atomic_json(self.pending / "metadata.json", photo)
            for filename in (*RGB_FIELDS.values(), "metadata.json"):
                (self.pending / filename).replace(folder / filename)
            row[2:4] = [f"{folder.name}/rgb_rt.png", f"{folder.name}/rgb_pt.png"]
            for key in ("realtime", "pathtraced"):
                row[CSV_COLUMNS.index(key)] = json.dumps(photo[key], separators=(",", ":"))
            csv_path = self.root / "flight_data.csv"
            validate_storage_path(self.root, csv_path)
            if not csv_path.exists():
                initialize_flight_csv(self.root, columns=MANUAL_COLUMNS)
            append_flight_row(self.root, [folder.name, photo["captured_at"], *row])
            atomic_json(self.root / "latest.json", photo)
            return photo
        except BaseException:
            # Keep completed evidence even when its CSV/pointer write fails; remove only an empty reservation.
            if not any(folder.iterdir()):
                folder.rmdir()
            raise
        finally:
            self.close()

    def close(self):
        """Remove only this writer's temporary render files; permanent photos are never evicted."""
        if self.pending is not None:
            validate_storage_path(self.root, self.pending)
            shutil.rmtree(self.pending)
            self.pending = None
