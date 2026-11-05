"""The encounter trajectory re-derives from the recorded encounter to the published bytes, and the alignment and box checks keep their arithmetic."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from dtlib import encounter_trajectory as et

PACKAGE = Path(__file__).resolve().parents[1]
# the current contract version; version 1 cites an inspector path whose bytes changed after its run of record
CONTRACT = yaml.safe_load((PACKAGE / "interface/v2/label_zone_contract_v2.yaml").read_text(encoding="utf-8"))
PUBLISHED = Path(CONTRACT["published"]["asset"]) / "trajectory" / "encounter_trajectory.manifest.json"
MANIFEST = json.loads(PUBLISHED.read_text(encoding="utf-8")) if PUBLISHED.is_file() else None
ENCOUNTER = Path(os.environ.get("DT_ENCOUNTER_INTERVALS", CONTRACT["clearance"]["trajectory"]["interval_records"]))


# os.path.isdir returns False where the account cannot search a parent; Path.is_dir raises PermissionError there
@pytest.mark.skipif(MANIFEST is None or not os.path.isdir(ENCOUNTER), reason="the published trajectory manifest or the recorded interval records are not readable from this account")  # noqa: PTH112
def test_the_recorded_encounter_re_derives_the_published_trajectory(tmp_path: Path) -> None:
    sys.path.insert(0, str(PACKAGE / "tools"))
    import encounter_trajectory_target_frame as tool

    checks = MANIFEST["checks"]
    out = tmp_path / "encounter_trajectory.csv"
    argv = ["--encounter", str(ENCOUNTER), "--branch", MANIFEST["source"]["branch"], "--release-scene", CONTRACT["target"]["scene"],
            "--inspector-scene", CONTRACT["clearance"]["inspector"]["scene"], "--inspector-body-prim", CONTRACT["clearance"]["inspector"]["body_prim"],
            "--out-csv", str(out), "--out-manifest", str(tmp_path / "encounter_trajectory.manifest.json"), "--workers", os.environ.get("SLURM_CPUS_PER_TASK", "4"),
            "--backend", tool.backend_family(MANIFEST["backend"])]
    assert tool.main(argv) == 0
    derived = json.loads((tmp_path / "encounter_trajectory.manifest.json").read_text(encoding="utf-8"))
    assert tool.backend_family(derived["backend"]) == tool.backend_family(MANIFEST["backend"])
    assert derived["trajectory"]["sha256"] == MANIFEST["trajectory"]["sha256"]
    assert derived["trajectory"]["rows"] == MANIFEST["trajectory"]["rows"]
    assert derived["source"]["interval_sha256"] == MANIFEST["source"]["interval_sha256"]
    assert derived["checks"]["target_frame"]["residual_m"] <= checks["target_frame"]["tolerance_m"]
    assert derived["checks"]["solver_clearance"]["residual_m"] <= checks["solver_clearance"]["tolerance_m"]
    inspector = derived["checks"]["inspector_frame"]
    assert inspector["inside"] and (inspector["meshes"], inspector["shapes"]) == (checks["inspector_frame"]["meshes"], checks["inspector_frame"]["shapes"])


def test_an_improper_alignment_is_refused() -> None:
    bad = np.eye(4)
    bad[0, 0] = -1.0
    with pytest.raises(ValueError, match="proper orthonormal"):
        et.body_origin_in_release_frame({"relative_com_m": np.zeros((1, 3)), "inspector_to_inertial": np.eye(3)[None], "inspector_com_body_m": np.zeros((1, 3)), "target_to_inertial": np.eye(3)[None]}, bad)


def test_the_backend_is_pinned_and_refused_when_it_cannot_run() -> None:
    sys.path.insert(0, str(PACKAGE / "tools"))
    import encounter_trajectory_target_frame as tool

    xp, label = tool.device("numpy")
    assert xp is np and tool.backend_family(label) == "numpy"
    assert tool.backend_family("numpy (no device in this session: CUDARuntimeError)") == "numpy"
    assert tool.backend_family("cupy 13.6.0 on NVIDIA RTX PRO 6000") == "cupy"
    with pytest.raises(ValueError, match="neither numpy nor cupy"):
        tool.backend_family("torch 2.8")
    with pytest.raises(SystemExit, match="not one of"):
        tool.device("torch")


def test_box_containment_allows_the_tolerance_only() -> None:
    outer = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]])
    assert et.contained(np.array([[-1.0, -0.5, -0.5], [1.0, 0.5, 0.5]]), outer, 1e-9)
    assert not et.contained(np.array([[-1.1, -0.5, -0.5], [1.0, 0.5, 0.5]]), outer, 1e-9)
