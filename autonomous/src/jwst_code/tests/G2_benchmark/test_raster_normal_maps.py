"""g3-raster-v1 normal maps on the CPU: mesh tangent frames, the tangent-space perturbation, mip chains, main()'s
normal-map choice and the sbatch NORMAL_MAPS logic (bash -n and a dry run with stand-ins for Slurm and Python)."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest

from G2_benchmark.capture import material_stage
from G2_benchmark.capture.source_index import file_sha256
from G2_benchmark.raster import nvdiffrast_capture as arm


PACKAGE = Path(arm.__file__).resolve().parents[2]
SBATCH = PACKAGE / "G2_benchmark" / "sbatch"


# ========================================================================================================
# TANGENT FRAMES FROM THE MESH ST
# ========================================================================================================
def _quad(uv_of, rotation=np.eye(3), shift=(0.0, 0.0, 0.0)):
    """Two triangles of the unit square in z = 0 (moved by a row-vector rotation and a shift), +z normals, sharing
    corners 0 and 2, with st given by uv_of(x, y); returns positions, normals, uvs and shared-vertex ids."""
    square = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], dtype=np.float64)
    corners = np.array([[0, 1, 2], [0, 2, 3]])
    positions = (square @ rotation + np.asarray(shift))[corners]
    normals = np.broadcast_to(np.array([0.0, 0.0, 1.0]) @ rotation, positions.shape)
    uvs = np.array([uv_of(x, y) for x, y, _ in square])[corners]
    return positions, normals, uvs, corners


@pytest.mark.parametrize("uv_of, tangent, handedness", [
    (lambda x, y: (x, y), (1, 0, 0), 1.0),               # u along +x, v along +y
    (lambda x, y: (2.0 * x + 3.0, 0.5 * y - 7.0), (1, 0, 0), 1.0),   # tiled and offset: same directions
    (lambda x, y: (y, -x), (0, 1, 0), 1.0),              # UVs rotated by 90 degrees
    (lambda x, y: (-x, y), (-1, 0, 0), -1.0),            # mirrored in u
    (lambda x, y: (x, -y), (1, 0, 0), -1.0),             # mirrored in v
])
def test_corner_tangents_follow_dp_du_and_flag_mirrored_charts(uv_of, tangent, handedness):
    frames = arm.corner_tangents(*_quad(uv_of))
    assert frames.shape == (2, 3, 4) and frames.dtype == np.float32
    assert np.allclose(frames[..., :3], tangent, atol=1e-6)
    assert np.all(frames[..., 3] == handedness)


def test_corner_tangents_are_world_space_and_orthogonal_to_each_corner_normal():
    angle = math.radians(35.0)
    rotation = np.array([[math.cos(angle), math.sin(angle), 0], [-math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
    tilt = np.array([[1, 0, 0], [0, math.cos(0.4), math.sin(0.4)], [0, -math.sin(0.4), math.cos(0.4)]])
    positions, normals, uvs, corners = _quad(lambda x, y: (x, y), rotation @ tilt, (5.0, -2.0, 1.0))
    frames = arm.corner_tangents(positions, normals, uvs, corners)
    assert np.allclose(frames[..., :3], np.array([1.0, 0.0, 0.0]) @ rotation @ tilt, atol=1e-6)
    # A smooth normal that leans off the face: the tangent is made orthogonal to it, still along +u.
    leaning = np.array([0.3, 0.0, 1.0]) / math.hypot(0.3, 1.0)
    square = _quad(lambda x, y: (x, y))
    frames = arm.corner_tangents(square[0], np.broadcast_to(leaning, square[0].shape), square[2], square[3])
    assert np.allclose((frames[..., :3] * leaning).sum(-1), 0.0, atol=1e-6)
    assert np.allclose(frames[0, 0, :3], np.array([1.0, 0.0, -0.3]) / math.hypot(0.3, 1.0), atol=1e-6)


def _unit(vector):
    vector = np.asarray(vector, dtype=np.float64)
    return vector / np.linalg.norm(vector)


def test_shared_vertices_average_their_faces_and_seams_mirrors_and_degenerate_uvs_stay_apart():
    # A 45-degree fold about the y axis with one UV chart running over it and smooth normals on the hinge.
    c = s = math.sqrt(0.5)
    positions = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 0, 0], [0, 1, 0], [-c, 0, s]]], dtype=np.float64)
    uvs = np.array([[[0, 0], [1, 0], [0, 1]], [[0, 0], [0, 1], [-1, 0]]], dtype=np.float64)
    hinge, raised = _unit([s, 0, 1 + c]), np.array([s, 0, c])
    normals = np.array([[hinge, [0, 0, 1], hinge], [hinge, hinge, raised]])
    frames = arm.corner_tangents(positions, normals, uvs, np.array([[0, 1, 2], [0, 2, 3]]))
    # the hinge corners sum both faces' dP/du (+x and (c, 0, -s), equal areas): their bisector
    bisector = _unit([1 + c, 0, -s])
    for face, corner in ((0, 0), (0, 2), (1, 0), (1, 1)):
        assert np.allclose(frames[face, corner, :3], bisector, atol=1e-6)
    assert np.allclose(frames[0, 1, :3], [1, 0, 0], atol=1e-6) and np.allclose(frames[1, 2, :3], [c, 0, -s], atol=1e-6)
    assert np.all(frames[..., 3] == 1.0)
    # A UV seam on the hinge (its corners split per face) keeps each face's own dP/du.
    seam = arm.corner_tangents(positions, normals, uvs, np.array([[0, 1, 2], [4, 5, 3]]))
    assert np.allclose(seam[0, 0, :3], _unit(np.array([1, 0, 0]) - hinge * hinge[0]), atol=1e-6)
    # A mirrored face on the same vertices is a chart of its own: the two never cancel.
    flat = positions[:1].repeat(2, axis=0)
    mirrored = np.array([uvs[0], uvs[0] * [-1, 1]])
    pair = arm.corner_tangents(flat, np.broadcast_to([0.0, 0.0, 1.0], flat.shape), mirrored, np.array([[0, 1, 2]] * 2))
    assert np.allclose(pair[0, :, :3], [1, 0, 0], atol=1e-6) and np.all(pair[0, :, 3] == 1.0)
    assert np.allclose(pair[1, :, :3], [-1, 0, 0], atol=1e-6) and np.all(pair[1, :, 3] == -1.0)
    # Degenerate UVs (every corner at one st) give no frame: (0, 0, 0, 0) leaves the normal unperturbed.
    none = arm.corner_tangents(positions[:1], normals[:1], np.zeros((1, 3, 2)), np.array([[0, 1, 2]]))
    assert np.all(none == 0.0)


def _uv_mesh_stage(path, *, mirrored):
    """A stage with one quad mesh (st faceVarying, indexed) under a rotated, translated Xform."""
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    xform = UsdGeom.Xform.Define(stage, "/World")
    xform.AddTranslateOp().Set(Gf.Vec3d(10.0, 0.0, 0.0))
    xform.AddRotateZOp().Set(90.0)
    mesh = UsdGeom.Mesh.Define(stage, "/World/Panel")
    mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
    mesh.CreateFaceVertexCountsAttr([4])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
    st = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    st.Set(Vt.Vec2fArray([(1, 0), (0, 0), (0, 1), (1, 1)] if mirrored else [(0, 0), (1, 0), (1, 1), (0, 1)]))
    st.SetIndices(Vt.IntArray([0, 1, 2, 3]))
    bare = UsdGeom.Mesh.Define(stage, "/World/Bare")
    bare.CreatePointsAttr([(0, 0, 2), (1, 0, 2), (0, 1, 2)])
    bare.CreateFaceVertexCountsAttr([3])
    bare.CreateFaceVertexIndicesAttr([0, 1, 2])
    stage.Save()
    return path


@pytest.mark.parametrize("mirrored, tangent, handedness", [(False, (0, 1, 0), 1.0), (True, (0, -1, 0), -1.0)])
def test_extract_carries_world_tangents_per_triangle_corner(tmp_path, mirrored, tangent, handedness):
    pytest.importorskip("pxr")
    stage = _uv_mesh_stage(tmp_path / "panel.usda", mirrored=mirrored)
    scene = arm.extract(stage, tangents=True)
    assert scene["tangents"].shape == (3, 3, 4) and scene["tangents"].dtype == np.float32
    # the mesh's +x (dP/du, or -x when mirrored) turns to world +y under the 90-degree rotation
    assert np.allclose(scene["tangents"][:2, :, :3], tangent, atol=1e-6)
    assert np.all(scene["tangents"][:2, :, 3] == handedness)
    # a mesh without st has no frame
    assert np.all(scene["tangents"][2] == 0.0) and scene["has_uv"].tolist() == [1.0, 1.0, 0.0]
    # Without normal maps the frames are neither searched nor returned; everything else is the same.
    plain = arm.extract(stage)
    assert plain["tangents"] is None
    for key in ("positions", "normals", "uvs", "has_uv", "material_ids"):
        assert np.array_equal(plain[key], scene[key])


# ========================================================================================================
# TANGENT-SPACE PERTURBATION AND THE MDL DECODE
# ========================================================================================================
DECODE = material_stage.tangent_normal_decode("omnisurface", 1.0)


def _perturb(texel, *, tangent=(1.0, 0.0, 0.0), handedness=1.0, normal=(0.0, 0.0, 1.0), decode=DECODE):
    torch = pytest.importorskip("torch")
    n = torch.tensor([normal], dtype=torch.float32)
    return arm.perturb_normal(n, torch.tensor([tangent], dtype=torch.float32), torch.tensor([handedness]),
                              torch.tensor([texel], dtype=torch.float32), *decode)[0].tolist()


def _degrees(a, b):
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(a, b) / np.linalg.norm(a) / np.linalg.norm(b))))))


def test_a_flat_texel_leaves_the_normal_unchanged():
    assert _perturb([0.5, 0.5, 1.0]) == pytest.approx([0.0, 0.0, 1.0], abs=1e-7)
    # a tangent that leans into the normal and a zero tangent change nothing either
    assert _perturb([0.5, 0.5, 1.0], tangent=(1.0, 0.0, 0.7)) == pytest.approx([0.0, 0.0, 1.0], abs=1e-7)
    assert _perturb([0.9, 0.2, 0.6], tangent=(0.0, 0.0, 0.0)) == pytest.approx([0.0, 0.0, 1.0], abs=1e-7)


@pytest.mark.parametrize("degrees", [5.0, 20.0, 40.0])
def test_a_tilted_texel_tilts_the_normal_by_its_angle_toward_the_tangent(degrees):
    tilt = math.radians(degrees)
    toward_u = _perturb([0.5 + 0.5 * math.sin(tilt), 0.5, 0.5 + 0.5 * math.cos(tilt)])
    assert _degrees(toward_u, [0, 0, 1]) == pytest.approx(degrees, abs=1e-4) and toward_u[0] > 0
    assert toward_u[1] == pytest.approx(0.0, abs=1e-7)
    # green reads toward -v: a high green tilts away from the bitangent normal x tangent (+y here) ...
    green = [0.5, 0.5 + 0.5 * math.sin(tilt), 0.5 + 0.5 * math.cos(tilt)]
    away = _perturb(green)
    assert _degrees(away, [0, 0, 1]) == pytest.approx(degrees, abs=1e-4) and away[1] < 0
    # ... and on a mirrored chart the bitangent turns round, so the same texel tilts toward +y
    assert _perturb(green, handedness=-1.0)[1] == pytest.approx(-away[1], abs=1e-7)
    # a rotated tangent frame carries the tilt with it
    rotated = _perturb([0.5 + 0.5 * math.sin(tilt), 0.5, 0.5 + 0.5 * math.cos(tilt)], tangent=(0.0, 1.0, 0.0))
    assert rotated == pytest.approx([0.0, math.sin(tilt), math.cos(tilt)], abs=1e-6)


def test_the_folded_strength_reproduces_the_mdl_normal():
    texel = [0.8, 0.3, 0.9]
    r, g, b = texel
    for model, strength, expected in (
            ("omnisurface", 0.5, (0.5 * (2 * r - 1), 0.5 * (1 - 2 * g), 0.5 * (2 * b - 1) + 0.5)),
            ("omnipbr", 0.5, (0.5 * (2 * r - 1), -0.5 * (2 * g - 1), 2 * b - 1))):
        result = _perturb(texel, decode=material_stage.tangent_normal_decode(model, strength))
        assert result == pytest.approx(list(np.asarray(expected) / np.linalg.norm(expected)), abs=1e-6)


def test_a_normal_facing_away_from_the_viewer_is_bent_just_into_view():
    torch = pytest.importorskip("torch")
    minimum = arm.MIN_MAPPED_N_DOT_V
    view = torch.tensor([[math.sin(1.4), 0.0, math.cos(1.4)]] * 4)
    angles = (math.radians(170.0), math.radians(95.0), math.radians(89.5), math.radians(60.0))
    # unit normals in the view's plane at these angles from it (the first faces almost straight away)
    normals = torch.stack([torch.tensor([math.sin(1.4 + a), 0.0, math.cos(1.4 + a)]) for a in angles]).float()
    bent = arm.visible_shading_normal(normals, view, minimum)
    n_dot_v = (normals * view).sum(-1)
    expected = minimum / torch.sqrt(1 - n_dot_v ** 2 + minimum ** 2)
    assert torch.allclose(bent.norm(dim=-1), torch.ones(4), atol=1e-6)
    assert torch.allclose((bent[:3] * view[:3]).sum(-1), expected[:3], atol=1e-6)
    assert bool(((bent[:3] * view[:3]).sum(-1) >= minimum * 0.999).all())
    # the bend stays in the plane of the normal and the view, and a visible normal is left exactly as it was
    assert torch.allclose(bent[:3, 1], torch.zeros(3), atol=1e-7) and torch.equal(bent[3], normals[3])


# ========================================================================================================
# MIP CHAINS
# ========================================================================================================
def test_mip_chain_box_filters_down_to_one_texel_by_nvdiffrast_sizes():
    torch = pytest.importorskip("torch")
    texture = torch.arange(4 * 8 * 3, dtype=torch.float32).reshape(1, 4, 8, 3)
    levels = arm.mip_chain(texture)
    assert [tuple(level.shape) for level in levels] == [(1, 2, 4, 3), (1, 1, 2, 3), (1, 1, 1, 3)]
    assert all(level.is_contiguous() and level.dtype == torch.float32 for level in levels)
    assert torch.allclose(levels[0][0, 0, 0], texture[0, :2, :2].mean(dim=(0, 1)))
    assert torch.allclose(levels[-1][0, 0, 0], texture[0].mean(dim=(0, 1)))
    # nvdiffrast's custom stack rule: level i is (max(w >> i, 1), max(h >> i, 1)) and the stack ends at 1 x 1
    for width, height in ((2048, 2048), (1024, 512), (5, 3), (1, 4)):
        sizes = [(level.shape[2], level.shape[1])
                 for level in arm.mip_chain(torch.zeros(1, height, width, 3))]
        expected, w, h = [], width, height
        while w > 1 or h > 1:
            w, h = max(w >> 1, 1), max(h >> 1, 1)
            expected.append((w, h))
        assert sizes == expected
    assert arm.mip_chain(torch.ones(1, 1, 1, 3)) == []


# ========================================================================================================
# MAIN()'S NORMAL-MAP CHOICE
# ========================================================================================================
def test_main_follows_the_material_stage_receipt_and_the_variable_only_without_one(tmp_path):
    stage = tmp_path / "material" / material_stage.STAGE_FILE
    stage.parent.mkdir()
    stage.write_bytes(b"#usda 1.0\n")
    assert arm.stage_normal_maps(stage) is False and arm.stage_normal_maps(stage, "") is False
    assert arm.stage_normal_maps(stage, "1") is True and arm.stage_normal_maps(stage, "0") is False
    for held in (True, False):
        receipt = {"schema": material_stage.SCHEMA, "private_stage_sha256": file_sha256(stage), "normal_maps": held}
        (stage.parent / material_stage.RECEIPT_FILE).write_text(json.dumps(receipt), encoding="utf-8")
        assert arm.stage_normal_maps(stage) is held and arm.stage_normal_maps(stage, str(int(held))) is held
        with pytest.raises(ValueError, match="disagrees with the material stage receipt"):
            arm.stage_normal_maps(stage, str(int(not held)))
    with pytest.raises(ValueError, match="must be 0 or 1"):
        arm.stage_normal_maps(stage, "yes")


# ========================================================================================================
# SBATCH: NORMAL_MAPS AND THE MATERIAL STAGE FOLDER
# ========================================================================================================
def _bash():
    """Git Bash or a POSIX bash; the Windows WSL launcher is not used."""
    found = shutil.which("bash")
    if not found or (os.name == "nt" and "system32" in found.lower()):
        pytest.skip("no usable bash")
    return found


@pytest.mark.parametrize("name", ["render_flight.sbatch", "fit_light_calibration.sbatch"])
def test_sbatch_scripts_parse_and_use_lf_without_account_paths(name):
    script = SBATCH / name
    assert b"\r" not in script.read_bytes()
    text = script.read_text(encoding="utf-8")
    assert not re.search(r"/home/\w", text) and not re.search(r"/data/scratch/(?![$%<])", text)
    assert not any(account in text for account in ("y" + "liu", "h" + "zhang"))
    assert 'NORMAL_MAPS="${NORMAL_MAPS:-0}"' in text and "material_nm" in text and "--normal-maps" in text
    result = subprocess.run([_bash(), "-n", str(script)], capture_output=True, text=True, timeout=60,
                            stdin=subprocess.DEVNULL)
    assert result.returncode == 0, result.stderr


STUB_PYTHON = r"""#!/usr/bin/env bash
# Stand-in for RASTER_PYTHON: '-c' snippets run in the real Python (CR dropped, as a Windows Python writes CRLF);
# module runs are logged, a material stage run writes its receipt and --list-sources names the dry source.
if [[ "$1" == "-c" ]]; then
    "${REAL_PYTHON}" "$@" | tr -d '\r'
    exit "${PIPESTATUS[0]}"
fi
echo "python $*" >> "${STUB_LOG}"
if [[ " $* " == *" G2_benchmark.capture.material_stage "* ]]; then
    out="" normal=false previous=""
    for word in "$@"; do
        [[ "${previous}" == --output ]] && out="${word}"
        [[ "${word}" == --normal-maps ]] && normal=true
        previous="${word}"
    done
    mkdir -p "${out}"
    printf '{"normal_maps": %s}\n' "${normal}" > "${out}/material_recovery.json"
elif [[ " $* " == *" --list-sources "* ]]; then
    printf 'capture_dry\t%s\n' "${DRY_SOURCE}"
fi
"""
STUB_TOOL = "#!/usr/bin/env bash\necho \"$(basename \"$0\") $*\" >> \"${STUB_LOG}\"\n"


def _shell_path(path: Path) -> str:
    """A path as the shell writes it: /c/... under Git Bash, as is elsewhere."""
    text = Path(path).as_posix()
    return f"/{text[0].lower()}{text[2:]}" if os.name == "nt" and text[1:2] == ":" else text


def _dry_run(tmp_path, name, extra):
    """Run one sbatch script with stand-ins for srun, flock and the Raster python; return the result and the log."""
    bash = _bash()
    stubs = tmp_path / "stubs"
    stubs.mkdir(exist_ok=True)
    for tool, body in (("srun", STUB_TOOL), ("flock", STUB_TOOL), ("python", STUB_PYTHON)):
        (stubs / tool).write_bytes(body.encode())
        (stubs / tool).chmod(0o755)
    source = tmp_path / "sources" / "capture_dry"
    source.mkdir(parents=True, exist_ok=True)
    (source / "manifest.json").write_text(json.dumps({"capture_run_id": "capture_dry"}), encoding="utf-8")
    log = tmp_path / "stub.log"
    log.unlink(missing_ok=True)
    root = tmp_path / "jwst_output"
    env = {**os.environ, "PATH": f"{stubs}{os.pathsep}{os.environ.get('PATH', '')}", "STUB_LOG": log.as_posix(),
           "REAL_PYTHON": Path(sys.executable).as_posix(), "SLURM_JOB_ID": "77", "SLURM_SUBMIT_DIR": PACKAGE.as_posix(),
           "RASTER_PYTHON": (stubs / "python").as_posix(), "JWST_OUTPUT_ROOT": root.as_posix(),
           "SOURCE": source.as_posix(), "DRY_SOURCE": _shell_path(source), "RUNS": source.as_posix(), **extra}
    for key in ("NORMAL_MAPS", "MATERIAL_DIR", "MATERIAL_NAME", "OUT", "INSPECTION_ROOT", "CALIBRATION", "FRAMES",
                "ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH"):
        if key not in extra:
            env.pop(key, None)
    try:
        result = subprocess.run([bash, str(SBATCH / name)], env=env, capture_output=True, text=True, timeout=120,
                                stdin=subprocess.DEVNULL, cwd=PACKAGE)
    except subprocess.TimeoutExpired:
        pytest.skip("bash dry run did not finish on this host")
    return result, log.read_text(encoding="utf-8") if log.is_file() else "", root / "G2_model_output" / "raster"


@pytest.mark.parametrize("name", ["render_flight.sbatch", "fit_light_calibration.sbatch"])
def test_normal_maps_builds_a_material_nm_stage_and_refuses_a_receipt_that_disagrees(tmp_path, name):
    result, log, raster = _dry_run(tmp_path, name, {"NORMAL_MAPS": "1"})
    if result.returncode != 0 and "srun" not in log and "material_stage" not in log:
        pytest.skip(f"the dry run could not start here: {result.stderr[-300:]}")
    assert result.returncode == 0, result.stderr
    stage_dir = raster / "capture_dry" / "material_nm"
    assert json.loads((stage_dir / material_stage.RECEIPT_FILE).read_text()) == {"normal_maps": True}
    built = [line for line in log.splitlines() if "G2_benchmark.capture.material_stage" in line]
    assert len(built) == 1 and "--normal-maps" in built[0] and stage_dir.as_posix() in built[0].replace("\\", "/")
    launched = [line for line in log.splitlines() if line.startswith("srun ")]
    assert len(launched) == 1
    if name == "render_flight.sbatch":
        assert f"{stage_dir.as_posix()}/raster_material_stage.usdc" in launched[0].replace("\\", "/")
    else:
        assert "--material-name material_nm" in launched[0] and launched[0].endswith("--normal-maps")

    # The stage now exists with normal maps: asking for none is refused before anything renders ...
    if name == "render_flight.sbatch":
        extra = {"MATERIAL_DIR": stage_dir.as_posix()}
    else:
        extra = {"MATERIAL_NAME": "material_nm"}
    result, log, _ = _dry_run(tmp_path, name, extra)
    assert result.returncode == 65 and "holds normal_maps=1, not NORMAL_MAPS=0" in result.stderr
    assert "srun" not in log and "G2_benchmark.capture.material_stage" not in log
    # ... and the default stage folder stays the plain 'material' one, built without normal maps.
    result, log, _ = _dry_run(tmp_path, name, {})
    assert result.returncode == 0, result.stderr
    assert json.loads((raster / "capture_dry" / "material" / material_stage.RECEIPT_FILE).read_text()) == {
        "normal_maps": False}
    assert "--normal-maps" not in log
    result, log, _ = _dry_run(tmp_path, name, {"NORMAL_MAPS": "yes"})
    assert result.returncode == 64 and "NORMAL_MAPS must be 0 or 1" in result.stderr and not log


def test_render_sbatch_passes_the_calibration_normal_map_opt_in_only_when_asked(tmp_path):
    name = "render_flight.sbatch"
    result, log, _ = _dry_run(tmp_path, name, {"NORMAL_MAPS": "1", "ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH": "1"})
    if result.returncode != 0 and "srun" not in log and "material_stage" not in log:
        pytest.skip(f"the dry run could not start here: {result.stderr[-300:]}")
    assert result.returncode == 0, result.stderr
    launched = [line for line in log.splitlines() if line.startswith("srun ")]
    assert len(launched) == 1 and launched[0].endswith("--allow-calibration-normal-maps-mismatch")
    result, log, _ = _dry_run(tmp_path, name, {"NORMAL_MAPS": "1"})
    assert result.returncode == 0 and "--allow-calibration" not in log
    result, log, _ = _dry_run(tmp_path, name, {"ALLOW_CALIBRATION_NORMAL_MAPS_MISMATCH": "yes"})
    assert result.returncode == 64 and "must be 0 or 1" in result.stderr and not log
