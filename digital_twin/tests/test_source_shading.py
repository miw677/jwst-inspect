"""Source shader conversion reads authored values first and the format's documented default for an omitted key, and height maps convert to real normal maps."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from dtlib import source_shading as ss
from dtlib import surface_detail as sd

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = ss.load_defaults(ROOT / "config/common/source_shading_defaults.yaml")


def test_blinn_reads_eccentricity_not_rolloff() -> None:
    record = {"shader_type": "RBLN", "shader_parameters": {"c": [0.2, 0.3, 0.4], "ec": [0.12], "sro": [0.9], "sc": [0.6, 0.6, 0.6]}}
    inputs = ss.surface_inputs(record, DEFAULTS)
    assert inputs.roughness == pytest.approx(0.12)
    assert inputs.specular == (0.6, 0.6, 0.6)
    assert inputs.bases["roughness"] == "authored"


def test_omitted_maya_key_is_the_node_default() -> None:
    inputs = ss.surface_inputs({"shader_type": "RBLN", "shader_parameters": {"c": [0.1, 0.1, 0.1]}}, DEFAULTS)
    assert inputs.roughness == pytest.approx(0.3)
    assert inputs.bases["roughness"] == "format_default"


def test_gltf_factors_and_defaults() -> None:
    record = {"shader_type": "gltf_pbrMetallicRoughness", "shader_parameters": {"baseColorFactor": [0.2, 0.16, 0.49, 1.0], "roughnessFactor": None, "metallicFactor": 0}}
    inputs = ss.surface_inputs(record, DEFAULTS)
    assert inputs.colour == (0.2, 0.16, 0.49)
    assert inputs.roughness == 1.0 and inputs.bases["roughness"] == "format_default"
    assert inputs.metallic == 0.0 and inputs.bases["metallic"] == "authored"


def test_lambert_is_diffuse() -> None:
    inputs = ss.surface_inputs({"shader_type": "RLAM", "shader_parameters": {"c": [0.8, 0.8, 0.8]}}, DEFAULTS)
    assert inputs.roughness == 1.0 and inputs.specular == (0.0, 0.0, 0.0) and inputs.bases["roughness"] == "model_constant"


def test_unknown_shader_type_is_refused() -> None:
    with pytest.raises(ss.UnsupportedShader):
        ss.surface_inputs({"shader_type": "LYRS", "shader_parameters": {}}, DEFAULTS)


def test_reflection_images_are_recognised() -> None:
    assert ss.is_reflection_image("09_jwst_a_refl_gold01.png", r"_refl_")
    assert not ss.is_reflection_image("09_jwst_a_f1_b_1k.png", r"_refl_")


def test_height_map_converts_to_upward_normals(tmp_path: Path) -> None:
    y, x = np.mgrid[0:128, 0:128]
    height = (0.5 + 0.25 * np.sin(x / 6.0) * np.cos(y / 9.0)) * 255
    source = tmp_path / "bump.png"
    Image.fromarray(np.repeat(height[..., None], 3, axis=-1).astype(np.uint8)).save(source)
    result = ss.height_map_to_normal(source, tmp_path / "bump_normal.png", p99_tilt_deg=20.0, max_channel_spread=0.02)
    normals = sd.decode_normal(np.asarray(Image.open(tmp_path / "bump_normal.png").convert("RGB")))
    assert (normals[..., 2] > 0).all(), "no converted normal points below the surface"
    assert result["tilt_p99_deg"] == pytest.approx(20.0, abs=2.0)


def test_colour_image_is_not_a_height_map(tmp_path: Path) -> None:
    source = tmp_path / "gold.png"
    Image.fromarray(np.tile(np.array([230, 180, 60], dtype=np.uint8), (32, 32, 1))).save(source)
    with pytest.raises(ValueError, match="carries colour"):
        ss.height_map_to_normal(source, tmp_path / "out.png", p99_tilt_deg=20.0, max_channel_spread=0.02)
