"""Compose a telescope release candidate from its producing stages' published layers.

The steps are the release gate's: install the upstream layers byte-verified into one interface tree, compose over the
delivered reference, author and verify the composition layer, repair topology, then measure and compose the appearance
fixes strongest. Look-dev builds the candidate through this module so what it renders is what the gate would ship.
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from pxr import Usd, UsdUtils

from dtlib import renderstage, scene
from programs import appearance_fixes, scene_compose, topology_repair

SUBTREE_OVERLAY_DEFAULT = "component_subtrees.usda"


def upstream_spec(subtree_overlay_name: str = SUBTREE_OVERLAY_DEFAULT) -> tuple[tuple[str, str, str, bool], ...]:
    """Role, producing stage, artifact relative to its run, and whether it is required, for every input the candidate reads."""
    return tuple((role, producer, f"interface/{subtree_overlay_name}" if role == "subtree_overlay" else relative, required) for role, producer, relative, required in UPSTREAM_SPEC)


# role, producing stage, artifact relative to its run, required
UPSTREAM_SPEC: tuple[tuple[str, str, str, bool], ...] = (
    ("environment_epoch", "calibrated_environment_v1", "interface/environment_epoch.usda", True),
    ("lighting_presets_layer", "calibrated_environment_v1", "interface/lighting_presets_v1.usda", True),
    ("segment_overlay", "geometry_rebuild_v1", "interface/primary_mirror_segments.usda", True),
    ("subtree_overlay", "geometry_rebuild_v1", "interface/component_subtrees.usda", True),
    ("camera_rig_views", "geometry_rebuild_v1", "interface/camera_rig_v1.json", True),
    ("material_library_layer", "measured_materials_v1", "interface/material_library_v1.usda", True),
    ("measured_materials_layer", "measured_materials_v1", "interface/measured_materials_v1.usda", True),
    ("mli_and_truss_layer", "measured_materials_v1", "interface/mli_and_truss_v1.usda", True),
    ("bus_surface_layer", "measured_materials_v1", "interface/bus_surface_v1.usda", True),
    ("material_library_record", "measured_materials_v1", "interface/material_library_v1.json", True),
    # the published set: the run-level textures directory lacks the normal and detail maps the layers reference
    ("textures_dir", "measured_materials_v1", "interface/textures", True),
    ("semantic_labels", "labels_and_zones_v1", "interface/semantic_labels_v1.json", True),
    ("zones_layer", "labels_and_zones_v1", "interface/semantics_and_zones.usda", True),
    ("physics_layer", "physics_overlay_v1", "interface/physics_v1.usda", True),
    ("reference_demuxed", "geometry_rebuild_v1", "interface/reference_demuxed.usdc", False),
    ("residual_labels", "labels_and_zones_v1", "interface/residual_labels.usda", False),
)
FILE_KEYS = (
    "segment_overlay", "subtree_overlay", "zones_layer", "environment_epoch", "material_library_layer", "measured_materials_layer",
    "mli_and_truss_layer", "bus_surface_layer", "physics_layer", "lighting_presets_layer", "camera_rig_views", "material_library_record", "semantic_labels",
)
OPTIONAL_FILE_KEYS = ("residual_labels",)


@dataclass
class Candidate:
    """The composed candidate, the layers it sublayers strongest first, and each step's report and exit code."""

    path: Path
    reference: Path
    layers: list[Path]
    release_layers: list[Path]
    compose: dict
    repair: dict
    fixes: dict
    exit_codes: dict[str, int]
    written: list[Path] = field(default_factory=list)

    @property
    def clean(self) -> bool:
        """Every step exited zero, composition bound every mesh with no source copy active, and no coincident pair is left."""
        return (
            all(code == 0 for code in self.exit_codes.values())
            and bool(self.compose.get("passed"))
            and self.compose.get("verification", {}).get("source_copies_active") == 0
            and int(self.fixes.get("pairs_unresolved", 0)) == 0
        )


def install(upstream: dict[str, Path | None], interface_dir: Path) -> list[dict]:
    """Copy every upstream layer, record and texture the candidate reads into the interface tree, byte-verified."""
    missing = [key for key in (*FILE_KEYS, "textures_dir") if upstream.get(key) is None]
    if missing:
        raise FileNotFoundError(f"the candidate needs upstream artifacts that were not resolved: {missing}")
    interface_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for key in (*FILE_KEYS, *(k for k in OPTIONAL_FILE_KEYS if upstream.get(k) is not None)):
        published = renderstage.publish_layer(upstream[key], interface_dir / upstream[key].name)
        rows.append({"artifact": published.name, "role": key, "bytes": published.stat().st_size})
    shutil.copytree(upstream["textures_dir"], interface_dir / "textures", dirs_exist_ok=True)
    rows.append({"artifact": "textures", "role": "textures_dir", "bytes": sum(p.stat().st_size for p in (interface_dir / "textures").iterdir() if p.is_file())})
    return rows


def unresolved_assets(stage_path: Path) -> list[str]:
    """Every layer, texture or other asset the stage references that does not resolve, ignoring MDL modules named by search path (OmniPBR.mdl, gltf/pbr.mdl), which the renderer resolves and USD cannot."""
    _layers, _assets, unresolved = UsdUtils.ComputeAllDependencies(str(stage_path))
    # an anchored reference computes to an absolute path; a search-path module stays relative
    return sorted({path for path in unresolved if not (path.endswith(".mdl") and not path.startswith("/"))})


def release_layers(interface_dir: Path, subtree_overlay_name: str = SUBTREE_OVERLAY_DEFAULT) -> list[Path]:
    """The installed release layer stack, strongest first, exactly as the gate orders it."""
    residual = interface_dir / "residual_labels.usda"
    measured = [interface_dir / "measured_materials_v1.usda", interface_dir / "mli_and_truss_v1.usda", interface_dir / "bus_surface_v1.usda"]
    return [
        *([residual] if residual.exists() else []), interface_dir / "primary_mirror_segments.usda", interface_dir / subtree_overlay_name,
        interface_dir / "semantics_and_zones.usda", interface_dir / "environment_epoch.usda", interface_dir / "material_library_v1.usda", *measured,
    ]


def build(
    *,
    upstream: dict[str, Path | None],
    interface_dir: Path,
    usd_dir: Path,
    reports_dir: Path,
    name: str,
    reference_stage: Path,
    exclude_source_paths: list[str],
    library_root: str,
    label_attribute: str,
    label_instance: str,
    group2_attribute: str,
    min_bound_fraction: float,
    defect_regions: int,
    fixes_settings: dict,
    up_axis: str,
    meters_per_unit: float,
    subtree_overlay_name: str = SUBTREE_OVERLAY_DEFAULT,
) -> Candidate:
    """Install the upstream layers, then compose, repair and fix the candidate, publishing each authored layer into the interface."""
    install(upstream, interface_dir)
    layers = release_layers(interface_dir, subtree_overlay_name)
    measured = layers[-3:]
    reference = upstream.get("reference_demuxed") or reference_stage
    candidate = usd_dir / f"{name}_release_candidate.usda"
    compose_layer, compose_report = usd_dir / "scene_compose_v1.usda", reports_dir / "scene_compose.json"
    repair_layer, repair_report = usd_dir / "topology_repairs.usdc", reports_dir / "topology_repair.json"
    codes: dict[str, int] = {}
    root_kwargs = {"source": reference, "up_axis": up_axis, "meters_per_unit": meters_per_unit}

    scene.compose_root(candidate, sublayers=layers, **root_kwargs)
    codes["compose"] = scene_compose.main([
        "--scene", str(candidate), "--source", str(reference),
        "--source-root", str(Usd.Stage.Open(str(reference)).GetDefaultPrim().GetPath()),
        "--overlay", str(interface_dir / "primary_mirror_segments.usda"), "--overlay", str(interface_dir / subtree_overlay_name),
        "--label-attribute", label_attribute, "--label-instance", label_instance, "--group2-attribute", group2_attribute,
        "--material-library-root", library_root,
        *[part for layer in measured for part in ("--measured-material-layer", str(layer))],
        "--exclude-source-paths", ",".join(exclude_source_paths),
        "--out", str(compose_layer), "--report", str(compose_report), "--min-bound-fraction", str(min_bound_fraction),
    ])
    compose = json.loads(compose_report.read_text(encoding="utf-8"))
    published_compose = renderstage.publish_layer(compose_layer, interface_dir / compose_layer.name)
    scene.compose_root(candidate, sublayers=[published_compose, *layers], **root_kwargs)

    codes["repair"] = topology_repair.main(["--stage", str(candidate), "--out", str(repair_layer), "--report", str(repair_report), "--defect-regions", str(defect_regions)])
    repair = json.loads(repair_report.read_text(encoding="utf-8"))
    published_repair = renderstage.publish_layer(repair_layer, interface_dir / repair_layer.name)
    physics = interface_dir / "physics_v1.usda"
    stack = [published_repair, published_compose, *layers, physics]
    scene.compose_root(candidate, sublayers=stack, **root_kwargs)
    written = [compose_layer, compose_report, repair_layer, repair_report]

    fixes: dict = {"counts": {}, "pairs_total": 0, "pairs_unresolved": 0, "pairs": []}
    if fixes_settings:
        # crate format: the overlay carries per-corner arrays for over a thousand meshes, which text layers store slowly
        fixes_layer, fixes_report = usd_dir / "appearance_fixes_v1.usdc", reports_dir / "appearance_fixes.json"
        settings_path = reports_dir / "appearance_fixes_settings.json"
        settings_path.write_text(json.dumps(fixes_settings, indent=2, sort_keys=True, default=str), encoding="utf-8")
        codes["fixes"] = appearance_fixes.main(["--stage", str(candidate), "--settings", str(settings_path), "--out", str(fixes_layer), "--report", str(fixes_report)])
        fixes = json.loads(fixes_report.read_text(encoding="utf-8"))
        stack = [renderstage.publish_layer(fixes_layer, interface_dir / fixes_layer.name), *stack]
        scene.compose_root(candidate, sublayers=stack, **root_kwargs)
        written += [settings_path, fixes_layer, fixes_report]
    missing = unresolved_assets(candidate)
    if missing:
        raise FileNotFoundError(f"the candidate references {len(missing)} assets that do not resolve, so it would render without them: {missing}")
    return Candidate(path=candidate, reference=reference, layers=stack, release_layers=layers, compose=compose, repair=repair, fixes=fixes, exit_codes=codes, written=written)
