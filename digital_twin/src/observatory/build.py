"""Build an isolated physical-unit stage and independent reference path archive."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdSemantics, UsdShade
from scipy.spatial.transform import Rotation

from .common import atomic_json, environment_flight_state, knob, sha256
from .solar import bind_photosphere, configure_solar_light_visibility


def material(stage, path, color, texture=None, emission=0.0):
    m = UsdShade.Material.Define(stage, path)
    s = UsdShade.Shader.Define(stage, path + "/Surface")
    s.CreateIdAttr("UsdPreviewSurface")
    s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
    if emission:
        s.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*[c * emission for c in color]))
    if texture:
        uv = UsdShade.Shader.Define(stage, path + "/UV")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Texture")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        s.GetInput("diffuseColor").ConnectToSource(tex.ConnectableAPI(), "rgb")
    m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
    return m


def cloud_albedo():
    return float(knob("OBS_CLOUD_ALBEDO", 0.9))


def cloud_opacity_threshold():
    return float(knob("OBS_CLOUD_OPACITY_THRESHOLD", 0.0))


def cloud_surface(stage, prim, path, atmosphere_record, texture, sun_direction):
    """Bind the atmosphere-lit cloud material to a cloud shell, refusing a shell lit for another cloud altitude or a preview-surface opacity threshold; the Sun direction is in world coordinates."""
    from .atmosphere import bind_surface, cloud_altitude_m, surface_lighting

    altitude = cloud_altitude_m()
    lit = surface_lighting(atmosphere_record)["cloud"]["altitude_m"]
    if lit != altitude:
        raise ValueError(f"cloud shell altitude {altitude} m differs from the altitude the atmosphere lit, {lit} m; re-run prepare atmosphere_shell with the same OBS_CLOUD_LAYER_ALTITUDE_M")
    threshold = cloud_opacity_threshold()
    if threshold != 0.0:
        raise ValueError(f"OBS_CLOUD_OPACITY_THRESHOLD={threshold} applies to preview-surface clouds only; the atmosphere-lit clouds take the composite's coverage directly")
    brightness = cloud_albedo()
    return bind_surface(
        stage,
        prim,
        path,
        atmosphere_record,
        "EarthCloud",
        sun_direction,
        textures=[("coverage", texture, "raw")],
        values=[("albedo", Sdf.ValueTypeNames.Color3f, Gf.Vec3f(brightness, brightness, brightness)), ("roughness", Sdf.ValueTypeNames.Float, 1.0)],
    )


def cloud_shell(stage, base, radii, units, inputs, atmosphere_record=None, sun_direction=None):
    """A translucent shell above the Earth ellipsoid carrying the NASA cloud composite as opacity: white where the composite is cloudy, clear elsewhere; the shell altitude is a placement knob because the composite is a fraction map without heights. With an atmosphere shell record the clouds are lit through that atmosphere."""
    from .atmosphere import cloud_altitude_m

    texture = inputs / "textures" / "Earth_clouds.png"
    if not texture.exists():
        raise FileNotFoundError(f"Earth cloud texture is not prepared; run fetch earth_layers ({texture})")
    altitude = cloud_altitude_m()
    shell = ellipsoid(stage, base + "/Clouds", (np.asarray(radii, dtype=float) + altitude) / units, knob("OBS_GLOBE_LAT_SEGMENTS", 128), knob("OBS_GLOBE_LON_SEGMENTS", 256))
    shell.CreateDoubleSidedAttr(False)
    path = "/World/Looks/EarthClouds"
    if atmosphere_record is not None:
        if sun_direction is None:
            raise ValueError("atmosphere-lit clouds need the Earth-to-Sun direction in world coordinates")
        cloud_surface(stage, shell.GetPrim(), path, atmosphere_record, texture, sun_direction)
    else:
        brightness = cloud_albedo()
        m = UsdShade.Material.Define(stage, path)
        s = UsdShade.Shader.Define(stage, path + "/Surface")
        s.CreateIdAttr("UsdPreviewSurface")
        s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(brightness, brightness, brightness))
        s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
        s.CreateInput("specular", Sdf.ValueTypeNames.Float).Set(0.0)
        uv = UsdShade.Shader.Define(stage, path + "/UV")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        tex = UsdShade.Shader.Define(stage, path + "/Clouds")
        tex.CreateIdAttr("UsdUVTexture")
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("raw")
        tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(uv.ConnectableAPI(), "result")
        s.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(tex.ConnectableAPI(), "r")
        s.CreateInput("opacityThreshold", Sdf.ValueTypeNames.Float).Set(cloud_opacity_threshold())
        m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI.Apply(shell.GetPrim()).Bind(m)
    # RTX shadow rays treat a fractional-opacity surface as opaque, so the shell would put the whole planet in shadow (session 159d5f66: black land, lit clouds); clouds are seen, not shadow-cast, at this scale
    UsdGeom.PrimvarsAPI(shell.GetPrim()).CreatePrimvar("doNotCastShadows", Sdf.ValueTypeNames.Bool).Set(True)
    shell.GetPrim().CreateAttribute("observatory:layer", Sdf.ValueTypeNames.String).Set("clouds")
    shell.GetPrim().CreateAttribute("observatory:cloudTexture", Sdf.ValueTypeNames.String).Set(str(texture))
    return shell


def atmosphere_shell(stage, base, radii, units, root, record=None):
    """A thin-walled shell at the top of the sourced atmosphere carrying its single-scattered sunlight as a measured BSDF and its view-path transmittance on the unscattered beam."""
    from .atmosphere import bind_shell, shell_manifest

    record = record if record is not None else shell_manifest(root)
    altitude = float(record["identity"]["parameters"]["shell_altitude_m"])
    shell = ellipsoid(stage, base + "/Atmosphere", (np.asarray(radii, dtype=float) + altitude) / units, knob("OBS_ATMOSPHERE_LAT_SEGMENTS", 256), knob("OBS_ATMOSPHERE_LON_SEGMENTS", 512))
    _, summary = bind_shell(stage, shell, "/World/Looks/EarthAtmosphere", record)
    print(f"[atmosphere shell] prim={shell.GetPath()} altitude_m={altitude:.0f} shell={record['identity_key'][:16]} mbsdf_bytes={record['mbsdf']['bytes']}", flush=True)
    return shell, summary


def ellipsoid(stage, path, radii, lat_n, lon_n, height=None):
    lat = np.linspace(-np.pi / 2, np.pi / 2, lat_n + 1)
    lon = np.linspace(-np.pi, np.pi, lon_n + 1)
    la, lo = np.meshgrid(lat, lon, indexing="ij")
    xyz = np.stack((np.cos(la) * np.cos(lo) * radii[0], np.cos(la) * np.sin(lo) * radii[1], np.sin(la) * radii[2]), axis=-1)
    if height is not None:
        radial = xyz / np.linalg.norm(xyz, axis=-1, keepdims=True)
        xyz += radial * np.flipud(height)[:, :, None]
    i, j = np.meshgrid(np.arange(lat_n), np.arange(lon_n), indexing="ij")
    a = i * (lon_n + 1) + j
    faces = np.stack((a, a + 1, a + lon_n + 2, a + lon_n + 1), axis=-1).reshape(-1, 4)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(xyz.reshape(-1, 3).astype(np.float32))
    mesh.CreateFaceVertexCountsAttr(np.full(len(faces), 4))
    mesh.CreateFaceVertexIndicesAttr(faces.ravel())
    mesh.CreateSubdivisionSchemeAttr("none")
    normals = xyz / np.square(radii)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    mesh.CreateNormalsAttr(normals.reshape(-1, 3).astype(np.float32))
    mesh.SetNormalsInterpolation("vertex")
    uv = np.stack(((lo + np.pi) / (2 * np.pi), (la + np.pi / 2) / np.pi), axis=-1)
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(uv.reshape(-1, 2).astype(np.float32))
    return mesh


def refine_globe(points, uv, triangles, levels):
    """Split each triangle into four per level, placing edge midpoints back on the globe at the mean radius of their ends; texture coordinates interpolate linearly, so the source triangle's texel mapping is kept."""
    points = np.asarray(points, dtype=float)
    uv = np.asarray(uv, dtype=float)
    triangles = np.asarray(triangles, dtype=np.int64).reshape(-1, 3)
    for _ in range(int(levels)):
        edges = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
        unique, inverse = np.unique(edges, axis=0, return_inverse=True)
        a, b = points[unique[:, 0]], points[unique[:, 1]]
        middle = a + b
        middle *= ((np.linalg.norm(a, axis=1) + np.linalg.norm(b, axis=1)) / (2 * np.linalg.norm(middle, axis=1)))[:, None]
        mid = len(points) + inverse.reshape(-1, 3)
        points = np.concatenate([points, middle])
        uv = np.concatenate([uv, (uv[unique[:, 0]] + uv[unique[:, 1]]) / 2])
        ab, bc, ca = mid[:, 0], mid[:, 1], mid[:, 2]
        v0, v1, v2 = triangles.T
        triangles = np.stack([np.stack([v0, ab, ca], 1), np.stack([ab, v1, bc], 1), np.stack([ca, bc, v2], 1), np.stack([ab, bc, ca], 1)], 1).reshape(-1, 3)
    return points, uv, triangles


def verified_assets(directory, config):
    directory = Path(directory).resolve()
    manifest = directory / "manifest.json"
    records = json.loads(manifest.read_text())
    expected = {body["name"] for body in config["bodies"] if "spice_id" not in body}
    selected = {record["body"]: record for record in records}
    if len(selected) != len(records) or set(selected) != expected:
        raise ValueError("target manifest must name every configured spacecraft exactly once")
    # a manifest written before the package relocation names retired study paths; the same map the scene selection follows resolves them, and the bytes are still checked
    from .launching import relocation_substitutions

    relocated = relocation_substitutions()

    def located(path):
        return Path(relocated.get(str(Path(path).resolve()), path))

    for name, record in selected.items():
        path = directory / f"{name}.usdc"
        if Path(record["output"]).resolve() != path or sha256(path) != record["sha256"]:
            raise ValueError(f"target asset identity mismatch: {name}")
        adapter = located(record.get("adapter_config", ""))
        if not adapter.is_file() or sha256(adapter) != record.get("adapter_config_sha256"):
            raise ValueError(f"target requires a verified reconstructed adapter manifest: {name}")
        for source in record.get("source_layers", []):
            if sha256(located(source["path"])) != source["sha256"]:
                raise ValueError(f"target source layer identity changed: {source['path']}")
        for dependency in record.get("assets", []) + record.get("runtime_modules", []):
            dependency_path = dependency.get("path", dependency.get("runtime_path"))
            if sha256(located(dependency_path)) != dependency["sha256"]:
                raise ValueError(f"target dependency identity changed: {dependency_path}")
        stage = Usd.Stage.Open(str(path))
        root = stage.GetDefaultPrim()
        if not root or str(root.GetPath()) != "/GeometryAlignment":
            raise ValueError(f"target default-root contract changed: {name}")
        if not stage.HasAuthoredMetadata("metersPerUnit") or UsdGeom.GetStageMetersPerUnit(stage) != 1.0:
            raise ValueError(f"target must explicitly declare metre units: {name}")
        if not stage.HasAuthoredMetadata("upAxis") or UsdGeom.GetStageUpAxis(stage) != UsdGeom.Tokens.z:
            raise ValueError(f"target must explicitly declare Z up: {name}")
        if stage.GetCompositionErrors():
            raise ValueError(f"target composition has errors: {name}")
    return selected, {
        "path": str(manifest),
        "sha256": sha256(manifest),
        "targets": {
            name: {
                "path": str(directory / f"{name}.usdc"),
                "sha256": record["sha256"],
                "source": record["source"],
                "source_sha256": record["source_sha256"],
                "adapter_config_sha256": record["adapter_config_sha256"],
            }
            for name, record in selected.items()
        },
    }


def strip_target_colliders(prims):
    """Remove every collision schema from a target subtree in the current edit target and return how many prims carried one."""
    removed = 0
    for prim in prims:
        # targets fly on authored orbital transforms with their collisions disabled, so PhysX is never asked to cook hulls it would not use
        names = [name for name in prim.GetAppliedSchemas() if "Collision" in name]
        for name in names:
            prim.RemoveAppliedSchema(name)
        removed += bool(names)
    return removed


def apply_target_assets(stage, records, receipt):
    session = stage.GetSessionLayer()
    previous = session.ExportToString()
    counts = {}
    try:
        with Usd.EditContext(stage, session):
            for name, record in records.items():
                path = f"/World/Bodies/{name}/MetersToStage/GeometryAlignment"
                prim = stage.GetPrimAtPath(path)
                if not prim:
                    raise ValueError(f"live target root is absent: {path}")
                source = Usd.Stage.Open(record["output"])
                if not source:
                    raise ValueError(f"cannot compose target: {name}")
                prim.GetReferences().SetReferences([Sdf.Reference(record["output"], "/GeometryAlignment")])
                if stage.GetCompositionErrors():
                    raise ValueError(f"live target composition failed: {name}")
                composed = list(Usd.PrimRange(prim))
                expected = list(Usd.PrimRange(source.GetDefaultPrim()))
                if len(composed) != len(expected):
                    raise ValueError(f"live target hierarchy differs from its verified asset: {name}")
                for child in composed:
                    if child.HasAPI(UsdPhysics.RigidBodyAPI):
                        UsdPhysics.RigidBodyAPI(child).CreateRigidBodyEnabledAttr(False)
                counts[name] = {
                    "prims": len(composed),
                    "meshes": sum(child.IsA(UsdGeom.Mesh) for child in composed),
                    "materials": sum(child.IsA(UsdShade.Material) for child in composed),
                    "colliders_removed": strip_target_colliders(composed),
                    "physical_owner": "external orbital service; local target rigid bodies disabled and colliders removed in this demonstration",
                }
            world = stage.GetPrimAtPath("/World")
            world.CreateAttribute("observatory:assetManifest", Sdf.ValueTypeNames.String).Set(receipt["path"])
            world.CreateAttribute("observatory:assetManifestSha256", Sdf.ValueTypeNames.String).Set(receipt["sha256"])
        return {"manifest": receipt, "composition": counts, "edit_layer": "session", "root_layer_saved": False}
    except Exception:
        session.ImportFromString(previous)
        raise


def retained_root_tiles(root, config):
    from .terrain_tiles import roots

    source = Path(root) / "outputs/solar_system_observatory.usdc"
    stage = Usd.Stage.Open(str(source))
    records = []
    for body in config["bodies"]:
        name = body["name"]
        if name not in ("Earth", "Moon"):
            continue
        for key in roots():
            prim = stage.GetPrimAtPath(f"/World/Bodies/{name}/Terrain/T_{key[0]}_{key[1]}_{key[2]}")
            path = prim.GetAttribute("observatory:terrainManifest").Get() if prim else None
            if not path:
                raise ValueError(f"isolated build requires retained root terrain: {name} {key}")
            manifest = Path(path)
            data = json.loads(manifest.read_text())
            if data["body"] != name or data["tile"] != list(key):
                raise ValueError(f"retained terrain identity differs: {manifest}")
            for artifact in data["files"]:
                if sha256(artifact["path"]) != artifact["sha256"]:
                    raise ValueError(f"retained terrain checksum changed: {artifact['path']}")
            records.append((name, key, data, {"path": str(manifest), "sha256": sha256(manifest)}))
    return records, {
        "source_stage": str(source),
        "source_stage_sha256": sha256(source),
        "tiles": [row[3] for row in records],
        "mode": "reuse verified root tiles without changing source caches",
    }


def apply_inspector_asset(stage, manifest_path, apply_camera_schemas=None):
    from .veritas_asset import author_cameras, author_payload_cameras, author_thermal_sensors, compose_veritas

    manifest_path = Path(manifest_path).resolve()
    record = json.loads(manifest_path.read_text())
    specification = manifest_path.parent / record["engineering"]
    parent = compose_veritas(stage, "/World/Inspector", manifest_path)
    transform = UsdGeom.Xformable(parent)
    transform.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(0))
    transform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(1))
    parent.CreateAttribute("observatory:physicalOwner", Sdf.ValueTypeNames.String).Set(
        "uninitialized; encounter service must acquire translation and attitude before display"
    )
    parent.CreateAttribute("observatory:assetManifest", Sdf.ValueTypeNames.String).Set(str(manifest_path))
    parent.CreateAttribute("observatory:assetManifestSha256", Sdf.ValueTypeNames.String).Set(sha256(manifest_path))
    UsdSemantics.LabelsAPI.Apply(parent, "class").CreateLabelsAttr(["VERITAS"])
    engineering = json.loads(specification.read_text())
    cameras = author_cameras(stage, str(parent.GetPath()), engineering, apply_camera_schemas) + author_payload_cameras(stage, str(parent.GetPath()), engineering, apply_camera_schemas)
    thermal_sensors = author_thermal_sensors(stage, str(parent.GetPath()), engineering)
    UsdGeom.Imageable(parent).MakeInvisible()
    return {
        "path": str(manifest_path),
        "sha256": sha256(manifest_path),
        "engineering": {"path": str(specification), "sha256": sha256(specification)},
        "prim": str(parent.GetPath()),
        "cameras": cameras,
        "thermal_sensors": thermal_sensors,
        "status": "composed, hidden until a physical encounter is initialized",
        "stage_units_m": UsdGeom.GetStageMetersPerUnit(stage),
        "photometric_unit_correction": json.loads(parent.GetAttribute("observatory:photometricUnitCorrection").Get()),
    }


def offline_terrain(stage, units, root):
    """A terrain runtime that authors root tiles into a stage being built, holding only the state tile authoring reads."""
    from .terrain_runtime import TerrainRuntime

    terrain = TerrainRuntime.__new__(TerrainRuntime)
    terrain.runtime = SimpleNamespace(stage=stage, units=units, root=Path(root))
    terrain.loaded = {}
    terrain.geometry = {}
    terrain.metrics = {}
    # Earth tiles bind the shell the build authored, as a live session's tiles do
    terrain.atmosphere_resolved = False
    terrain.atmosphere = None
    terrain.sun_direction = None
    terrain.lit_shaders = set()
    return terrain


def build_stage(root, config, reference, assets_directory=None, output_directory=None, inspector_manifest=None):
    root = Path(root)
    inputs = root / "outputs"
    assets_directory = Path(assets_directory) if assets_directory is not None else inputs / "assets"
    assets, asset_receipt = verified_assets(assets_directory, config)
    out = Path(output_directory) if output_directory is not None else inputs
    isolated = out.resolve() != inputs.resolve()
    if isolated and not out.resolve().is_relative_to(inputs.resolve()):
        raise ValueError("isolated scene output must be inside the selected attempt outputs")
    if isolated and out.exists() and any(out.iterdir()):
        raise FileExistsError(f"isolated scene output is not empty: {out}")
    retained, terrain_receipt = retained_root_tiles(root, config) if isolated else (None, None)
    out.mkdir(parents=True, exist_ok=True)
    filename = out / "solar_system_observatory.usdc"
    temporary = out / "solar_system_observatory.building.usdc"
    if temporary.exists():
        temporary.unlink()
    stage = Usd.Stage.CreateNew(str(temporary))
    units = knob("OBS_METERS_PER_UNIT", 1000.0)
    UsdGeom.SetStageMetersPerUnit(stage, units)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    world.GetPrim().CreateAttribute("observatory:root", Sdf.ValueTypeNames.String).Set(str(root))
    world.GetPrim().CreateAttribute("observatory:frame", Sdf.ValueTypeNames.String).Set(
        "ECLIPJ2000 axes, camera-relative origin; authoritative SI state external"
    )
    world.GetPrim().CreateAttribute("observatory:sourceConfig", Sdf.ValueTypeNames.String).Set(str(out / "config.json"))
    world.GetPrim().CreateAttribute("observatory:assetManifest", Sdf.ValueTypeNames.String).Set(asset_receipt["path"])
    world.GetPrim().CreateAttribute("observatory:assetManifestSha256", Sdf.ValueTypeNames.String).Set(asset_receipt["sha256"])
    physics = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    physics.CreateGravityMagnitudeAttr(0)
    physics.GetPrim().CreateAttribute("observatory:owner", Sdf.ValueTypeNames.String).Set(
        "orbital translations owned by float64 propagator; local contacts only in PhysX"
    )
    epoch = reference.epoch(config["epoch_utc"])
    state, active = reference.states(epoch)
    atmosphere = None
    orientations = reference.orientations(epoch, state)
    sun_index = reference.indices["Sun"]
    for i, b in enumerate(config["bodies"]):
        name = b["name"]
        base = f"/World/Bodies/{name}"
        xf = UsdGeom.Xform.Define(stage, base)
        xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*((state[i, :3] - state[sun_index, :3]) / units)))
        qx, qy, qz, qw = Rotation.from_matrix(orientations.get(name, np.eye(3))).as_quat()
        xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(float(qw), Gf.Vec3d(float(qx), float(qy), float(qz))))
        xf.GetPrim().CreateAttribute("observatory:radiusM", Sdf.ValueTypeNames.Double).Set(float(max(reference.radii[i])))
        xf.GetPrim().CreateAttribute("observatory:body", Sdf.ValueTypeNames.String).Set(name)
        UsdSemantics.LabelsAPI.Apply(xf.GetPrim(), "class").CreateLabelsAttr([name])
        if "spice_id" in b:
            if name in ("Earth", "Moon"):
                UsdGeom.Imageable(UsdGeom.Xform.Define(stage, base + "/Surface")).MakeInvisible()
                if name == "Earth":
                    record = None
                    if bool(knob("OBS_ATMOSPHERE", 1)):
                        from .atmosphere import shell_manifest

                        record = shell_manifest(root)
                    toward_sun = state[sun_index, :3] - state[i, :3]
                    cloud_shell(stage, base, reference.radii[i], units, inputs, record, toward_sun / np.linalg.norm(toward_sun))
                    if record is not None:
                        atmosphere = atmosphere_shell(stage, base, reference.radii[i], units, root, record)[1]
                continue
            height_path = inputs / "textures" / f"{name}_height_m.npy"
            height = np.load(height_path) / units if height_path.exists() else None
            mesh_source = inputs / "textures" / f"{name}_mesh.npz"
            if mesh_source.exists():
                data = np.load(mesh_source)
                # the NASA globes carry 1.6k to 3.3k vertices, polygonal at the limb once a planet fills the view; refinement keeps their own texture layout
                unit, uv, triangles = refine_globe(data["position_unit_ellipsoid"], data["uv"], data["indices"], knob("OBS_PLANET_MESH_SUBDIVISIONS", 2))
                points = unit * reference.radii[i] / units
                shape = UsdGeom.Mesh.Define(stage, base + "/Surface")
                shape.CreatePointsAttr(points.astype(np.float32))
                shape.CreateFaceVertexCountsAttr(np.full(len(triangles), 3))
                shape.CreateFaceVertexIndicesAttr(triangles.ravel())
                shape.CreateSubdivisionSchemeAttr("none")
                normals = unit / reference.radii[i]
                normals /= np.linalg.norm(normals, axis=1, keepdims=True)
                shape.CreateNormalsAttr(normals.astype(np.float32))
                shape.SetNormalsInterpolation("vertex")
                UsdGeom.PrimvarsAPI(shape).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(uv.astype(np.float32))
            else:
                shape = ellipsoid(
                    stage, base + "/Surface", reference.radii[i] / units, knob("OBS_GLOBE_LAT_SEGMENTS", 128), knob("OBS_GLOBE_LON_SEGMENTS", 256), height
                )
            texture = inputs / "textures" / f"{name}.png"
            m = material(
                stage, f"/World/Looks/{name}", b["color"], texture if texture.exists() else None, knob("OBS_SUN_DISPLAY_EMISSION", 1.0) if name == "Sun" else 0
            )
            UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(m)
            ring_file = inputs / "textures" / f"{name}_rings.npz"
            if ring_file.exists():
                rings = np.load(ring_file)
                mesh = UsdGeom.Mesh.Define(stage, base + "/Rings")
                mesh.CreatePointsAttr((rings["position_equatorial_radii"] * reference.radii[i, 0] / units).astype(np.float32))
                mesh.CreateFaceVertexCountsAttr(np.full(len(rings["indices"]) // 3, 3))
                mesh.CreateFaceVertexIndicesAttr(rings["indices"])
                mesh.CreateDoubleSidedAttr(True)
                mesh.CreateSubdivisionSchemeAttr("none")
                UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(rings["uv"])
                ring_material = material(stage, f"/World/Looks/{name}Rings", b["color"], inputs / "textures" / f"{name}_rings.png")
                shader = UsdShade.Shader(stage.GetPrimAtPath(f"/World/Looks/{name}Rings/Surface"))
                texture_shader = UsdShade.Shader(stage.GetPrimAtPath(f"/World/Looks/{name}Rings/Texture"))
                shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).ConnectToSource(texture_shader.ConnectableAPI(), "a")
                UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(ring_material)
        else:
            scale = UsdGeom.Xform.Define(stage, base + "/MetersToStage")
            scale.AddScaleOp().Set(Gf.Vec3f(1 / units))
            asset = stage.DefinePrim(base + "/MetersToStage/GeometryAlignment", "Xform")
            target = assets[name]["output"]
            asset.GetReferences().AddReference(str(target), "/GeometryAlignment")
            for child in Usd.PrimRange(asset):
                if child.HasAPI(UsdPhysics.RigidBodyAPI):
                    UsdPhysics.RigidBodyAPI(child).CreateRigidBodyEnabledAttr(False)
                if child.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(child).CreateCollisionEnabledAttr(False)
            if not active[i]:
                UsdGeom.Imageable(xf).MakeInvisible()
    from .terrain_tiles import TileFactory, roots

    factory = None
    terrain = offline_terrain(stage, units, root)
    try:
        if retained is not None:
            for body, key, manifest, receipt in retained:
                terrain.author(body, key, manifest, None)
                UsdGeom.Imageable(terrain.loaded[(body, key)]).MakeVisible()
        else:
            factory = TileFactory(root)
            for body in factory.models:
                for key in roots():
                    terrain.author(body, key, factory.build(body, key), None)
                    UsdGeom.Imageable(terrain.loaded[(body, key)]).MakeVisible()
    finally:
        if factory is not None:
            factory.close()
    environment = UsdGeom.Xform.Define(stage, "/World/Environment")
    sky = UsdLux.DomeLight.Define(stage, "/World/Environment/Sky")
    sky.CreateTextureFileAttr(Sdf.AssetPath(config["star_map"]))
    sky.CreateTextureFormatAttr("latlong")
    sky.CreateIntensityAttr(knob("OBS_SKY_REFERENCE_INTENSITY", 1.0))
    sky.CreateDiffuseAttr(0)
    sky.CreateSpecularAttr(0)
    sky.AddOrientOp(UsdGeom.XformOp.PrecisionDouble)
    sky.GetPrim().CreateAttribute("observatory:radiometry", Sdf.ValueTypeNames.String).Set(
        "source panorama orientation reference; photometric calibration pending"
    )
    # Preserve the calibrated sunlight of the pinned flight state and author the complete measured spectral response.
    info = environment_flight_state(config)
    solar_index = json.loads((root / "outputs/solar/photometry/latest.json").read_text())
    if sha256(solar_index["path"]) != solar_index["sha256"]:
        raise ValueError("solar photometry identity changed")
    solar_photometry = json.loads(Path(solar_index["path"]).read_text())
    if solar_photometry["status"] != "passed":
        raise ValueError("solar spectral integration has not passed its numerical checks")
    source = Usd.Stage.Open(info["environment_layer"])
    for prim in source.Traverse():
        if prim.IsA(UsdLux.DistantLight):
            Sdf.CopySpec(source.Flatten(), str(prim.GetPath()), stage.GetRootLayer(), "/World/Environment/Sunlight")
            UsdGeom.Imageable(stage.GetPrimAtPath("/World/Environment/Sunlight")).MakeInvisible()
            light = UsdLux.SphereLight.Define(stage, "/World/Bodies/Sun/SolarRadiance")
            light.CreateRadiusAttr(float(reference.radii[sun_index, 0] / units))
            light.CreateTreatAsPointAttr(False)
            light.CreateColorAttr(Gf.Vec3f(*solar_photometry["luminance_normalized_rec709"]))
            light.GetPrim().SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["PhotometricAreaLightAPI"]))
            light.GetPrim().CreateAttribute("omni:rtx:usdluxVersion", Sdf.ValueTypeNames.Int).Set(2505)
            light.GetPrim().CreateAttribute("photometric:illuminance", Sdf.ValueTypeNames.Float).Set(float(solar_photometry["xyz_lux"][1]))
            light.GetPrim().CreateAttribute("photometric:illuminance:distance", Sdf.ValueTypeNames.Float).Set(float(config["physical_constants"]["au_m"]))
            light.GetPrim().CreateAttribute("observatory:photometryManifest", Sdf.ValueTypeNames.String).Set(solar_index["path"])
            light.GetPrim().CreateAttribute("observatory:photometrySha256", Sdf.ValueTypeNames.String).Set(solar_index["sha256"])
            UsdLux.LightAPI(light).GetShadowLinkCollectionAPI().CreateExcludesRel().SetTargets([Sdf.Path("/World/Bodies/Sun")])
            configure_solar_light_visibility(stage)
            break
    else:
        raise ValueError("calibrated environment contains no solar light")
    # the disc the camera sees: the HMI photosphere when its surface mosaic is retained, else the uniform placeholder authored above (recorded as such)
    photosphere = bind_photosphere(stage, root)
    if photosphere is not None:
        stage.RemovePrim("/World/Looks/Sun")
    camera = UsdGeom.Camera.Define(stage, "/ObservatoryCamera")
    camera.CreateExposureFStopAttr(knob("OBS_EXPOSURE_FNUMBER", 16.0))
    camera.CreateExposureIsoAttr(knob("OBS_EXPOSURE_ISO", 100.0))
    camera.CreateExposureTimeAttr(1 / knob("OBS_EXPOSURE_SHUTTER_RECIPROCAL", 200.0))
    camera.CreateExposureResponsivityAttr(knob("OBS_EXPOSURE_RESPONSIVITY", 1.0))
    camera.AddTransformOp(UsdGeom.XformOp.PrecisionDouble)
    camera.CreateFocalLengthAttr(knob("OBS_CAMERA_FOCAL_MM", 24.0) * 0.01 / units)
    camera.CreateHorizontalApertureAttr(knob("OBS_CAMERA_APERTURE_MM", 36.0) * 0.01 / units)
    camera.CreateVerticalApertureAttr(knob("OBS_CAMERA_APERTURE_MM", 36.0) * 0.01 / units * 9 / 16)
    camera.CreateClippingRangeAttr(Gf.Vec2f(knob("OBS_CAMERA_NEAR_M", 0.01) / units, knob("OBS_CAMERA_FAR_M", 1e14) / units))
    inspector = apply_inspector_asset(stage, inspector_manifest) if inspector_manifest is not None else None
    # the stage timeline spans the loaded ephemeris coverage so a calendar jump of years is one seek; Kit clamps time codes to this range
    calendar_start, calendar_end = reference.kernel_coverage()
    initial_epoch = reference.epoch(config["epoch_utc"])
    stage.SetStartTimeCode(min(0.0, calendar_start - initial_epoch) * stage.GetTimeCodesPerSecond())
    stage.SetEndTimeCode(max(0.0, calendar_end - initial_epoch) * stage.GetTimeCodesPerSecond())
    if inspector is not None:
        config = {**config, "inspector_asset": inspector}
    atomic_json(out / "config.json", config)
    stage.GetRootLayer().Save()
    temporary.replace(filename)
    result = {
        "stage": str(filename),
        "meters_per_unit": units,
        "sha256": sha256(filename),
        "body_count": len(reference.names),
        "asset_manifest": asset_receipt,
        "inspector": inspector,
        "terrain_reuse": terrain_receipt,
        "photosphere": photosphere if photosphere is not None else {"status": "uniform placeholder; outputs/solar/surface is not prepared", "material": "/World/Looks/Sun"},
        "atmosphere": atmosphere if atmosphere is not None else {"status": "disabled by OBS_ATMOSPHERE"},
        "source_outputs": str(inputs),
        "configuration": str(out / "config.json"),
        "configuration_sha256": sha256(out / "config.json"),
        "status": "built; runtime/visual acceptance pending",
    }
    atomic_json(
        out / "camera.json",
        {
            "focal_length": float(camera.GetFocalLengthAttr().Get()),
            "horizontal_aperture": float(camera.GetHorizontalApertureAttr().Get()),
            "vertical_aperture": float(camera.GetVerticalApertureAttr().Get()),
            "stage_sha256": result["sha256"],
        },
    )
    atomic_json(out / "scene_manifest.json", result)
    print(f"[scene built] {result}", flush=True)
    return result


def build_paths(root, config, reference, output_directory=None):
    from .paths import reference_paths, select_reference_paths

    root = Path(root)
    manifest = reference_paths(root, reference, int(config["year"]))
    return select_reference_paths(root, manifest, int(config["year"]), config, output_directory)
