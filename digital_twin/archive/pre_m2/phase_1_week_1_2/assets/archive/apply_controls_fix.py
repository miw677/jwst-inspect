"""One-shot edit for review findings 10 and 23: the release profile gains the remaining defect detectors (transform, identity, material, texture, sidecar, checkpoint, manifest, contract classes), the negative-control set grows from 10 to 28 authored defects, expected OpenUSD diagnostics spool into a control report instead of the export, and the compute figure aggregates sort by execution order."""
import json
from pathlib import Path

p = Path("/data/groups/digital_twin/phase_1_week_1_2/phase1_weeks1_2.ipynb")
nb = json.loads(p.read_text())


def sub(i, old, new, count=1):
    s = "".join(nb["cells"][i]["source"])
    assert s.count(old) == count, f"cell {i}: {s.count(old)} occurrences of {old[:90]!r}"
    nb["cells"][i]["source"] = s.replace(old, new).splitlines(keepends=True)


# ---------------- dtkit script (cell 37) ----------------
sub(37, "import argparse\nimport json\nimport math\nimport os\nimport sys\nimport datetime\nimport hashlib",
        "import argparse\nimport json\nimport math\nimport os\nimport re\nimport sys\nimport datetime\nimport hashlib")

NEW_CHECKS = '''            # Review finding 10 detector set: stage-scale, sublayer-metadata, axis-mapping, handedness, quaternion, identity, material, texture, and contract-class defects, each with an env-knob parameter so no floor hides in code.
            aniso = []
            if default_prim and default_prim.IsA(UsdGeom.Xformable):
                for op in UsdGeom.Xformable(default_prim).GetOrderedXformOps():
                    if op.GetOpType() == UsdGeom.XformOp.TypeScale:
                        v = op.Get()
                        if v is not None and (max(v) - min(v)) > scale_tol * max(abs(max(v)), 1e-9):
                            aniso.append(tuple(round(float(x), 4) for x in v))
            add("R-uniscale", f"default prim carries no anisotropic stage scale beyond {scale_tol:.0%}", not aniso, str(aniso[:2]) if aniso else "uniform or unscaled")
            layer_meta_bad = []
            for sub_path in stage.GetRootLayer().subLayerPaths:
                sub_layer = Sdf.Layer.FindOrOpenRelativeToLayer(stage.GetRootLayer(), sub_path)
                if sub_layer is None:
                    continue
                sub_stage = Usd.Stage.Open(sub_layer)
                if sub_stage.HasAuthoredMetadata("metersPerUnit") and not math.isclose(UsdGeom.GetStageMetersPerUnit(sub_stage), mpu):
                    layer_meta_bad.append(f"{sub_path} metersPerUnit {UsdGeom.GetStageMetersPerUnit(sub_stage)}")
                if sub_stage.HasAuthoredMetadata("upAxis") and UsdGeom.GetStageUpAxis(sub_stage) != up:
                    layer_meta_bad.append(f"{sub_path} upAxis {UsdGeom.GetStageUpAxis(sub_stage)}")
            add("R-sublayer-meta", "every authored sublayer agrees with the root layer on meters per unit and up axis", not layer_meta_bad, "; ".join(layer_meta_bad[:3]) if layer_meta_bad else f"{len(stage.GetRootLayer().subLayerPaths)} sublayer(s) consistent")
            cache_ax = UsdGeom.XformCache(Usd.TimeCode.Default())
            stack_axis = os.environ.get("DTKIT_SHIELD_STACK_AXIS", "z").lower()
            axis_idx = {"x": 0, "y": 1, "z": 2}[stack_axis]
            shield_roots = labeled_roots(prims, "sunshield_layer")
            if len(shield_roots) >= 2:
                centers = [cache_ax.GetLocalToWorldTransform(p).ExtractTranslation() for p in shield_roots]
                spreads = [max(c[i] for c in centers) - min(c[i] for c in centers) for i in range(3)]
                add("R-shieldaxis", f"sunshield layers separate along stage {stack_axis.upper()} per the declared observatory-to-stage mapping", max(spreads) > 0 and spreads[axis_idx] >= max(spreads) * (1.0 - scale_tol), f"spreads xyz {[round(s, 4) for s in spreads]}")
            flipped = [str(p.GetPath()) for p in prims if p.IsA(UsdGeom.Xformable) and cache_ax.GetLocalToWorldTransform(p).GetDeterminant() < 0]
            add("R-handed", "no left-handed (negative determinant) transform in the assembly", not flipped, f"{len(flipped)} flipped: " + "; ".join(flipped[:3]) if flipped else "right-handed throughout")
            denorm = []
            for prim in prims:
                if not prim.IsA(UsdGeom.Xformable):
                    continue
                for op in UsdGeom.Xformable(prim).GetOrderedXformOps():
                    if op.GetOpType() == UsdGeom.XformOp.TypeOrient:
                        quat = op.Get()
                        if quat is not None:
                            norm = math.sqrt(quat.GetReal() ** 2 + sum(v * v for v in quat.GetImaginary()))
                            if abs(norm - 1.0) > scale_tol:
                                denorm.append(f"{prim.GetPath()} norm {norm:.3f}")
            add("R-orient", "every authored orientation quaternion is unit-norm (component-order confusion surfaces as denormalization)", not denorm, "; ".join(denorm[:3]) if denorm else "all unit-norm")
            id_missing, id_dupes, id_counts = [], [], {}
            for cls, expected in exact.items():
                ids = []
                for root in labeled_roots(prims, cls):
                    attr = root.GetAttribute("component_instance_id")
                    value = attr.Get() if attr.IsValid() else None
                    if not value:
                        id_missing.append(str(root.GetPath()))
                    else:
                        ids.append(str(value))
                id_counts[cls] = len(set(ids))
                id_dupes += sorted({i for i in ids if ids.count(i) > 1})
            add("R-id-present", "every exact-count assembly root carries component_instance_id", not id_missing, f"{len(id_missing)} missing: " + "; ".join(id_missing[:3]) if id_missing else "all present")
            add("R-id-unique", "component instance ids are unique across roots", not id_dupes, "; ".join(id_dupes[:4]) if id_dupes else "unique")
            split_bad = {cls: f"{n} ids for {exact[cls]} required" for cls, n in id_counts.items() if n != int(exact[cls])}
            add("R-id-count", "unique instance ids equal the required physical count per class (a split or merged component changes the count)", not split_bad, str(split_bad) if split_bad else "counts exact")
            seg_mat_regex = re.compile(os.environ.get("DTKIT_SEGMENT_MATERIAL_REGEX", "mirror_blinn"), re.I)
            seg_bad = []
            for root in labeled_roots(prims, "primary_mirror_segment"):
                for prim in Usd.PrimRange(root):
                    if prim.IsA(UsdGeom.Mesh):
                        bound = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
                        bound_name = bound.GetPrim().GetName() if bound else ""
                        if not seg_mat_regex.search(bound_name):
                            seg_bad.append(f"{prim.GetName()} binds {bound_name or 'nothing'}")
            add("R-segmat", f"every mirror-segment mesh binds the anchoring mirror material ({seg_mat_regex.pattern})", not seg_bad, "; ".join(seg_bad[:3]) if seg_bad else "anchored")
            uv_missing = [p.GetName() for p in prims if p.IsA(UsdGeom.Mesh) and UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0] and not UsdGeom.PrimvarsAPI(p).HasPrimvar("st")]
            add("R-uv", "every material-bound mesh carries the st primvar", not uv_missing, f"{len(uv_missing)} missing: " + "; ".join(uv_missing[:3]) if uv_missing else "all bound meshes carry st")
            linear_exts = tuple(e.strip().lower() for e in os.environ.get("DTKIT_LINEAR_TEXTURE_EXTS", ".exr,.hdr").split(","))
            cs_bad = []
            for prim in prims:
                if prim.GetTypeName() != "Shader":
                    continue
                shader = UsdShade.Shader(prim)
                if shader.GetIdAttr().Get() != "UsdUVTexture":
                    continue
                file_input = shader.GetInput("file")
                asset = file_input.Get() if file_input else None
                cs_input = shader.GetInput("sourceColorSpace")
                cs_value = str(cs_input.Get()) if cs_input and cs_input.Get() else "auto"
                if asset and str(asset.path).lower().endswith(linear_exts) and cs_value == "sRGB":
                    cs_bad.append(f"{prim.GetPath()} reads {asset.path} as sRGB")
            add("R-colorspace", "no scene-linear texture is declared sRGB", not cs_bad, "; ".join(cs_bad[:3]) if cs_bad else "colour spaces consistent with extensions")
            class_names = [c["class"] for c in contract["components"]]
            class_dupes = sorted({c for c in class_names if class_names.count(c) > 1})
            add("R-classes-unique", "contract component classes are unique", not class_dupes, "; ".join(class_dupes) if class_dupes else f"{len(class_names)} unique classes")
            arcs = unresolved_composition(stage)'''
sub(37, "            arcs = unresolved_composition(stage)", NEW_CHECKS)

OLD_SIDECAR = '''            sidecar_missing = [p.name for p in render_pngs if not Path(str(p) + ".sidecar.json").exists()]
            sidecar_bad = []
            content_fail = []
            required_fields = ("run_id", "created_utc")
            for png in render_pngs:
                sc_path = Path(str(png) + ".sidecar.json")
                if not sc_path.exists():
                    continue
                sc = json.loads(sc_path.read_text())
                if any(field not in sc for field in required_fields):
                    sidecar_bad.append(png.name)
                data = sc.get("data", {})
                if not (data.get("content_ok", False) or data.get("gates_ok", False)):
                    content_fail.append(png.name)'''
NEW_SIDECAR = '''            sidecar_missing = [p.name for p in render_pngs if not Path(str(p) + ".sidecar.json").exists()]
            sidecar_bad = []
            content_fail = []
            sidecar_stale, sidecar_foreign, sidecar_hash_bad = [], [], []
            expected_param_hash = os.environ.get("DTKIT_EXPECTED_PARAM_HASH", "")
            expected_run_id = os.environ.get("DTKIT_EXPECTED_RUN_ID", "")
            required_fields = ("run_id", "created_utc")
            for png in render_pngs:
                sc_path = Path(str(png) + ".sidecar.json")
                if not sc_path.exists():
                    continue
                sc = json.loads(sc_path.read_text())
                if any(field not in sc for field in required_fields):
                    sidecar_bad.append(png.name)
                data = sc.get("data", {})
                if not (data.get("content_ok", False) or data.get("gates_ok", False)):
                    content_fail.append(png.name)
                if expected_param_hash and sc.get("parameter_hash") and sc["parameter_hash"] != expected_param_hash:
                    sidecar_stale.append(png.name)
                if expected_run_id and sc.get("run_id") and sc["run_id"] != expected_run_id:
                    sidecar_foreign.append(png.name)
                recorded_sha = sc.get("image_sha256", "")
                if recorded_sha and recorded_sha != sha256_file(png):
                    sidecar_hash_bad.append(png.name)
            add("R-sidecar-current", "every sidecar carries this run's configuration hash and run id (stale or foreign-run evidence fails)", not sidecar_stale and not sidecar_foreign, f"{len(sidecar_stale)} stale hash, {len(sidecar_foreign)} foreign run")
            add("R-render-hash", "every sidecar-recorded image hash matches its file", not sidecar_hash_bad, f"{len(sidecar_hash_bad)} mismatched: " + "; ".join(sidecar_hash_bad[:3]) if sidecar_hash_bad else "hashes verified")
            ckpt_bad = []
            for state_path in (sorted(Path(renders_dir).glob("*.state.json")) if renders_dir and Path(renders_dir).exists() else []):
                state = json.loads(state_path.read_text())
                if state.get("status") == "done":
                    for rel, digest in state.get("outputs", {}).items():
                        out_file = Path(renders_dir) / rel
                        if not out_file.exists() or sha256_file(out_file) != digest:
                            ckpt_bad.append(f"{state_path.name}:{rel}")
            add("R-checkpoint", "every checkpoint marked done has all outputs present at their recorded hashes", not ckpt_bad, "; ".join(ckpt_bad[:3]) if ckpt_bad else "checkpoints consistent")'''
sub(37, OLD_SIDECAR, NEW_SIDECAR)

# ---------------- controls (cell 38) ----------------
sub(38,
    '''    dtkit_env = dict(os.environ)
    dtkit_env["DTKIT_ORIGIN_MARGIN_FRAC"] = str(ORIGIN_MARGIN_FRAC)
    dtkit_env["DTKIT_SCALE_TOL_FRAC"] = str(SCALE_TOL_FRAC)''',
    '''    dtkit_env = dict(os.environ)
    dtkit_env["DTKIT_ORIGIN_MARGIN_FRAC"] = str(ORIGIN_MARGIN_FRAC)
    dtkit_env["DTKIT_SCALE_TOL_FRAC"] = str(SCALE_TOL_FRAC)
    dtkit_env["DTKIT_EXPECTED_PARAM_HASH"] = CONFIG_HASH
    dtkit_env["DTKIT_EXPECTED_RUN_ID"] = RUN_ID''')

OLD_COMPONENT = '''    def component(name, cls, size, offset, bind=True):
        root = UsdGeom.Xform.Define(stage, f"/World/{name}")
        UsdGeom.XformCommonAPI(root.GetPrim()).SetTranslate(Gf.Vec3d(*[v * scale for v in offset]))
        root.GetPrim().CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(cls)
        cube = UsdGeom.Cube.Define(stage, f"/World/{name}/geo")
        cube.CreateSizeAttr(size * scale)
        if bind:
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(mat)
        return root'''
NEW_COMPONENT = '''    mirror_mat = UsdShade.Material.Define(stage, "/World/Materials/mirror_blinn_control")
    mirror_pbr = UsdShade.Shader.Define(stage, "/World/Materials/mirror_blinn_control/pbr")
    mirror_pbr.CreateIdAttr("UsdPreviewSurface")
    mirror_mat.CreateSurfaceOutput().ConnectToSource(mirror_pbr.ConnectableAPI(), "surface")
    if tag == "wrong_texture_colorspace":
        tex = UsdShade.Shader.Define(stage, "/World/Materials/ControlMat/tex")
        tex.CreateIdAttr("UsdUVTexture")
        exr_ref = CONTROLS_DIR / "control_linear.exr"
        tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(exr_ref.name)
        tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")

    def component(name, cls, size, offset, bind=True, instance_id=None, material=None, with_uv=True):
        root = UsdGeom.Xform.Define(stage, f"/World/{name}")
        UsdGeom.XformCommonAPI(root.GetPrim()).SetTranslate(Gf.Vec3d(*[v * scale for v in offset]))
        root.GetPrim().CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set(cls)
        if instance_id:
            root.GetPrim().CreateAttribute("component_instance_id", Sdf.ValueTypeNames.String).Set(instance_id)
        cube = UsdGeom.Cube.Define(stage, f"/World/{name}/geo")
        cube.CreateSizeAttr(size * scale)
        if with_uv:
            UsdGeom.PrimvarsAPI(cube.GetPrim()).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray).Set([(0, 0), (1, 0), (1, 1), (0, 1)])
        if bind:
            UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material or mat)
        return root'''
sub(38, OLD_COMPONENT, NEW_COMPONENT)

OLD_STAGEBUILD = '''    seg_count = SEGMENTS_REQUIRED - 1 if tag == "missing_mirror_segment" else SEGMENTS_REQUIRED
    seg_w = PRIMARY_MIRROR_M / SEGMENTS_REQUIRED
    xs = np.linspace(-(PRIMARY_MIRROR_M - seg_w) / 2, (PRIMARY_MIRROR_M - seg_w) / 2, seg_count)
    for k, x in enumerate(xs):
        cls = "primary_mirror_segment,jwst" if (tag == "compound_label" and k == 0) else "primary_mirror_segment"
        root = component(f"Segment{k:02d}", cls, seg_w, (float(x), 0.0, 2.0), bind=not (tag == "missing_material" and k == 0))
        if tag == "duplicate_mirror_assembly" and k == 0:
            nested = UsdGeom.Xform.Define(stage, f"/World/Segment00/NestedDuplicate")
            nested.GetPrim().CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set("primary_mirror_segment")
    for k in range(SUNSHIELD_LAYERS_REQUIRED):
        z = 0.0 if tag == "collapsed_sunshield_layers" else -1.0 - 0.2 * k
        layer = component(f"ShieldLayer{k}", "sunshield_layer", 0.4, (0.0, 0.0, z))
        geo = UsdGeom.Cube(stage.GetPrimAtPath(f"/World/ShieldLayer{k}/geo"))
        UsdGeom.XformCommonAPI(geo.GetPrim()).SetScale(Gf.Vec3f(SUNSHIELD_LENGTH_M / 0.4, SUNSHIELD_WIDTH_M / 0.4, 0.05 / 0.4))'''
NEW_STAGEBUILD = '''    if tag == "anisotropic_scale":
        UsdGeom.XformCommonAPI(world.GetPrim()).SetScale(Gf.Vec3f(1.0, 1.0, 1.0 + SCALE_TOL_FRAC * 6))
    seg_count = SEGMENTS_REQUIRED - 1 if tag == "missing_mirror_segment" else SEGMENTS_REQUIRED
    seg_w = PRIMARY_MIRROR_M / SEGMENTS_REQUIRED
    xs = np.linspace(-(PRIMARY_MIRROR_M - seg_w) / 2, (PRIMARY_MIRROR_M - seg_w) / 2, seg_count)
    for k, x in enumerate(xs):
        cls = "primary_mirror_segment,jwst" if (tag == "compound_label" and k == 0) else "primary_mirror_segment"
        seg_id = None if (tag == "missing_instance_id" and k == 0) else (f"segment_{0:02d}" if (tag == "duplicate_instance_id" and k == 1) else f"segment_{k:02d}")
        seg_material = mat if (tag == "wrong_material_subset" and k == 0) else mirror_mat
        root = component(f"Segment{k:02d}", cls, seg_w, (float(x), 0.0, 2.0), bind=not (tag == "missing_material" and k == 0),
                         instance_id=seg_id, material=seg_material, with_uv=not (tag == "missing_uvs" and k == 0))
        if tag == "duplicate_mirror_assembly" and k == 0:
            nested = UsdGeom.Xform.Define(stage, f"/World/Segment00/NestedDuplicate")
            nested.GetPrim().CreateAttribute("semantic:class", Sdf.ValueTypeNames.String).Set("primary_mirror_segment")
        if tag == "handedness_flip" and k == 0:
            UsdGeom.XformCommonAPI(root.GetPrim()).SetScale(Gf.Vec3f(-1.0, 1.0, 1.0))
        if tag == "quaternion_order" and k == 0:
            UsdGeom.Xformable(root.GetPrim()).AddOrientOp().Set(Gf.Quatf(0.6, 0.6, 0.6, 0.6))
    if tag == "split_instance":
        component("Segment00Split", "primary_mirror_segment", seg_w, (float(xs[0]), 0.0, 2.0), instance_id=f"segment_{SEGMENTS_REQUIRED:02d}", material=mirror_mat)
    for k in range(SUNSHIELD_LAYERS_REQUIRED):
        z = 0.0 if tag == "collapsed_sunshield_layers" else -1.0 - 0.2 * k
        offset = (0.0, -1.0 - 0.2 * k, -1.0) if tag == "wrong_axis_mapping" else (0.0, 0.0, z)
        layer = component(f"ShieldLayer{k}", "sunshield_layer", 0.4, offset, instance_id=f"layer_{k + 1:02d}")
        geo = UsdGeom.Cube(stage.GetPrimAtPath(f"/World/ShieldLayer{k}/geo"))
        UsdGeom.XformCommonAPI(geo.GetPrim()).SetScale(Gf.Vec3f(SUNSHIELD_LENGTH_M / 0.4, SUNSHIELD_WIDTH_M / 0.4, 0.05 / 0.4))'''
sub(38, OLD_STAGEBUILD, NEW_STAGEBUILD)

sub(38,
    '''    stage.GetRootLayer().subLayerPaths.append("does_not_exist_control.usda" if tag == "missing_sublayer" else control_overlay.name)''',
    '''    if tag in ("wrong_child_meters_per_unit", "wrong_child_up_axis"):
        bad_sub = CONTROLS_DIR / f"control_sublayer_{tag}.usda"
        bad_stage = Usd.Stage.CreateNew(str(bad_sub)) if not bad_sub.exists() else Usd.Stage.Open(str(bad_sub))
        if tag == "wrong_child_meters_per_unit":
            UsdGeom.SetStageMetersPerUnit(bad_stage, METERS_PER_UNIT_REQUIRED * 100)
            UsdGeom.SetStageUpAxis(bad_stage, up_ok)
        else:
            UsdGeom.SetStageMetersPerUnit(bad_stage, METERS_PER_UNIT_REQUIRED)
            UsdGeom.SetStageUpAxis(bad_stage, up_bad)
        bad_stage.GetRootLayer().Save()
        stage.GetRootLayer().subLayerPaths.append(bad_sub.name)
    else:
        stage.GetRootLayer().subLayerPaths.append("does_not_exist_control.usda" if tag == "missing_sublayer" else control_overlay.name)''')

# Base sidecars carry the verifiable image hash; defective render sets are authored per sidecar defect class.
sub(38,
    '''        sidecar = {"run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": CONFIG_HASH, "data": {"content_ok": True, "note": "synthetic release-control render evidence"}}
        if not (d == control_renders_bad and k == 0):
            (d / f"control_render_{k}.png.sidecar.json").write_text(json.dumps(sidecar, indent=2))''',
    '''        sidecar = {"run_id": RUN_ID, "created_utc": utc_now(), "parameter_hash": CONFIG_HASH, "image_sha256": hashlib.sha256((d / f"control_render_{k}.png").read_bytes()).hexdigest(),
                   "data": {"content_ok": True, "note": "synthetic release-control render evidence"}}
        if not (d == control_renders_bad and k == 0):
            (d / f"control_render_{k}.png.sidecar.json").write_text(json.dumps(sidecar, indent=2))

def author_control_renders(defect):
    """Author one defective copy of the compliant render evidence: stale configuration hash, foreign run id, image hash mismatch, or a completed checkpoint whose output is gone."""
    d = DIR_AUDIT / f"release_control_renders_{defect}"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    for k in range(min_renders_required):
        src = control_renders_ok / f"control_render_{k}.png"
        (d / src.name).write_bytes(src.read_bytes())
        sidecar = json.loads((control_renders_ok / f"{src.name}.sidecar.json").read_text())
        if defect == "stale_sidecar_hash":
            sidecar["parameter_hash"] = "f" * 64
        elif defect == "foreign_run_artifact":
            sidecar["run_id"] = "20990101T000000Z_full"
        elif defect == "render_hash_mismatch":
            sidecar["image_sha256"] = "0" * 64
        (d / f"{src.name}.sidecar.json").write_text(json.dumps(sidecar, indent=2))
    if defect == "partial_checkpoint_complete":
        (d / "frame_000.state.json").write_text(json.dumps({"status": "done", "param_hash": CONFIG_HASH, "outputs": {"rgb_f000.npy": "0" * 64}}, indent=2))
    return d''')

# The control loop covers stage, sublayer, render, manifest, and contract defect classes, and the expected diagnostics spool into a control report instead of the export.
OLD_LOOP = '''NEGATIVE_CONTROL_TAGS = ["missing_mirror_segment", "duplicate_mirror_assembly", "collapsed_sunshield_layers", "wrong_up_axis", "wrong_scale",
                         "missing_sublayer", "broken_reference", "missing_material", "compound_label", "missing_render_sidecar"]
negative_rows = []
for tag in NEGATIVE_CONTROL_TAGS:
    stage_path = base_path if tag == "missing_render_sidecar" else author_release_control(tag)
    renders = control_renders_bad if tag == "missing_render_sidecar" else control_renders_ok
    ctl_exit, ctl_verdict, ctl_df = run_dtkit(stage_path, contract_path, f"release_control_{tag}", "release", renders_dir=renders, manifest_csv=control_manifest)
    failing = ctl_df[ctl_df["result"] == "fail"]["check_id"].to_arrow().to_pylist()
    negative_rows.append({"control": tag, "exit": ctl_exit, "verdict": ctl_verdict, "failing_checks": ", ".join(failing[:4])})
    assert ctl_exit != 0 and ctl_verdict == "fail", f"release negative control {tag} failed to fail (exit {ctl_exit}); the release profile does not discriminate this defect"
negative_df = cudf.DataFrame(negative_rows)'''
NEW_LOOP = '''NEGATIVE_CONTROL_TAGS = ["missing_mirror_segment", "duplicate_mirror_assembly", "collapsed_sunshield_layers", "wrong_up_axis", "wrong_scale",
                         "missing_sublayer", "broken_reference", "missing_material", "compound_label", "missing_render_sidecar",
                         "anisotropic_scale", "wrong_child_meters_per_unit", "wrong_child_up_axis", "wrong_axis_mapping", "handedness_flip",
                         "quaternion_order", "duplicate_instance_id", "missing_instance_id", "split_instance", "wrong_material_subset",
                         "missing_uvs", "wrong_texture_colorspace", "stale_sidecar_hash", "render_hash_mismatch", "foreign_run_artifact",
                         "partial_checkpoint_complete", "manifest_missing_license", "duplicate_class_contract"]
RENDER_DEFECT_TAGS = ("stale_sidecar_hash", "render_hash_mismatch", "foreign_run_artifact", "partial_checkpoint_complete", "missing_render_sidecar")
bad_manifest = DIR_AUDIT / "release_control_manifest_missing_license.csv"
bad_manifest.write_text("src,dst,src_sha256,dst_sha256,source_url,license\\ncontrol.iff,control.png,{h},{h},https://example.nasa.gov/control,\\n".format(h="0" * 64))
dup_contract = json.loads(json.dumps(scene_contract))
dup_contract["components"].append(dict(dup_contract["components"][0]))
dup_contract_path = DIR_REPORTS / "contract_duplicate_class_control.yaml"
atomic_write_text(dup_contract_path, yaml.safe_dump(dup_contract, sort_keys=False))
negative_rows = []
expected_diagnostics = []
for tag in NEGATIVE_CONTROL_TAGS:
    contract_file = dup_contract_path if tag == "duplicate_class_contract" else contract_path
    manifest = bad_manifest if tag == "manifest_missing_license" else control_manifest
    if tag == "missing_render_sidecar":
        stage_path, renders = base_path, control_renders_bad
    elif tag in RENDER_DEFECT_TAGS:
        stage_path, renders = base_path, author_control_renders(tag)
    elif tag in ("manifest_missing_license", "duplicate_class_contract"):
        stage_path, renders = base_path, control_renders_ok
    else:
        with usd_diagnostic_capture(expected_diagnostics):
            stage_path = author_release_control(tag)
        renders = control_renders_ok
    with usd_diagnostic_capture(expected_diagnostics):
        ctl_exit, ctl_verdict, ctl_df = run_dtkit(stage_path, contract_file, f"release_control_{tag}", "release", renders_dir=renders, manifest_csv=manifest)
    failing = ctl_df[ctl_df["result"] == "fail"]["check_id"].to_arrow().to_pylist()
    negative_rows.append({"control": tag, "exit": ctl_exit, "verdict": ctl_verdict, "failing_checks": ", ".join(failing[:4])})
    assert ctl_exit != 0 and ctl_verdict == "fail", f"release negative control {tag} failed to fail (exit {ctl_exit}); the release profile does not discriminate this defect"
diagnostics_path = DIR_AUDIT / "expected_control_diagnostics.txt"
atomic_write_text(diagnostics_path, "\\n".join(expected_diagnostics) + "\\n" if expected_diagnostics else "no diagnostics captured\\n")
record_artifact(diagnostics_path, sources=[dtkit_path], note="expected OpenUSD diagnostics from deliberately broken controls, spooled out of the primary export")
negative_df = cudf.DataFrame(negative_rows)'''
sub(38, OLD_LOOP, NEW_LOOP)

# The base authoring must also be diagnostics-quiet and the observation counts update themselves (they interpolate lengths already).
sub(38,
    'base_path = author_release_control("")',
    'with usd_diagnostic_capture(expected_base_diagnostics := []):\n    base_path = author_release_control("")')

# ---------------- compute figure order (cell 68, finding 23) ----------------
sub(68,
    '    "samples": ("ts", "count"),',
    '    "samples": ("ts", "count"),\n    "phase_start_ts": ("ts", "min"),')
sub(68,
    'agg = telemetry_df.groupby("phase").agg(**agg_spec).reset_index().sort_values("phase")',
    'agg = telemetry_df.groupby("phase").agg(**agg_spec).reset_index().sort_values("phase_start_ts")')

p.write_text(json.dumps(nb, indent=1, sort_keys=True, ensure_ascii=False) + "\n")
print("findings 10 and 23 applied")
