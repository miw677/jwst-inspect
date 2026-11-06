"""Christian's geometric and accepted coverage on our viewpoint atlas, so our viewpoint policies are scored by the rule
his camera-navigation missions are scored by (Gwen, 2026-11-06: "comparing the policies the same way").

His rule, read from his camera-nav kit (the o2 directory) and never retyped: evaluation/protocol-full-v2-truth-
warmup2.json (useful_sample and mission), resources/live-nav-mission200-assets-v1/atlas/config.json (view_quality and
the external directions), and the way evaluation/capture.py and scoring.py count a capture's samples:
- a sample counts for geometric coverage in a capture when it is external (a free-space ray leaves it in at least one
  of the external directions), lies inside the image with the edge margin, faces the camera within the incidence
  limit (either face), resolves at the ground-sample-distance limit or finer (range over the smaller focal length in
  pixels times the incidence cosine), is not occluded (the first surface along the camera ray lies within the ray
  tolerance of it), and the capture held still for the dwell;
- it counts for accepted coverage when, in addition, his frozen RGB assessor (runtime/native63-working-v1/campaign/
  feedback/quality.py, loaded from the kit and checked against its frozen hash) finds local structure at it in that
  capture's image;
- a component's coverage is the area of the union over the mission's captures over the component's external area; a
  component is met when both ledgers reach their targets.

On our atlas every view an episode takes is a capture held at its pose: the episodes have no dynamics, and a flight's
hold is the flight's to check, so the dwell holds at every view here. Our samples join his four components by the
scene part they lie on, with his atlas's own path prefixes (resources/live-nav-mission200-assets-v1/atlas/atlas.json):
Group 1's scene names its top-level parts as his does (PrimaryMirror, Sunshield, Bus, ...), and each of our samples
carries the mesh of its triangle. Samples on parts outside his components (thermal blankets, star trackers,
propulsion, baffles) count in neither ledger, as in his missions; every part still occludes.

The build composes the pinned scene (a python with pxr), checks that it reproduces the atlas truth exactly, and
writes EVIDENCE.npz: per atlas view the geometric mask and, per image variant, the accepted mask, with every input's
hash, the agreement with the atlas truth's own visibility, and (with --pred-model) how often a sample projects onto
its own family in that model's predicted masks, which checks the camera model against the images.

--external-directions N tests externality along N Fibonacci directions instead of the kit's (42). His count misses
narrow openings: on the JWST scene 53 of the 2,997 samples on his components (2.3 % more area) have no free ray in
his 42 directions, yet every one of them is in view, within his incidence and ground-sample limits, from the mission's
standoff band with the camera aimed at it (Gwen, 2026-11-06: "if we can image it, but the current thing defines it so
we cant, please update those definitions instead of removing those from possible coverage"). With 4,096 every sample
on his components is external, so the denominator is all of their area; the default keeps his count, so his missions'
numbers stay comparable. The evidence records the count used.

    python -m autonomous.viewpoint_policy.inspection build OUT.npz --truth TRUTH.npz --atlas-dir DIR --kit O2
        [--variants raster rt pt] [--workers 8] [--views D] [--pred-model base120_s50] [--external-directions N]
A python with pxr, numpy and Pillow (the Isaac Lab environment), a CPU job: about a minute to compose the scene, then
the masks.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np

from autonomous.viewpoint_policy.atlas import CLASSES, Atlas


PROTOCOL = "evaluation/protocol-full-v2-truth-warmup2.json"
ATLAS_CONFIG = "resources/live-nav-mission200-assets-v1/atlas/config.json"
ATLAS_COMPONENTS = "resources/live-nav-mission200-assets-v1/atlas/atlas.json"
SCENE_ROOT = "/World/"                                  # his prefixes are absolute; our mesh paths start at the part
ASSESSOR = "runtime/native63-working-v1/campaign/feedback/quality.py"
ASSESSOR_SHA256 = "9d538b28a2e09825d8388e0c6b9e3c8012ea0a1fb3155fc9d404af749c1e6069"   # the file his evaluator loads
VARIANTS = ("raster", "rt", "pt")
EXTERNAL_REACH_M = 500.0


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ========================================================================================================
# HIS RULE
# ========================================================================================================
@dataclass(frozen=True)
class InspectionRule:
    """His useful-sample rule and the two ledgers' targets, as the kit states them."""

    min_incidence_cos: float
    max_gsd_m: float
    min_dwell_s: float
    edge_margin_fraction: float
    ray_tolerance_m: float
    external_directions: int
    components: tuple[str, ...]
    targets: dict = field(default_factory=dict)       # {component: {"geometric_fraction", "accepted_fraction"}}
    prefixes: dict = field(default_factory=dict)      # {component: scene-part path prefixes}

    @classmethod
    def from_kit(cls, kit: Path) -> tuple["InspectionRule", dict]:
        """(rule, {kit file: sha256}) from the protocol, the atlas configuration and the atlas components of his
        kit."""
        kit = Path(kit)
        protocol = json.loads((kit / PROTOCOL).read_text(encoding="utf-8"))
        config = json.loads((kit / ATLAS_CONFIG).read_text(encoding="utf-8"))
        atlas = json.loads((kit / ATLAS_COMPONENTS).read_text(encoding="utf-8"))
        useful, mission, view = protocol["useful_sample"], protocol["mission"], config["view_quality"]
        if (useful["min_incidence_cos"] != view["min_incidence_cos"]
                or useful["max_gsd_m"] != view["max_ground_sample_distance_m"]):
            raise ValueError("The protocol's useful sample and the atlas's view quality disagree")
        if not (useful.get("requires_external_sample") and useful.get("requires_truth_visibility")
                and useful.get("requires_rgb_quality_acceptance")):
            raise ValueError("The protocol's useful-sample requirements are not the ones this rule implements")
        components = tuple(mission["target_components"])
        targets = {name: {key: float(value) for key, value in mission["component_targets"][name].items()}
                   for name in components}
        prefixes = {row["id"]: tuple(row["path_prefixes"]) for row in atlas["components"]}
        if tuple(prefixes) != components or any(not p.startswith(SCENE_ROOT) for v in prefixes.values() for p in v):
            raise ValueError("His atlas's components are not the protocol's target components under /World/")
        rule = cls(float(useful["min_incidence_cos"]), float(useful["max_gsd_m"]), float(useful["min_dwell_s"]),
                   float(view["edge_margin_fraction"]), float(view["ray_tolerance_m"]),
                   int(config["external_visibility_directions"]), components, targets, prefixes)
        return rule, {name: sha256_file(kit / name) for name in (PROTOCOL, ATLAS_CONFIG, ATLAS_COMPONENTS, ASSESSOR)}


def geometric_mask(points, normals, external, origin, rotation, camera: dict, rule: InspectionRule, clear):
    """(S,) samples one capture counts for geometric coverage: his capture rule (geometry.visibility_mask with the
    atlas's view quality, external samples only) at the camera position origin and the camera-to-world rotation
    (camera -Z forward, +Y up). clear(origin, targets) is the scene's unobstructed-segment test; each target stops
    the ray tolerance short of its sample, so a surface less than the tolerance in front of a sample does not hide it,
    as his first-hit rule allows."""
    points, normals = np.asarray(points, dtype=float), np.asarray(normals, dtype=float)
    delta = points - np.asarray(origin, dtype=float)
    distance = np.linalg.norm(delta, axis=1)
    direction = delta / np.maximum(distance[:, None], 1e-12)
    local = delta @ np.asarray(rotation, dtype=float)
    z = -local[:, 2]
    safe = np.maximum(z, 1e-10)
    u = camera["fx"] * local[:, 0] / safe + camera["width"] / 2
    v = -camera["fy"] * local[:, 1] / safe + camera["height"] / 2
    margin = rule.edge_margin_fraction
    incidence = np.abs((normals * direction).sum(1))
    gsd = distance / (min(camera["fx"], camera["fy"]) * np.maximum(incidence, 1e-10))
    eligible = ((z > 0) & (u >= margin * camera["width"]) & (u < (1 - margin) * camera["width"])
                & (v >= margin * camera["height"]) & (v < (1 - margin) * camera["height"])
                & (incidence >= rule.min_incidence_cos) & (gsd <= rule.max_gsd_m) & np.asarray(external, dtype=bool))
    selected = np.flatnonzero(eligible)
    if len(selected):
        targets = points[selected] - direction[selected] * rule.ray_tolerance_m
        eligible[selected] = clear(np.asarray(origin, dtype=float), targets)
    return eligible


def external_mask(points, clear, count: int, reach_m: float = EXTERNAL_REACH_M) -> np.ndarray:
    """(S,) samples from which a free-space ray leaves the target in at least one of count Fibonacci directions: his
    atlas's denominator ("free-space ray in at least one independent Fibonacci direction")."""
    from autonomous.environment.flight_math import fibonacci_sphere

    points = np.asarray(points, dtype=float)
    external = np.zeros(len(points), dtype=bool)
    for direction in np.asarray(fibonacci_sphere(count), dtype=float):
        todo = np.flatnonzero(~external)
        if not len(todo):
            break
        external[todo] = clear(points[todo], points[todo] + reach_m * direction)
    return external


def load_assessor(kit: Path, expected_sha256: str = ASSESSOR_SHA256):
    """His RGB assessor module from the kit, refused unless it is the frozen file his evaluator loads."""
    path = Path(kit) / ASSESSOR
    digest = sha256_file(path)
    if digest != expected_sha256:
        raise ValueError(f"{path} has sha256 {digest}, not the frozen assessor {expected_sha256}")
    spec = importlib.util.spec_from_file_location("christian_rgb_quality", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def intrinsics(camera: dict) -> dict:
    """His intrinsics dictionary for our ideal pinhole camera (principal point at the image centre)."""
    return {"fx": float(camera["fx"]), "fy": float(camera["fy"]), "cx": camera["width"] / 2,
            "cy": camera["height"] / 2, "width": int(camera["width"]), "height": int(camera["height"])}


def accepted_mask(assessor, rgb, origin, rotation, camera, points, normals, groups, weights, geometric,
                  components, *, capture_id: str, view: int, png_sha256: str | None = None):
    """((S,) accepted, (S,) reason codes): his assessor on one capture's image, given its geometric mask."""
    rgb = np.asarray(rgb)
    if rgb.ndim == 3 and rgb.shape[2] == 4:
        rgb = rgb[..., :3]
    result = assessor.assess_capture_detailed(
        np.ascontiguousarray(rgb, dtype=np.uint8), camera_position_m=np.asarray(origin, dtype=float),
        camera_rotation=np.asarray(rotation, dtype=float), intrinsics=intrinsics(camera),
        sample_positions_m=np.asarray(points, dtype=float), sample_groups=np.asarray(groups, dtype=np.int64),
        sample_weights_m2=np.asarray(weights, dtype=float), geometric_mask=np.asarray(geometric, dtype=bool),
        component_ids=list(components), capture_id=capture_id, t_s=0.0, view_id=int(view),
        source_png_sha256=png_sha256, sample_normals=np.asarray(normals, dtype=float))
    return result["arrays"]["accepted_mask"].astype(bool), result["arrays"]["reason"]


# ========================================================================================================
# THE EVIDENCE THE EPISODES READ
# ========================================================================================================
@dataclass
class InspectionEvidence:
    """Per atlas view, the samples a capture there counts for each of his ledgers, and his component ledger."""

    directions: np.ndarray            # (D, 3): the atlas's directions, to check the pairing
    sample_region: np.ndarray         # (S,): the atlas's family of each sample, to check the pairing
    component: np.ndarray             # (S,) index into components; -1 for a part outside them (no ledger)
    components: tuple[str, ...]
    area_m2: np.ndarray               # (S,) the area each sample stands for
    external: np.ndarray              # (S,) bool
    geometric: np.ndarray             # (D, S) bool
    accepted: dict                    # {variant: (D, S) bool}, each within geometric
    targets: dict                     # {component: {"geometric_fraction", "accepted_fraction"}}
    provenance: dict = field(default_factory=dict)

    def __post_init__(self):
        d, s = len(self.directions), len(self.sample_region)
        self.component = np.asarray(self.component, dtype=np.int64)
        self.external = np.asarray(self.external, dtype=bool)
        self.geometric = np.asarray(self.geometric, dtype=bool)
        self.area_m2 = np.asarray(self.area_m2, dtype=float)
        if self.geometric.shape != (d, s) or self.component.shape != (s,) or self.external.shape != (s,) \
                or self.area_m2.shape != (s,):
            raise ValueError("Inspection evidence arrays do not match its directions and samples")
        if not np.isin(self.component, range(-1, len(self.components))).all():
            raise ValueError("A sample's component must be one of the components or -1")
        if bool((self.geometric & ~(self.external & (self.component >= 0))[None]).any()):
            raise ValueError("Only external samples of a component can count for geometric coverage")
        for variant, mask in self.accepted.items():
            mask = np.asarray(mask, dtype=bool)
            if mask.shape != (d, s) or bool((mask & ~self.geometric).any()):
                raise ValueError(f"Accepted samples of {variant!r} must be (D, S) and within the geometric ones")
            self.accepted[variant] = mask
        if set(self.targets) != set(self.components):
            raise ValueError("Every component needs its targets")
        if np.any(self.component_area() <= 0):
            raise ValueError("Every component needs external area")

    def component_area(self) -> np.ndarray:
        """(C,) external area of each component, his denominator."""
        inside = self.component >= 0
        return np.bincount(self.component[inside], weights=(self.area_m2 * self.external)[inside],
                           minlength=len(self.components))

    def weights(self) -> np.ndarray:
        """(S, C): a sample's share of its component's external area (0 off its component, when internal and on a
        part outside the components)."""
        weights = np.zeros((len(self.component), len(self.components)))
        inside = np.flatnonzero(self.component >= 0)
        weights[inside, self.component[inside]] = (self.area_m2 * self.external)[inside]
        return weights / self.component_area()[None]

    def ledger(self, geometric, accepted) -> dict:
        """One episode's columns from its per-component fractions: both ledgers, their means over the components,
        and the components that meet both targets."""
        met = [geometric[c] >= self.targets[name]["geometric_fraction"]
               and accepted[c] >= self.targets[name]["accepted_fraction"] for c, name in enumerate(self.components)]
        return {"geometric_coverage": float(np.mean(geometric)), "accepted_coverage": float(np.mean(accepted)),
                **{f"geometric_{name}": float(geometric[c]) for c, name in enumerate(self.components)},
                **{f"accepted_{name}": float(accepted[c]) for c, name in enumerate(self.components)},
                "targets_met": int(sum(met)), "all_targets_met": int(all(met))}

    def check_atlas(self, atlas: Atlas) -> None:
        if (np.asarray(atlas.directions).shape != self.directions.shape
                or not np.allclose(atlas.directions, self.directions, atol=1e-9)
                or not np.array_equal(atlas.sample_region, self.sample_region)):
            raise ValueError("The inspection evidence was built for another atlas (directions or samples differ)")

    def save(self, path: Path) -> None:
        payload = json.dumps({**self.provenance, "components": list(self.components), "targets": self.targets},
                             sort_keys=True).encode("utf-8")
        arrays = {"directions": self.directions, "sample_region": self.sample_region, "component": self.component,
                  "area_m2": self.area_m2, "external": self.external, "geometric": self.geometric,
                  **{f"accepted__{v}": m for v, m in self.accepted.items()},
                  "meta": np.frombuffer(payload, dtype=np.uint8)}
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        temporary = Path(path).with_name(Path(path).name + ".tmp.npz")
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)

    @classmethod
    def load(cls, path: Path) -> "InspectionEvidence":
        with np.load(path, allow_pickle=False) as data:
            meta = json.loads(bytes(data["meta"]).decode("utf-8"))
            accepted = {key.split("__", 1)[1]: data[key] for key in data.files if key.startswith("accepted__")}
            evidence = cls(data["directions"], data["sample_region"], data["component"], tuple(meta["components"]),
                           data["area_m2"], data["external"], data["geometric"], accepted, meta["targets"],
                           {k: v for k, v in meta.items() if k not in ("components", "targets")})
        evidence.provenance.update(file=str(Path(path).resolve()), sha256=sha256_file(path))
        return evidence


# ========================================================================================================
# BUILD (pxr, the kit and the atlas images)
# ========================================================================================================
def image_path(atlas_dir: Path, variant: str, pose: int) -> Path:
    """The atlas image a variant's features were computed from (build_atlas_features' layout)."""
    if variant == "raster":
        return Path(atlas_dir) / "raster_nominal" / f"frame_{pose:06d}" / "rgb_raster_dr01.png"
    if variant in ("rt", "pt"):
        return Path(atlas_dir) / "rtx" / variant / f"pose_{pose:04d}.png"
    raise ValueError(f"No atlas images for variant {variant!r}")


def sample_parts(geometry) -> tuple[list[str], list[str]]:
    """(semantic class, mesh path) of the triangle each survey sample lies on."""
    spans = sorted(geometry.provenance["triangle_spans"], key=lambda span: span["start"])
    starts = np.asarray([span["start"] for span in spans])
    ids = np.asarray(geometry.triangle_ids)
    index = np.searchsorted(starts, ids, side="right") - 1
    if np.any(index < 0) or any(ids[k] >= spans[i]["start"] + spans[i]["count"] for k, i in enumerate(index)):
        raise ValueError("A survey sample's triangle lies outside every mesh span")
    return [spans[i]["semantic_class"] for i in index], [spans[i]["mesh_path"] for i in index]


def assign_components(paths, rule: InspectionRule) -> np.ndarray:
    """(S,) his component of each sample from the mesh it lies on (paths relative to the scene's mount, so the scene
    root is put in front), or -1 when no component's prefix matches."""
    out = []
    for path in paths:
        absolute = SCENE_ROOT + path.lstrip("/")
        hits = [c for c, name in enumerate(rule.components) if any(absolute.startswith(p) for p in rule.prefixes[name])]
        if len(hits) > 1:
            raise ValueError(f"{path} matches several components")
        out.append(hits[0] if hits else -1)
    return np.asarray(out, dtype=np.int64)


_WORK: dict = {}


def _geometric_task(view: int):
    w = _WORK
    return view, geometric_mask(w["points"], w["normals"], w["external"], w["origins"][view], w["rotations"][view],
                                w["camera"], w["rule"], w["clear"])


def _accepted_task(task):
    from PIL import Image

    variant, view = task
    w = _WORK
    path = image_path(w["atlas_dir"], variant, view)
    data = path.read_bytes()
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    if rgb.shape[:2] != (w["camera"]["height"], w["camera"]["width"]):
        raise ValueError(f"{path} is {rgb.shape[1]} x {rgb.shape[0]}, the camera {w['camera']['width']} x "
                         f"{w['camera']['height']}")
    accepted, reason = accepted_mask(w["assessor"], rgb, w["origins"][view], w["rotations"][view], w["camera"],
                                     w["points"], w["normals"], w["groups"], w["area"], w["geometric"][view],
                                     w["components"], capture_id=f"{variant}/{view}", view=view,
                                     png_sha256=hashlib.sha256(data).hexdigest())
    geometric = w["geometric"][view]
    return variant, view, accepted, np.bincount(reason[geometric], minlength=8), hashlib.sha256(data).hexdigest()


def _projection_task(view: int):
    """Per family (hits, samples): samples the atlas truth sees from the view whose pixel the model's predicted raster
    mask gives to their own family (mask value = family index + 1); checks the camera model against the images."""
    from PIL import Image

    w = _WORK
    with Image.open(Path(w["atlas_dir"]) / "pred" / w["pred_model"] / "raster" / f"pose_{view:04d}.png") as image:
        mask = np.asarray(image)
    ids = np.flatnonzero(w["visible"][view])
    local = (w["points"][ids] - w["origins"][view]) @ w["rotations"][view]
    z = -local[:, 2]
    u = np.rint(w["camera"]["fx"] * local[:, 0] / z + w["camera"]["width"] / 2).astype(int)
    v = np.rint(-w["camera"]["fy"] * local[:, 1] / z + w["camera"]["height"] / 2).astype(int)
    inside = (u >= 0) & (u < mask.shape[1]) & (v >= 0) & (v < mask.shape[0])
    family = w["region"][ids]
    hit = np.zeros(len(ids), dtype=bool)
    hit[inside] = mask[v[inside], u[inside]] == family[inside] + 1
    return (np.bincount(family[hit], minlength=len(CLASSES)), np.bincount(family, minlength=len(CLASSES)))


def build(args) -> int:
    import multiprocessing

    from autonomous.viewpoint_policy.atlas_truth import compose

    started = time.perf_counter()
    log = lambda line: print(f"[inspection] {line} ({time.perf_counter() - started:.0f} s)", flush=True)
    rule, kit_files = InspectionRule.from_kit(args.kit)
    assessor = load_assessor(args.kit)
    truth = np.load(args.truth, allow_pickle=False)
    _, geometry, _ = compose(args.scene_mode)
    log(f"scene composed: {len(geometry.points)} samples, {len(geometry.visibility.triangles)} triangles")
    # The composed scene must be the atlas truth's: the same samples, families, areas and camera mount.
    checks = {"points": float(np.abs(np.asarray(geometry.points) - truth["sample_points"]).max()),
              "weights": float(np.abs(np.asarray(geometry.weights_m2) - truth["sample_weight_m2"]).max()),
              "camera_rotation": float(np.abs(np.asarray(geometry.camera_rotation) - truth["camera_rotation"]).max()),
              "camera_offset_m": float(np.abs(np.asarray(geometry.camera_offset_m) - truth["camera_offset_m"]).max())}
    if max(checks.values()) > 1e-9 or not np.array_equal(geometry.region, truth["sample_region"]):
        raise SystemExit(f"The composed scene is not the atlas truth's: {checks}")
    classes, paths = sample_parts(geometry)
    component = assign_components(paths, rule)
    inside = component >= 0
    focal = np.asarray(geometry.focal_pixels, dtype=float)
    resolution = np.rint(2 * focal * np.asarray(geometry.tan_half_fov, dtype=float)).astype(int)
    camera = {"fx": float(focal[0]), "fy": float(focal[1]), "width": int(resolution[0]), "height": int(resolution[1])}
    views = len(truth["directions"]) if args.views is None else min(args.views, len(truth["directions"]))
    positions, bodies = truth["positions_m"][:views], truth["rotations"][:views]
    rotations = np.einsum("dij,jk->dik", bodies, np.asarray(geometry.camera_rotation))
    origins = positions + np.einsum("dij,j->di", bodies, np.asarray(geometry.camera_offset_m))
    clear = geometry.visibility.clear
    directions = args.external_directions or rule.external_directions
    external = external_mask(geometry.points, clear, directions)
    log(f"external ({directions} directions, the kit's {rule.external_directions}): {int(external.sum())} of "
        f"{len(external)} samples ({int((external & inside).sum())} of {int(inside.sum())} on his components); "
        f"camera {camera}")
    _WORK.update(points=np.asarray(geometry.points, dtype=float), normals=np.asarray(geometry.normals, dtype=float),
                 external=external & inside, origins=origins, rotations=rotations, camera=camera, rule=rule,
                 clear=clear, assessor=assessor, atlas_dir=args.atlas_dir, groups=np.maximum(component, 0),
                 area=np.asarray(geometry.weights_m2, dtype=float), components=rule.components,
                 region=np.asarray(geometry.region), pred_model=args.pred_model, visible=truth["visible"][:views])
    context = multiprocessing.get_context("fork")
    with context.Pool(args.workers) as pool:
        geometric = np.zeros((views, len(external)), dtype=bool)
        for view, mask in pool.imap_unordered(_geometric_task, range(views), chunksize=4):
            geometric[view] = mask
        log(f"geometric masks: {views} views, median {int(np.median(geometric.sum(1)))} samples per view")
        _WORK["geometric"] = geometric
    # A fresh pool sees the geometric masks (fork copies the parent as it is when the pool starts).
    accepted = {v: np.zeros_like(geometric) for v in args.variants}
    reasons = {v: np.zeros(8, dtype=np.int64) for v in args.variants}
    image_hashes = {v: [""] * views for v in args.variants}
    projection = None
    with context.Pool(args.workers) as pool:
        tasks = [(variant, view) for variant in args.variants for view in range(views)]
        for done, (variant, view, mask, reason, digest) in enumerate(
                pool.imap_unordered(_accepted_task, tasks, chunksize=2), 1):
            accepted[variant][view] = mask
            reasons[variant] += reason
            image_hashes[variant][view] = digest
            if done % 256 == 0:
                log(f"accepted: {done}/{len(tasks)} captures")
        if args.pred_model:
            hits = np.zeros(len(CLASSES), dtype=np.int64)
            totals = np.zeros(len(CLASSES), dtype=np.int64)
            for h, t in pool.imap_unordered(_projection_task, range(views), chunksize=4):
                hits += h
                totals += t
            projection = {"model": args.pred_model, "variant": "raster",
                          "overall": float(hits.sum() / max(1, totals.sum())),
                          "per_family": {name: (float(hits[r] / totals[r]) if totals[r] else None)
                                         for r, name in enumerate(CLASSES)}}
            log(f"projection check: {json.dumps(projection)}")
    visible = truth["visible"][:views][:, inside]          # his rule against the truth, on his components' samples
    ours = geometric[:, inside]
    agreement = {"rule_and_truth": int((ours & visible).sum()), "rule_only": int((ours & ~visible).sum()),
                 "truth_only": int((~ours & visible).sum())}
    agreement["jaccard"] = agreement["rule_and_truth"] / max(1, sum(agreement.values()))
    parts = {}
    for k, path in enumerate(paths):
        key = rule.components[component[k]] if component[k] >= 0 else "none (no ledger)"
        part = path.lstrip("/").split("/")[0]
        parts.setdefault(key, {}).setdefault(part, 0)
        parts[key][part] += 1
    reason_names = ("unobserved", "local_structure", "low_information", "quantized_black", "white_clipped",
                    "frame_boundary", "noise_or_ambiguous_texture", "clipping_ambiguity")
    provenance = {
        "schema": "g3-christian-inspection-evidence-v1", "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "kit": str(Path(args.kit).resolve()), "kit_sha256": kit_files, "rule": {
            k: v for k, v in rule.__dict__.items() if k not in ("components", "targets")},
        "dwell": "every view an episode takes is a capture held at its pose (no dynamics); flights check their hold",
        "truth": str(Path(args.truth).resolve()), "truth_sha256": sha256_file(args.truth),
        "composition_check_max_abs": checks, "scene_mode": args.scene_mode,
        "camera": camera, "atlas_dir": str(Path(args.atlas_dir).resolve()), "views": views,
        "images_sha256": {v: hashlib.sha256("".join(image_hashes[v]).encode()).hexdigest() for v in args.variants},
        "external_samples": int(external.sum()), "external_directions": int(directions),
        "samples_by_component_and_part": parts,
        "component_external_area_m2": {}, "assessor_reasons": {
            v: dict(zip(reason_names, reasons[v].tolist())) for v in args.variants},
        "agreement_with_truth_visible": agreement, "projection_check": projection,
        "seconds": round(time.perf_counter() - started, 1)}
    evidence = InspectionEvidence(truth["directions"][:views], truth["sample_region"], component, rule.components,
                                  np.asarray(geometry.weights_m2, dtype=float), external, geometric, accepted,
                                  rule.targets, provenance)
    evidence.provenance["component_external_area_m2"] = dict(zip(rule.components,
                                                                 evidence.component_area().round(3).tolist()))
    evidence.save(args.out)
    log(f"wrote {args.out}: agreement with the truth's visibility {json.dumps(agreement)}; "
        f"accepted share of geometric: " + json.dumps({v: round(float(accepted[v].sum() / max(1, geometric.sum())), 4)
                                                       for v in args.variants}))
    return 0


def describe(args) -> int:
    """The scene parts each family's samples lie on (semantic class and mesh path prefix), with their area."""
    from autonomous.viewpoint_policy.atlas_truth import compose

    _, geometry, _ = compose(args.scene_mode)
    classes, paths = sample_parts(geometry)
    weights = np.asarray(geometry.weights_m2, dtype=float)
    rows = {}
    for k, (semantic, path) in enumerate(zip(classes, paths)):
        prefix = "/".join(path.split("/")[:args.depth + 1])
        key = (CLASSES[int(geometry.region[k])], semantic, prefix)
        count, area = rows.get(key, (0, 0.0))
        rows[key] = (count + 1, area + float(weights[k]))
    for (family, semantic, prefix), (count, area) in sorted(rows.items()):
        print(f"{family:12s} {semantic:26s} {count:4d} samples {area:8.2f} m2  {prefix}")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build", help="write the inspection evidence of an atlas")
    b.add_argument("out", type=Path)
    b.add_argument("--truth", type=Path, required=True, help="the atlas truth (atlas_truth.py)")
    b.add_argument("--atlas-dir", type=Path, required=True, help="the atlas images (raster_nominal, rtx/rt, rtx/pt)")
    b.add_argument("--kit", type=Path, required=True, help="his camera-nav kit's o2 directory")
    b.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    b.add_argument("--workers", type=int, default=8)
    b.add_argument("--views", type=int, help="the first views only (a measuring run)")
    b.add_argument("--pred-model", help="check the camera model against this model's predicted raster masks")
    b.add_argument("--scene-mode", default="jwst")
    b.add_argument("--external-directions", type=int,
                   help="directions of the external test (default: the kit's); a finer count finds samples his misses")
    d = sub.add_parser("describe", help="the scene parts under each family's samples")
    d.add_argument("--scene-mode", default="jwst")
    d.add_argument("--depth", type=int, default=4, help="mesh path components to group by")
    args = parser.parse_args(argv)
    if args.command == "build" and args.external_directions is not None and args.external_directions < 1:
        parser.error("--external-directions must be a positive number of directions")
    return build(args) if args.command == "build" else describe(args)


if __name__ == "__main__":
    raise SystemExit(main())
