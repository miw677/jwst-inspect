"""G1-05 material randomization ranges: resolve each per-episode range from its rule and the authored nominal, validate it, sample it under the project seed, and author the shader override one draw implies."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

SCHEMA = "material_ranges_v1"
ADOPTED_SCHEMA = "material_ranges_adopted_v1"
ENV_PREFIX = "DT_"
DISTRIBUTIONS = ("log_uniform", "uniform_discrete")
BASES = ("measured", "public_source", "design_assumption", "derived")
PARAMETER_KNOBS = {"roughness": "roughness_knob", "table": "table_knob", "normal_strength": "normal_strength_knob"}
DEFAULT_KEYS = {"roughness": "roughness_default", "table": "table_default", "normal_strength": "normal_strength_default"}
# the shader model and input names follow the thin_walled rule the v1.1 authoring notebook applies (measured_materials_v1 section 7.2)
SHADER_INPUTS = {
    "OmniSurface": {"roughness": "specular_reflection_roughness", "table": "diffuse_reflection_color", "normal_strength": "geometry_normal_strength"},
    "OmniPBR": {"roughness": "reflection_roughness_constant", "table": "diffuse_color_constant"},
}


@dataclass
class Parameter:
    """One resolved randomized parameter of one material family."""

    target: str
    family: str
    parameter: str
    knob: str
    semantic_class: str
    shader: str
    shader_model: str
    shader_input: str
    distribution: str
    unit: str
    basis: str
    nominal: Any
    lower: float | None = None
    upper: float | None = None
    candidates: list[str] = field(default_factory=list)
    domain: tuple[float | None, float | None] = (None, None)
    spread: float | None = None
    bound_source: str = "rule"
    rationale: str = ""
    source: str = ""
    notes: list[str] = field(default_factory=list)

    @property
    def fixed(self) -> bool:
        """A parameter whose range holds only its nominal value."""
        if self.distribution == "uniform_discrete":
            return len(self.candidates) <= 1
        return self.lower == self.upper

    def endpoints(self) -> list[tuple[str, Any]]:
        """The values the endpoint sweep renders, each labelled, nominal excluded."""
        if self.distribution == "uniform_discrete":
            return [(f"table_{name}", name) for name in self.candidates if name != self.nominal]
        points = []
        if self.lower is not None and self.lower != self.nominal:
            points.append(("lower", self.lower))
        if self.upper is not None and self.upper != self.nominal:
            points.append(("upper", self.upper))
        return points

    def row(self) -> dict[str, Any]:
        """A flat record for tables and reports."""
        record = asdict(self)
        record["candidates"] = ",".join(self.candidates)
        record["domain"] = f"[{self.domain[0]}, {self.domain[1]}]"
        record["notes"] = "; ".join(self.notes)
        record["fixed"] = self.fixed
        return record


def load(path: Path) -> dict[str, Any]:
    """Read a range specification and refuse one of another schema."""
    spec = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or spec.get("schema") != SCHEMA:
        raise ValueError(f"{path} is not a {SCHEMA} specification (schema={spec.get('schema') if isinstance(spec, dict) else None!r})")
    return spec


def apply_adopted(spec: dict[str, Any], spec_path: Path, record_path: Path) -> dict[str, Any]:
    """The specification with the measured narrowings of an adopted-ranges record measured on these exact specification bytes."""
    record = json.loads(Path(record_path).read_text(encoding="utf-8"))
    spec_sha = hashlib.sha256(Path(spec_path).read_bytes()).hexdigest()
    refusals = []
    if record.get("schema") != ADOPTED_SCHEMA:
        refusals.append(f"schema {record.get('schema')!r}, expected {ADOPTED_SCHEMA!r}")
    if record.get("target") != spec.get("target"):
        refusals.append(f"target {record.get('target')!r} against the specification's {spec.get('target')!r}")
    if record.get("specification_sha256") != spec_sha:
        refusals.append(f"measured on specification sha256 {str(record.get('specification_sha256'))[:16]}, this file is {spec_sha[:16]}")
    if record.get("problems"):
        refusals.append(f"{len(record['problems'])} adopted-range problem(s)")
    unknown = sorted(set(record.get("narrowed") or {}) - set(spec.get("families") or {}))
    if unknown:
        refusals.append(f"narrows families the specification does not list: {unknown}")
    if refusals:
        raise ValueError(f"{record_path} refused for {spec_path}: " + "; ".join(refusals))
    adopted = json.loads(json.dumps(spec))
    for family, entry in (record.get("narrowed") or {}).items():
        adopted["families"][family]["narrowed"] = entry
    return adopted


def _families(materials: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Every family of a measured-materials specification by name."""
    return {family["name"]: family for layer in materials["layers"].values() for family in layer["families"]}


def _env_float(environ: dict[str, str], name: str) -> float | None:
    raw = environ.get(f"{ENV_PREFIX}{name}")
    return None if raw is None else float(raw)


def element_candidates(nominal: str, tables_dir: Path) -> list[str]:
    """Measured tables of the nominal table's element: file stems sharing its prefix before the first underscore."""
    element = nominal.split("_", 1)[0]
    return sorted(p.stem for p in Path(tables_dir).glob(f"{element}_*.yml"))


def resolve(spec: dict[str, Any], materials: dict[str, Any], tables_dir: Path, *, environ: dict[str, str] | None = None) -> list[Parameter]:
    """Resolve every declared parameter to its nominal, bounds or candidates, honouring DT_ overrides."""
    environ = os.environ if environ is None else environ
    families = _families(materials)
    resolved = []
    for family_name, body in spec["families"].items():
        family = families.get(family_name, {})
        shader_model = "OmniSurface" if family.get("thin_walled") else "OmniPBR"
        for parameter in body["parameters"]:
            rule = spec["rules"][parameter]
            knob = family.get(PARAMETER_KNOBS[parameter], "")
            default = family.get(DEFAULT_KEYS[parameter])
            raw = environ.get(f"{ENV_PREFIX}{knob}") if knob else None
            nominal = raw if raw is not None else default
            item = Parameter(
                target=spec["target"], family=family_name, parameter=parameter, knob=knob, semantic_class=family.get("applies_to_class", ""),
                shader=f"{spec['material_root']}/{family_name}/MdlSurface", shader_model=shader_model, shader_input=SHADER_INPUTS[shader_model].get(parameter, ""),
                distribution=rule.get("distribution", ""), unit=rule.get("unit", ""), basis=rule.get("basis", ""), nominal=nominal,
                rationale=rule.get("rationale", ""), source=rule.get("source", rule.get("domain_source", "")),
            )
            # a bound the endpoint sweep refused is carried as a measured narrowing with its reason and evidence
            narrowed = (body.get("narrowed") or {}).get(parameter) or {}
            if item.distribution == "uniform_discrete":
                override = environ.get(f"{ENV_PREFIX}{knob}_CANDIDATES")
                item.candidates = [c.strip() for c in override.split(",") if c.strip()] if override else element_candidates(str(nominal), tables_dir)
                item.bound_source = "env" if override else "rule"
                excluded = [name for name in narrowed.get("exclude", []) if name in item.candidates and not override]
                if excluded:
                    item.candidates = [name for name in item.candidates if name not in excluded]
                    item.bound_source = "measured_narrowing"
                    item.notes.append(f"excluded {','.join(excluded)}: {narrowed.get('reason', '')} ({narrowed.get('evidence', '')})")
                if len(item.candidates) <= 1:
                    item.notes.append(f"one admitted measured table for element {str(nominal).split('_', 1)[0]}; the draw is fixed")
            elif nominal is not None:
                nominal = float(nominal)
                item.nominal = nominal
                spread_raw = environ.get(f"{ENV_PREFIX}{rule['spread_knob']}")
                item.spread = float(spread_raw) if spread_raw is not None else float(rule["spread_default"])
                low_domain, high_domain = rule.get("domain", [None, None])
                item.domain = (low_domain, high_domain)
                lower, upper = nominal / item.spread, nominal * item.spread
                if high_domain is not None and upper > high_domain:
                    item.notes.append(f"upper {upper:g} clipped to the shader hard range {high_domain:g}")
                    upper = float(high_domain)
                if low_domain is not None and lower < low_domain:
                    item.notes.append(f"lower {lower:g} clipped to the shader hard range {low_domain:g}")
                    lower = float(low_domain)
                if "lower" in narrowed or "upper" in narrowed:
                    lower, upper = float(narrowed.get("lower", lower)), float(narrowed.get("upper", upper))
                    item.bound_source = "measured_narrowing"
                    item.notes.append(f"narrowed to [{lower:g}, {upper:g}]: {narrowed.get('reason', '')} ({narrowed.get('evidence', '')})")
                env_lower, env_upper = _env_float(environ, f"{knob}_MIN"), _env_float(environ, f"{knob}_MAX")
                if env_lower is not None or env_upper is not None:
                    item.bound_source = "env"
                item.lower = env_lower if env_lower is not None else lower
                item.upper = env_upper if env_upper is not None else upper
                # a shader soft range is an interface hint, not a limit: a bound beyond it stays, and is reported
                soft_low, soft_high = rule.get("soft_range", [None, None])
                if soft_high is not None and item.upper > soft_high:
                    item.notes.append(f"upper {item.upper:g} lies above the shader soft range {soft_high:g}, an interface hint the hard range does not enforce")
                if soft_low is not None and item.lower < soft_low:
                    item.notes.append(f"lower {item.lower:g} lies below the shader soft range {soft_low:g}, an interface hint the hard range does not enforce")
            resolved.append(item)
    return resolved


def validate(spec: dict[str, Any], materials: dict[str, Any], resolved: list[Parameter], tables_dir: Path, *, stage_path: Path | None = None, cmf: Any = None, illuminant: Any = None) -> list[str]:
    """Problems with a resolved range set; an empty list is a pass."""
    problems = []
    families = _families(materials)
    if f"/targets/{spec.get('target')}/" not in f"/{spec.get('materials', '')}":
        problems.append(f"target {spec.get('target')} does not own the materials file {spec.get('materials')}")
    declared = set(spec["families"])
    for name, family in families.items():
        if name not in declared:
            problems.append(f"family {name} of the materials file has no range entry")
            continue
        wanted = {p for p, key in PARAMETER_KNOBS.items() if key in family}
        missing = wanted - set(spec["families"][name]["parameters"])
        if missing:
            problems.append(f"family {name} declares {sorted(missing)} in the materials file without a range")
    for name in declared - set(families):
        problems.append(f"range family {name} is not a family of the materials file")
    for rule_name, rule in spec.get("rules", {}).items():
        if rule.get("distribution") not in DISTRIBUTIONS:
            problems.append(f"rule {rule_name} distribution {rule.get('distribution')!r} is not one of {DISTRIBUTIONS}")
        if rule.get("basis") not in BASES:
            problems.append(f"rule {rule_name} basis {rule.get('basis')!r} is not one of {BASES}")
        if not rule.get("unit"):
            problems.append(f"rule {rule_name} carries no unit")
        if not rule.get("rationale"):
            problems.append(f"rule {rule_name} carries no rationale")
        if rule.get("basis") in ("measured", "public_source") and not rule.get("source"):
            problems.append(f"rule {rule_name} is {rule.get('basis')} but names no source")
    stage = None
    if stage_path is not None:
        from pxr import Usd

        stage = Usd.Stage.Open(str(stage_path))
    for item in resolved:
        label = f"{item.family}.{item.parameter}"
        if item.family not in families:
            continue
        if not item.knob:
            problems.append(f"{label} has no knob in the materials file")
        if not item.shader_input:
            problems.append(f"{label} has no {item.shader_model} shader input")
        if item.nominal is None:
            problems.append(f"{label} has no nominal value")
            continue
        if item.distribution == "uniform_discrete":
            if item.nominal not in item.candidates:
                problems.append(f"{label} nominal {item.nominal} is not among its candidates {item.candidates}")
            for name in item.candidates:
                if not (Path(tables_dir) / f"{name}.yml").is_file():
                    problems.append(f"{label} candidate {name} has no table under {tables_dir}")
        else:
            if item.lower is None or item.upper is None:
                problems.append(f"{label} has no bounds")
                continue
            if not item.lower <= item.nominal <= item.upper:
                problems.append(f"{label} bounds [{item.lower}, {item.upper}] do not contain the nominal {item.nominal}")
            low, high = item.domain
            if (low is not None and item.lower < low) or (high is not None and item.upper > high):
                problems.append(f"{label} bounds [{item.lower}, {item.upper}] leave the shader hard range {item.domain}")
            if item.distribution == "log_uniform" and item.lower <= 0.0:
                problems.append(f"{label} is log-uniform with a non-positive lower bound {item.lower}")
        if stage is not None:
            prim = stage.GetPrimAtPath(item.shader)
            attr = prim.GetAttribute(f"inputs:{item.shader_input}") if prim and prim.IsValid() else None
            authored = attr.Get() if attr else None
            if authored is None:
                problems.append(f"{label} input {item.shader_input} does not resolve on {item.shader} of {stage_path}")
            elif item.distribution != "uniform_discrete" and not math.isclose(float(authored), float(item.nominal), abs_tol=1e-6):
                problems.append(f"{label} nominal {item.nominal} differs from the release value {float(authored)}")
            elif item.distribution == "uniform_discrete" and cmf is not None and illuminant is not None:
                rgb = np.asarray(table_colour(str(item.nominal), tables_dir, cmf, illuminant)["rgb_linear"])
                if not np.allclose(rgb, np.asarray(authored, dtype=float), atol=1e-6):
                    problems.append(f"{label} nominal table {item.nominal} integrates to {tuple(rgb.round(6))}, not the release colour {tuple(np.asarray(authored).round(6))}")
    return problems


def sample(resolved: list[Parameter], seed: int, episode_id: int) -> dict[str, Any]:
    """One episode's draw of every parameter, each from its own stream keyed by the project seed, the episode id and the parameter's target, family and name."""
    draw = {}
    for item in resolved:
        key = f"{item.target}.{item.family}.{item.parameter}"
        # a stream per parameter keeps each draw independent of the list's order and of what else is resolved, fixed or drawn
        rng = np.random.default_rng([int(seed), int(episode_id), zlib.crc32(key.encode("utf-8"))])
        if item.distribution == "uniform_discrete":
            draw[key] = item.candidates[int(rng.integers(len(item.candidates)))] if item.candidates else item.nominal
        elif item.lower == item.upper:
            draw[key] = float(item.lower)
        else:
            draw[key] = float(math.exp(rng.uniform(math.log(item.lower), math.log(item.upper))))
    return draw


def table_colour(table: str, tables_dir: Path, cmf: Any, illuminant: Any) -> dict[str, Any]:
    """The linear Rec. 709 colour of a measured table through the chain the v1.1 release authored with."""
    from dtlib import spectral

    return spectral.reflectance_to_linear_rgb(spectral.read_nk(Path(tables_dir) / f"{table}.yml"), cmf, illuminant)


def override(item: Parameter, value: Any, tables_dir: Path, cmf: Any, illuminant: Any):
    """The shader override one drawn value implies."""
    from pxr import Gf, Sdf

    from dtlib import optics_v2

    if item.distribution == "uniform_discrete":
        rgb = table_colour(str(value), tables_dir, cmf, illuminant)["rgb_linear"]
        return optics_v2.Override(item.shader, item.shader_input, Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*rgb))
    return optics_v2.Override(item.shader, item.shader_input, Sdf.ValueTypeNames.Float, float(value))


def main(argv: list[str] | None = None) -> int:
    """Resolve and validate a range specification from the package root; print the problem count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path(), help="package root the specification's relative paths resolve against")
    parser.add_argument("--tables-dir", type=Path, default=Path(os.environ.get(f"{ENV_PREFIX}OPTICAL_CONSTANTS_DIR", "/data/shared/raw/env_lighting/optical_constants")))
    parser.add_argument("--check-stage", action="store_true", help="also read every nominal back from the release stage")
    parser.add_argument("--sample", type=int, default=0, help="print this many seeded episode draws")
    parser.add_argument("--seed", type=int, default=int(os.environ.get(f"{ENV_PREFIX}SEED", "50")))
    parser.add_argument("--adopted", type=Path, help="adopted-ranges record of the material_ranges_v1 experiment; its measured narrowings apply only to the specification bytes it was measured on")
    args = parser.parse_args(argv)
    spec_path = args.root / args.spec if not args.spec.is_absolute() else args.spec
    spec = load(spec_path)
    if args.adopted:
        spec = apply_adopted(spec, spec_path, args.adopted)
    materials = yaml.safe_load((args.root / spec["materials"]).read_text(encoding="utf-8"))
    resolved = resolve(spec, materials, args.tables_dir)
    cmf = illuminant = None
    if args.check_stage:
        from dtlib import spectral

        cmf = spectral.load_cmf(args.root / os.environ.get(f"{ENV_PREFIX}CIE_CMF_CSV", "data/cie/CIE_xyz_1931_2deg.csv"))
        illuminant = spectral.load_illuminant(args.root / os.environ.get(f"{ENV_PREFIX}CIE_ILLUMINANT_CSV", "data/cie/CIE_std_illum_D65.csv"))
    problems = validate(spec, materials, resolved, args.tables_dir, stage_path=Path(spec["release_stage"]) if args.check_stage else None, cmf=cmf, illuminant=illuminant)
    print(f"[MATERIAL RANGES start] spec={args.spec} adopted={args.adopted} target={spec['target']} parameters={len(resolved)} tables_dir={args.tables_dir} check_stage={args.check_stage}", flush=True)
    for item in resolved:
        span = ",".join(item.candidates) if item.distribution == "uniform_discrete" else f"[{item.lower:.6g}, {item.upper:.6g}]"
        print(f"[MATERIAL RANGES param] {item.family}.{item.parameter} knob={item.knob} nominal={item.nominal} range={span} distribution={item.distribution} basis={item.basis} fixed={item.fixed} bound_source={item.bound_source}", flush=True)
    for episode in range(args.sample):
        print(f"[MATERIAL RANGES sample] seed={args.seed} episode={episode} {sample(resolved, args.seed, episode)}", flush=True)
    for problem in problems:
        print(f"[MATERIAL RANGES problem] {problem}", flush=True)
    print(f"[MATERIAL RANGES done] problems={len(problems)}", flush=True)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
