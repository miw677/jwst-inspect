"""Every texture wired into any shader's normal input, preview networks included, must decode as a tangent-space normal map."""

from __future__ import annotations

import os
from dataclasses import dataclass

from pxr import Usd, UsdShade

# The release gate reads the same knobs, so the appearance audit and this check judge a map identically.
GRAYSCALE_SPREAD_MAX = float(os.environ.get("AUDIT_GRAYSCALE_SPREAD_MAX", "0.02"))
BELOW_SURFACE_FRACTION_MAX = float(os.environ.get("AUDIT_BELOW_SURFACE_MAX", "0.01"))
NORMAL_INPUTS = tuple(os.environ.get("DT_NORMAL_MAP_INPUTS", "normal").split(","))


@dataclass
class NormalMapRow:
    """One shader normal input, the texture it reads, and the decode verdict."""

    shader: str
    texture: str
    resolved: str
    median_channel_spread: float | None
    below_surface_fraction: float | None
    verdict: str


def judge(path: str) -> dict:
    """Decode one texture with the appearance audit's own normal-map test."""
    from dtlib import appearance_audit

    probe = appearance_audit.Thresholds(GRAYSCALE_SPREAD_MAX, BELOW_SURFACE_FRACTION_MAX, *([float("inf")] * 9))
    return appearance_audit.normal_map_check(path, thresholds=probe)


def audit(stage: Usd.Stage) -> list[NormalMapRow]:
    """Walk every shader whose normal input is connected to a texture and judge the texture the stage resolver found."""
    rows: list[NormalMapRow] = []
    for prim in stage.Traverse():
        shader = UsdShade.Shader(prim)
        if not shader:
            continue
        for name in NORMAL_INPUTS:
            inp = shader.GetInput(name)
            if not (inp and inp.HasConnectedSource()):
                continue
            source, _, _ = inp.GetConnectedSource()
            file_input = UsdShade.Shader(source.GetPrim()).GetInput("file") if source else None
            value = file_input.Get() if file_input else None
            if value is None:
                continue
            check = judge(value.resolvedPath) if value.resolvedPath else {"exists": False}
            verdict = "unresolved" if not check.get("exists") else ("tangent_space" if check["valid"] else "not_tangent_space")
            rows.append(NormalMapRow(str(prim.GetPath()), value.path, value.resolvedPath or "", check.get("median_channel_spread"), check.get("below_surface_fraction"), verdict))
    return rows


def defects(rows: list[NormalMapRow]) -> list[str]:
    """One line per normal input that is unresolved or reads a texture that is not a tangent-space map."""
    return [
        f"normal input {r.shader}: {r.texture} {r.verdict} (median_channel_spread={r.median_channel_spread}, "
        f"below_surface={r.below_surface_fraction}, spread_max={GRAYSCALE_SPREAD_MAX}, below_max={BELOW_SURFACE_FRACTION_MAX})"
        for r in rows
        if r.verdict != "tangent_space"
    ]
