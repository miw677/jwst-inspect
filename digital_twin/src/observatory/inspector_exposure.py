"""Inspector camera capture modes: the daylight exposure the camera record declares, the shadow exposure the floodlight requirement derives, and the HDR bracket between them, each expressible as an equivalent exposure time at any launch f-number.

RTX's camera law scales the frame by exposure time times ISO over the f-number squared (lane_fixtures_v1, lamp_photometry_v1),
and the capture camera carries no depth of field, so an exposure at one f-number is reproduced exactly by an exposure time
scaled by the square of the f-number ratio at another. The modes are physical camera settings; the equivalent time is how
a launch with one f-number renders all of them.
"""

from __future__ import annotations

import math
from typing import Any

from observatory import inspector_geometry as ig


def equivalent_time(exposure_s: float, f_number: float, launch_f_number: float) -> float:
    """The exposure time at the launch f-number that gives the same frame as the declared time at the declared f-number."""
    return float(exposure_s) * (float(launch_f_number) / float(f_number)) ** 2


def exposure_value(exposure_s: float, f_number: float, iso: float) -> float:
    """Photographic exposure value at ISO 100 equivalence, larger for a darker setting."""
    return math.log2(float(f_number) ** 2 / float(exposure_s)) - math.log2(float(iso) / 100.0)


def capture_modes(camera: dict[str, Any], design: dict[str, Any], solar_illuminance_lux: float, *, hdr_step_stops: float) -> dict[str, Any]:
    """Daylight, shadow and HDR-bracket settings of one camera record under the floodlight design's requirement."""
    resolved = camera["resolved"]
    requirement = ig.floodlight_requirement(design, camera, solar_illuminance_lux)
    daylight = {"exposure_s": float(resolved["exposure_s"]), "f_number": float(resolved["f_number"]), "iso": float(resolved["iso"]), "basis": "the camera record's resolved exposure, sized for sunlit targets"}
    shadow = {"exposure_s": float(requirement["shadow_exposure_s"]), "f_number": float(requirement["shadow_f_number"]), "iso": float(resolved["iso"]), "basis": "floodlight_requirement: the widest aperture of the reference lens and the longest exposure the survey rate allows at the shadow blur budget"}
    for mode in (daylight, shadow):
        mode["ev"] = exposure_value(mode["exposure_s"], mode["f_number"], mode["iso"])
    span = daylight["ev"] - shadow["ev"]
    steps = max(1, int(math.ceil(span / float(hdr_step_stops))))
    # the bracket stays at the shadow aperture so no frame exceeds the shadow exposure the survey blur budget allows
    shortest = equivalent_time(daylight["exposure_s"], daylight["f_number"], shadow["f_number"])
    bracket = []
    for k in range(steps + 1):
        stops = span * k / steps
        bracket.append({"index": k, "stops_from_daylight": stops, "exposure_s": shortest * 2.0**stops, "f_number": shadow["f_number"], "iso": daylight["iso"]})
    return {
        "daylight": daylight, "shadow": shadow, "hdr_bracket": bracket, "shadow_gain_over_daylight": 2.0**span, "stops_between": span,
        "required_illuminance_lux": requirement["required_illuminance_lux"], "requirement": requirement,
    }


def hdr_merge(frames: list[Any], gains: list[float], *, clip: float, floor: float, xp: Any) -> Any:
    """Radiance-domain HDR merge: each frame divided by its gain, weighted by a hat over the unclipped range, so every pixel takes the frames that measured it; a pixel no frame measured is NaN."""
    numerator = None
    weight_sum = None
    for frame, gain in zip(frames, gains, strict=True):
        value = xp.asarray(frame)
        weight = xp.clip(xp.minimum(value - floor, clip - value), 0.0, None)
        numerator = weight * value / gain if numerator is None else numerator + weight * value / gain
        weight_sum = weight if weight_sum is None else weight_sum + weight
    return xp.where(weight_sum > 0, numerator / xp.maximum(weight_sum, 1e-12), xp.nan)
