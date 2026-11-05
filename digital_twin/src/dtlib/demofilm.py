"""Demo films: shot plans to frame manifests with an explicit mission-time mapping per shot, the overlay compositor that stamps the validated telemetry, labels, vector arrows, and the orbit inset on every clean frame, and the encode step."""
from __future__ import annotations

import json
import math
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

SECONDS_PER_DAY = 86400.0


def knob(name: str, default: str) -> str:
    """Environment knob with a documented inline default."""
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Shot:
    """One continuous shot: where the camera is, how mission time maps to presentation time, and what the overlay shows."""

    name: str
    seconds: float
    kind: str
    preset: str
    epoch_start_tdb: str
    epoch_end_tdb: str | None = None
    focus: str = "JWST"
    exposure: str = "sunward"
    rate_label: str = "epoch held"
    overlay: dict = field(default_factory=dict)
    inspection_sweep_deg: float = 0.0


def jd_from_tdb(text: str) -> float:
    """Julian date of a 'YYYY-MM-DD HH:MM:SS' TDB string."""
    date, _, clock = text.strip().partition(" ")
    y, m, d = (int(v) for v in date.split("-"))
    hh, mm, ss = (int(float(v)) for v in (clock.split(":") + ["0", "0"])[:3]) if clock else (0, 0, 0)
    a = (14 - m) // 12
    yy = y + 4800 - a
    mo = m + 12 * a - 3
    jdn = d + (153 * mo + 2) // 5 + 365 * yy + yy // 4 - yy // 100 + yy // 400 - 32045
    return jdn + (hh - 12) / 24.0 + mm / 1440.0 + ss / 86400.0


def tdb_from_jd(jd: float) -> str:
    j = jd + 0.5
    z = int(math.floor(j))
    f = j - z
    alpha = int((z - 1867216.25) / 36524.25)
    a = z + 1 + alpha - alpha // 4
    b = a + 1524
    c = int((b - 122.1) / 365.25)
    d = int(365.25 * c)
    e = int((b - d) / 30.6001)
    day = b - d - int(30.6001 * e)
    month = e - 1 if e < 14 else e - 13
    year = c - 4716 if month > 2 else c - 4715
    seconds = int(round(f * 86400.0))
    hh, rem = divmod(seconds, 3600)
    mm, ss = divmod(rem, 60)
    return f"{year:04d}-{month:02d}-{day:02d} {hh:02d}:{mm:02d}:{ss:02d}"


def rate_label(shot: Shot) -> str:
    """Mission time covered per presentation second, in the units a viewer can follow."""
    if shot.epoch_end_tdb is None:
        return "epoch held"
    span_s = (jd_from_tdb(shot.epoch_end_tdb) - jd_from_tdb(shot.epoch_start_tdb)) * SECONDS_PER_DAY
    per_s = span_s / shot.seconds
    if abs(per_s) >= SECONDS_PER_DAY:
        return f"{per_s / SECONDS_PER_DAY:+.1f} mission days / second"
    if abs(per_s) >= 3600.0:
        return f"{per_s / 3600.0:+.1f} mission hours / second"
    return f"{per_s:+.0f} mission seconds / second"


def shot_plans(*, epoch_tdb: str, coverage: dict[str, tuple[str, str]], overview_dir: Path, stage_root: Path) -> dict[str, list[Shot]]:
    """The five films as ordered shot lists; every timing follows omniverse_physics_demo.md section 11 and the dual plan."""
    j0, j1 = coverage["JWST"]
    r0, r1 = coverage["Roman"]
    replay_mid_j = tdb_from_jd(jd_from_tdb(j0) + (jd_from_tdb(j1) - jd_from_tdb(j0)) * 0.5)
    ov = str(overview_dir)
    st = str(stage_root)
    jwst_replay = [
        Shot("solar overview", 12, f"{ov}/overview_jwst.usda", "solar_overview", j0, None, "JWST", "overview", overlay={"scale": True, "labels": True}),
        Shot("orbit oblique advancing", 23, f"{ov}/overview_jwst.usda", "orbit_oblique", j0, j1, "JWST", "overview", overlay={"inset": False, "labels": True}),
        Shot("orbit top", 5, f"{ov}/overview_jwst.usda", "orbit_top", replay_mid_j, None, "JWST", "overview", overlay={"labels": True}),
        Shot("orbit side", 5, f"{ov}/overview_jwst.usda", "orbit_side", replay_mid_j, None, "JWST", "overview", overlay={"labels": True}),
        Shot("seek to the configured epoch", 10, f"{ov}/overview_jwst.usda", "orbit_oblique", replay_mid_j, epoch_tdb, "JWST", "overview", overlay={"labels": True, "seek": True}),
        Shot("sunward three quarter", 20, f"{st}/flight_stage_jwst.usda", "sunward_three_quarter", epoch_tdb, tdb_from_jd(jd_from_tdb(epoch_tdb) + 5.0), "JWST", "sunward", overlay={"inset": True, "arrows": True}),
        Shot("shield edge", 15, f"{st}/flight_stage_jwst.usda", "shield_edge", tdb_from_jd(jd_from_tdb(epoch_tdb) + 5.0), tdb_from_jd(jd_from_tdb(epoch_tdb) + 8.0), "JWST", "sunward", overlay={"inset": True, "arrows": True}),
        Shot("optics three quarter", 15, f"{st}/flight_stage_jwst.usda", "optics_three_quarter", tdb_from_jd(jd_from_tdb(epoch_tdb) + 8.0), tdb_from_jd(jd_from_tdb(epoch_tdb) + 10.0), "JWST", "dark_side", overlay={"inset": True, "arrows": True}),
        Shot("reverse through history", 10, f"{st}/flight_stage_jwst.usda", "orbital_follow", tdb_from_jd(jd_from_tdb(epoch_tdb) + 10.0), tdb_from_jd(jd_from_tdb(epoch_tdb) + 6.0), "JWST", "sunward", overlay={"inset": True, "arrows": True, "rewind": True}),
        Shot("final reference view", 5, f"{st}/flight_stage_jwst.usda", "sunward_three_quarter", epoch_tdb, None, "JWST", "sunward", overlay={"inset": True, "arrows": True}),
    ]
    roman_replay = [
        Shot("solar and earth context", 12, f"{ov}/overview_roman.usda", "solar_overview", r0, None, "Roman", "overview", overlay={"scale": True, "labels": True}),
        Shot("transfer map advancing", 28, f"{ov}/overview_roman.usda", "orbit_oblique", r0, r1, "Roman", "overview", overlay={"labels": True}),
        Shot("top view", 5, f"{ov}/overview_roman.usda", "orbit_top", r1, None, "Roman", "overview", overlay={"labels": True}),
        Shot("side view", 5, f"{ov}/overview_roman.usda", "orbit_side", r1, None, "Roman", "overview", overlay={"labels": True}),
        Shot("seek to the configured epoch", 10, f"{ov}/overview_roman.usda", "orbit_oblique", r1, epoch_tdb, "Roman", "overview", overlay={"labels": True, "seek": True}),
        Shot("sunward three quarter", 20, f"{st}/flight_stage_roman.usda", "sunward_three_quarter", epoch_tdb, tdb_from_jd(jd_from_tdb(epoch_tdb) + 4.0), "Roman", "sunward", overlay={"inset": True, "arrows": True}),
        Shot("shield edge and aperture", 15, f"{st}/flight_stage_roman.usda", "shield_edge", tdb_from_jd(jd_from_tdb(epoch_tdb) + 4.0), tdb_from_jd(jd_from_tdb(epoch_tdb) + 7.0), "Roman", "sunward", overlay={"inset": True, "arrows": True}),
        Shot("transport: pause, step, rewind", 15, f"{st}/flight_stage_roman.usda", "optics_three_quarter", tdb_from_jd(jd_from_tdb(epoch_tdb) + 7.0), tdb_from_jd(jd_from_tdb(epoch_tdb) + 4.0), "Roman", "dark_side", overlay={"inset": True, "arrows": True, "rewind": True}),
        Shot("final context", 10, f"{ov}/overview_roman.usda", "orbit_oblique", epoch_tdb, None, "Roman", "overview", overlay={"labels": True}),
    ]

    def epoch_film(craft: str, overview: str, stage: str) -> list[Shot]:
        return [
            Shot("configured epoch in context", 12, f"{ov}/{overview}", "solar_overview", epoch_tdb, None, craft, "overview", overlay={"scale": True, "labels": True, "held": True}),
            Shot("scale transition to sunward view", 10, f"{st}/{stage}", "sunward_three_quarter", epoch_tdb, None, craft, "sunward", overlay={"inset": True, "arrows": True, "held": True, "transition": True}),
            Shot("shield tour", 9, f"{st}/{stage}", "shield_edge", epoch_tdb, None, craft, "sunward", overlay={"inset": True, "arrows": True, "held": True}),
            Shot("optical side", 7, f"{st}/{stage}", "optics_three_quarter", epoch_tdb, None, craft, "dark_side", overlay={"inset": True, "arrows": True, "held": True}),
            Shot("body inspection sweep", 7, f"{st}/{stage}", "body_inspection", epoch_tdb, None, craft, "sunward", overlay={"inset": True, "arrows": True, "held": True}, inspection_sweep_deg=120.0),
            Shot("live maneuver branch (recorded)", 33, f"{st}/{stage}", "orbital_follow", epoch_tdb, None, craft, "sunward", overlay={"inset": True, "arrows": True, "held": True, "maneuver": True}),
            Shot("restored epoch and camera", 12, f"{st}/{stage}", "sunward_three_quarter", epoch_tdb, None, craft, "sunward", overlay={"inset": True, "arrows": True, "held": True}),
        ]

    shared0 = max(j0, r0)
    dual = [
        Shot("both observatories in solar context", 12, f"{ov}/overview_dual.usda", "solar_overview", shared0, None, "JWST", "overview", overlay={"scale": True, "labels": True, "dual": True}),
        Shot("earth-L2 map with both paths", 24, f"{ov}/overview_dual.usda", "orbit_oblique", shared0, r1, "JWST", "overview", overlay={"labels": True, "dual": True}),
        Shot("top view", 6, f"{ov}/overview_dual.usda", "orbit_top", r1, None, "JWST", "overview", overlay={"labels": True, "dual": True}),
        Shot("seek to the shared epoch", 8, f"{ov}/overview_dual.usda", "orbit_oblique", r1, epoch_tdb, "JWST", "overview", overlay={"labels": True, "dual": True, "seek": True}),
        Shot("JWST sunward", 14, f"{st}/flight_stage_jwst.usda", "sunward_three_quarter", epoch_tdb, None, "JWST", "sunward", overlay={"inset": True, "arrows": True, "dual": True, "transition": True}),
        Shot("JWST shield edge", 10, f"{st}/flight_stage_jwst.usda", "shield_edge", epoch_tdb, None, "JWST", "sunward", overlay={"inset": True, "arrows": True, "dual": True}),
        Shot("JWST optics", 8, f"{st}/flight_stage_jwst.usda", "optics_three_quarter", epoch_tdb, None, "JWST", "dark_side", overlay={"inset": True, "arrows": True, "dual": True}),
        Shot("Roman sunward", 14, f"{st}/flight_stage_roman.usda", "sunward_three_quarter", epoch_tdb, None, "Roman", "sunward", overlay={"inset": True, "arrows": True, "dual": True, "transition": True}),
        Shot("Roman aperture", 10, f"{st}/flight_stage_roman.usda", "optics_three_quarter", epoch_tdb, None, "Roman", "dark_side", overlay={"inset": True, "arrows": True, "dual": True}),
        Shot("return to the dual map, fast forward", 30, f"{ov}/overview_dual.usda", "orbit_oblique", epoch_tdb, r1, "JWST", "overview", overlay={"labels": True, "dual": True}),
        Shot("final reference", 14, f"{ov}/overview_dual.usda", "orbit_oblique", r1, None, "JWST", "overview", overlay={"labels": True, "dual": True}),
    ]
    return {"jwst_flight_replay": jwst_replay, "roman_flight_replay": roman_replay, "jwst_flight_epoch": epoch_film("JWST", "overview_jwst.usda", "flight_stage_jwst_epoch.usda"), "roman_flight_epoch": epoch_film("Roman", "overview_roman.usda", "flight_stage_roman_epoch.usda"), "dual_observatory": dual}


def build_manifest(name: str, shots: list[Shot], *, fps: int, width: int, height: int, rt_subframes: int, out_dir: Path, data_dir: Path) -> dict:
    """Resolve every output frame to presentation time, mission epoch, stage, preset, focus, exposure, and overlay flags; both shot endpoints are included."""
    frames = []
    presentation_s = 0.0
    for shot in shots:
        n = max(2, int(round(shot.seconds * fps)))
        ja = jd_from_tdb(shot.epoch_start_tdb)
        jb = jd_from_tdb(shot.epoch_end_tdb) if shot.epoch_end_tdb else ja
        for i in range(n):
            u = i / (n - 1)
            frames.append({
                "index": len(frames), "presentation_s": round(presentation_s + i / fps, 6), "shot": shot.name, "kind": shot.kind, "stage": shot.kind,
                "jd_tdb": ja + u * (jb - ja), "epoch_tdb": tdb_from_jd(ja + u * (jb - ja)), "preset": shot.preset, "focus": shot.focus, "exposure": shot.exposure,
                "rate_label": rate_label(shot), "overlay": shot.overlay, "inspection_azimuth_deg": u * shot.inspection_sweep_deg if shot.inspection_sweep_deg else 0.0,
                "data_dir": str(data_dir), "shot_frame": i, "shot_frames": n,
            })
        presentation_s += shot.seconds
    return {"schema": "digital-twin-demo-film-manifest-v1", "name": name, "fps": fps, "width": width, "height": height, "rt_subframes": rt_subframes, "out_dir": str(out_dir), "duration_s": presentation_s, "frame_count": len(frames), "shots": [{"name": s.name, "seconds": s.seconds, "preset": s.preset, "stage": s.kind, "epoch_start_tdb": s.epoch_start_tdb, "epoch_end_tdb": s.epoch_end_tdb, "rate": rate_label(s), "exposure": s.exposure} for s in shots], "frames": frames}


# ------------------------------------------------------------------ compositor
TELEMETRY_ROWS = (
    ("sun_distance_km", "Sun distance", "{:,.0f} km"),
    ("sun_speed_km_s", "Heliocentric speed", "{:.3f} km/s"),
    ("earth_distance_km", "Earth distance", "{:,.0f} km"),
    ("earth_speed_km_s", "Geocentric speed", "{:.3f} km/s"),
    ("moon_distance_km", "Moon distance", "{:,.0f} km"),
    ("l2_distance_km", "To L2 marker (approx.)", "{:,.0f} km"),
    ("rot_speed_km_s", "Rotating-frame speed", "{:.4f} km/s"),
    ("sun_sc_earth_angle_deg", "Sun-craft-Earth angle", "{:.2f} deg"),
    ("shield_normal_sun_angle_deg", "Sunward axis to Sun", "{:.2f} deg"),
    ("boresight_elongation_deg", "Boresight elongation", "{:.2f} deg"),
    ("a_sun_m_s2", "Solar gravity", "{:.3e} m/s^2"),
    ("a_earth_m_s2", "Earth gravity", "{:.3e} m/s^2"),
    ("a_moon_m_s2", "Lunar gravity", "{:.3e} m/s^2"),
    ("srp_modeled_m_s2", "Radiation pressure (modelled)", "{:.2e} m/s^2"),
    ("irradiance_w_m2", "Solar irradiance", "{:.1f} W/m^2"),
)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for candidate in knob("DT_FILM_FONTS", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf,/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf").split(","):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()


def project_point(point_world: np.ndarray, camera_pose: dict, width: int, height: int) -> tuple[float, float] | None:
    """Pixel of a world point through the camera's world matrix and USD intrinsics; None when behind the camera."""
    rows = camera_pose.get("world_matrix_rows")
    if not rows:
        return None
    m = np.asarray(rows, dtype=np.float64)
    # USD matrices act on row vectors: p_world = p_cam * M, so p_cam = p_world * M^-1
    inv = np.linalg.inv(m)
    p = np.append(np.asarray(point_world, dtype=np.float64), 1.0) @ inv
    x, y, z = p[:3] / p[3]
    if z >= -1e-9:
        return None
    focal = float(camera_pose.get("focal_length") or 0.0)
    h_ap = float(camera_pose.get("horizontal_aperture") or 0.0)
    if focal <= 0.0 or h_ap <= 0.0:
        return None
    v_ap = h_ap * height / width
    u = (x / -z) * focal / h_ap
    v = (y / -z) * focal / v_ap
    return (width * (0.5 + u), height * (0.5 - v))


def _arrow(draw: ImageDraw.ImageDraw, start, end, color, label: str, font) -> None:
    draw.line([start, end], fill=color, width=3)
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy) or 1.0
    ux, uy = dx / length, dy / length
    head = 12
    left = (end[0] - head * ux + head * 0.5 * uy, end[1] - head * uy - head * 0.5 * ux)
    right = (end[0] - head * ux - head * 0.5 * uy, end[1] - head * uy + head * 0.5 * ux)
    draw.polygon([end, left, right], fill=color)
    draw.text((end[0] + 6, end[1] + 6), label, fill=color, font=font)


def composite_frame(clean_png: Path, receipt: dict, manifest_row: dict, out_png: Path, *, trail_xy_km: np.ndarray | None, trail_current_km: tuple[float, float] | None, film_name: str) -> dict:
    """Draw the delivery overlay over the clean frame from the receipt's own numbers; the clean frame is never modified."""
    image = Image.open(clean_png).convert("RGBA")
    width, height = image.size
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    big, small = _font(int(height * 0.036)), _font(int(height * 0.019))
    pad = int(height * 0.02)
    telemetry = receipt.get("telemetry", {})
    overlay = manifest_row.get("overlay", {})
    # header: film and shot, mode and camera, rate
    draw.rectangle([0, 0, width, int(height * 0.11)], fill=(0, 0, 0, 120))
    draw.text((pad, pad), f"{film_name.replace('_', ' ')}  |  {manifest_row['shot']}", fill=(255, 255, 255, 255), font=big)
    mode = "Epoch Inspection" if manifest_row.get("rate_label") == "epoch held" else receipt.get("mode", "Reference Replay")
    if overlay.get("maneuver"):
        mode = "Live Maneuver (recorded branch)"
    if receipt.get("kind") == "truescale":
        frame_name = "rotating Sun-Earth frame centred on Earth, true scale, camera-relative"
    else:
        frame_name = "rotating Sun-Earth frame at the L2 marker" if manifest_row["preset"].startswith("orbit_") else ("heliocentric ecliptic, display-scaled" if manifest_row["preset"] == "solar_overview" else "spacecraft-following, ecliptic-parallel axes")
    draw.text((pad, pad + int(height * 0.045)), f"mode {mode}   camera {manifest_row['preset'].replace('_', ' ')}   frame {frame_name}", fill=(220, 220, 220, 255), font=small)
    draw.text((pad, pad + int(height * 0.07)), f"rate {manifest_row['rate_label']}" + ("   REWIND (history playback; velocity arrow keeps the forward-time convention)" if overlay.get("rewind") else "") + ("   SCALE TRANSITION" if overlay.get("transition") else ""), fill=(255, 200, 80, 255), font=small)
    if (receipt.get("exposure") or {}).get("preset") == "dark_side":
        draw.text((pad, pad + int(height * 0.095)), "anti-sun side: one Sun, no fill light modelled, the cold side is genuinely dark; exposure ISO 800 f/4 1/20 s", fill=(160, 200, 255, 255), font=small)
    # epoch, top right
    utc = telemetry.get("datetime_utc", "")
    epoch = f"{receipt.get('epoch_tdb', manifest_row['epoch_tdb'])} TDB"
    draw.text((width - pad - draw.textlength(epoch, font=big), pad), epoch, fill=(255, 255, 255, 255), font=big)
    if utc:
        text = f"{utc} UTC"
        draw.text((width - pad - draw.textlength(text, font=small), pad + int(height * 0.045)), text, fill=(200, 200, 200, 255), font=small)
    # telemetry block, left
    lines = []
    for key, label, fmt in TELEMETRY_ROWS:
        value = telemetry.get(key)
        if isinstance(value, int | float) and value == value:
            lines.append(f"{label:<30}{fmt.format(value):>18}")
    window = telemetry.get("elongation_in_window")
    if isinstance(window, int | float):
        lines.append(f"{'Elongation window':<30}{('inside' if window >= 0.5 else 'OUTSIDE'):>18}")
    dual = receipt.get("dual") or {}
    if overlay.get("dual") and isinstance(dual.get("separation_km"), int | float):
        lines.append(f"{'JWST-Roman separation':<30}{dual['separation_km']:>14,.0f} km")
        lines.append(f"{'relative speed':<30}{dual['relative_speed_km_s']:>13.3f} km/s")
    pilot = receipt.get("pilot") or {}
    if overlay.get("maneuver") and pilot:
        speed = float(pilot.get("speed_m_s") or 0.0)
        rates = pilot.get("angular_velocity_deg_s") or [0.0, 0.0, 0.0]
        wheel = pilot.get("wheel_momentum_nms") or [0.0, 0.0, 0.0]
        lines.append("")
        lines.append(f"{'Live Maneuver branch (recorded)':<30}{'physics t = ' + format(float(pilot.get('t_s') or 0.0), '.1f') + ' s':>18}")
        lines.append(f"{'Delta-v accumulated':<30}{float(pilot.get('delta_v_m_s') or 0.0) * 1000.0:>15.2f} mm/s")
        lines.append(f"{'Speed vs reference':<30}{speed * 1000.0:>15.2f} mm/s")
        lines.append(f"{'Body rate (x, y, z)':<30}{format(rates[0], '.3f') + ' ' + format(rates[1], '.3f') + ' ' + format(rates[2], '.3f'):>14} deg/s")
        lines.append(f"{'Wheel momentum |h|':<30}{(wheel[0]**2 + wheel[1]**2 + wheel[2]**2) ** 0.5:>13.2f} N m s")
        lines.append(f"{'Thrust clamp / torque clamp':<30}{'50 N / 5 N m':>18}")
    if lines:
        box_h = int(len(lines) * height * 0.026 + pad)
        top = int(height * 0.13)
        draw.rectangle([pad // 2, top - pad // 2, int(width * 0.36), top + box_h], fill=(0, 0, 0, 130))
        draw.text((pad, top), f"{receipt.get('focus', manifest_row['focus'])} telemetry (validated tables)", fill=(255, 200, 80, 255), font=small)
        for i, line in enumerate(lines):
            draw.text((pad, top + int((i + 1) * height * 0.026)), line, fill=(235, 235, 235, 255), font=small)
    # arrows in the close view, from the spacecraft centre along the receipt's unit vectors
    state = receipt.get("state") or {}
    pose = receipt.get("camera_pose") or {}
    if overlay.get("arrows") and pose and state:
        centre = np.zeros(3)
        origin = project_point(centre, pose, width, height)
        if origin:
            for key, color, label in (("sun_dir", (255, 220, 80, 255), "to Sun"), ("vel_dir", (120, 200, 255, 255), "velocity (forward time)"), ("earth_dir", (120, 255, 160, 255), "to Earth")):
                vec = np.array([state.get(f"{key}_x", 0.0), state.get(f"{key}_y", 0.0), state.get(f"{key}_z", 0.0)])
                tip = project_point(centre + vec * float(knob("DT_FILM_ARROW_M", "30")), pose, width, height)
                if tip:
                    _arrow(draw, origin, tip, color, label, small)
    # orbit inset, bottom right: the rotating-frame trail with the current marker
    if overlay.get("inset") and trail_xy_km is not None and len(trail_xy_km) > 1:
        inset_w, inset_h = int(width * 0.22), int(height * 0.28)
        x0, y0 = width - inset_w - pad, height - inset_h - pad - int(height * 0.05)
        draw.rectangle([x0, y0, x0 + inset_w, y0 + inset_h], fill=(0, 0, 0, 150), outline=(200, 200, 200, 255))
        xs, ys = trail_xy_km[:, 0], trail_xy_km[:, 1]
        span = max(float(np.ptp(xs)), float(np.ptp(ys)), 1.0) * 1.15
        cx, cy = float((xs.max() + xs.min()) / 2), float((ys.max() + ys.min()) / 2)

        def to_px(x, y):
            return (x0 + inset_w / 2 + (x - cx) / span * inset_w * 0.9, y0 + inset_h / 2 - (y - cy) / span * inset_h * 0.9)

        points = [to_px(x, y) for x, y in zip(xs, ys, strict=True)]
        draw.line(points, fill=(255, 190, 60, 255), width=2)
        if trail_current_km:
            px, py = to_px(*trail_current_km)
            draw.ellipse([px - 6, py - 6, px + 6, py + 6], fill=(255, 255, 255, 255))
        draw.text((x0 + 6, y0 + 4), "orbit inset: rotating frame about L2, km", fill=(220, 220, 220, 255), font=small)
        draw.text((x0 + 6, y0 + inset_h - int(height * 0.03)), f"span {span:,.0f} km", fill=(200, 200, 200, 255), font=small)
    # scale note for display-scaled views
    if overlay.get("scale"):
        draw.text((pad, height - pad - int(height * 0.03)), "display scale: 1 stage metre = 1,000 km; Sun, Earth, Moon and craft glyphs enlarged for visibility; positions physical", fill=(200, 200, 200, 255), font=small)
    # footer: provenance and frame index
    prov = receipt.get("provenance") or {}
    footer = f"trajectory {prov.get('trajectory_kind', 'unknown')}  |  attitude {prov.get('attitude_kind', 'unknown')}  |  alignment {prov.get('alignment', 'unknown')}  |  frame {manifest_row['index']:06d}  t={manifest_row['presentation_s']:.2f}s"
    draw.rectangle([0, height - int(height * 0.045), width, height], fill=(0, 0, 0, 120))
    draw.text((pad, height - int(height * 0.038)), footer[: int(width / (height * 0.011))], fill=(200, 200, 200, 255), font=small)
    out = Image.alpha_composite(image, layer).convert("RGB")
    out_png.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(".tmp.png")
    out.save(tmp)
    tmp.replace(out_png)
    return {"index": manifest_row["index"], "delivery": out_png.name, "clean": clean_png.name, "lines": len(lines)}


def encode(frames_dir: Path, pattern: str, out_mp4: Path, *, fps: int, crf: int, preset: str) -> dict:
    """Encode the ordered delivery frames with the software H.264 encoder; timing comes from the input frame rate."""
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["ffmpeg", "-y", "-framerate", str(fps), "-start_number", "0", "-i", str(frames_dir / pattern), "-c:v", "libx264", "-crf", str(crf), "-preset", preset, "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({result.returncode}): {result.stderr[-600:]}")
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,nb_frames,r_frame_rate,duration", "-of", "json", str(out_mp4)], capture_output=True, text=True, check=False)
    info = json.loads(probe.stdout)["streams"][0] if probe.returncode == 0 else {}
    return {"file": str(out_mp4), "bytes": out_mp4.stat().st_size, "command": " ".join(cmd), **info}


def trail_for(data_dir: Path, craft: str) -> np.ndarray:
    """Rotating-frame (x, y) trail in km for the inset, from the validated telemetry table."""
    table = pd.read_csv(data_dir / f"telemetry_{craft.lower()}.csv", usecols=["jd_tdb", "rot_x_km", "rot_y_km"])
    return table[["jd_tdb", "rot_x_km", "rot_y_km"]].to_numpy()
