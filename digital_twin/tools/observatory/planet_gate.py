"""Native planet appearance gate: frame every planet at physical dimensions on the live session, read its material binding, capture the viewport and judge the disc for texture; a flat or untextured body fails the gate."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from control import SessionClient
from record_film import action, wait_operation

from observatory.common import atomic_json, knob, sha256, utc
from observatory.planet_appearance import (
    binding_source,
    capture_source,
    colour_waivers,
    disc_statistics,
    gate_record,
    judge,
    judge_earth,
    judge_sun,
    limb_profile,
    read_image,
    texture_statistics,
)

DEFAULT_BODIES = ("Sun", "Mercury", "Venus", "Earth", "Moon", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune")


def earth_sources(binding, attempt):
    """Retain hashes of the bound surface inputs and their terrain provenance for the Earth smoke receipt."""
    evidence = {"land": [], "ocean": [], "terrain_manifests": []}
    seen = set()
    for item in binding.get("textures", []):
        shader = item["shader"]
        role = "land" if shader.endswith("/Land/Color") or (shader.endswith("/Land/Surface") and item.get("input") == "albedo") else "ocean" if shader.endswith("/Ocean/WaterLeaving") or ("/Ocean/" in shader and item.get("input") == "water_leaving") else None
        path = Path(item["file"])
        if role and path.is_file() and (role, path) not in seen:
            evidence[role].append({"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size})
            seen.add((role, path))
    for value in sorted(set(binding.get("terrain_manifests", []))):
        path = Path(value)
        manifest = json.loads(path.read_text())
        evidence["terrain_manifests"].append({"path": str(path), "sha256": sha256(path), "identity": manifest["identity"], "ocean_color": manifest.get("ocean_color")})
    cloud_manifest = attempt / "outputs/earth_layers/manifest.json"
    if cloud_manifest.is_file():
        evidence["earth_layers"] = {"path": str(cloud_manifest), "sha256": sha256(cloud_manifest), "qualification": json.loads(cloud_manifest.read_text())["qualification"]}
    reference = attempt / "outputs/earth_layers/epic_reference/latest.json"
    if reference.is_file():
        record = json.loads(reference.read_text())
        path = Path(record["manifest"])
        if sha256(path) != record["sha256"]:
            raise ValueError("EPIC reference manifest identity changed")
        evidence["epic_reference"] = {**record, "record": json.loads(path.read_text())}
    return evidence


def pooled_texture(images):
    """Stack several tile colour maps side by side after resizing to a common height so texture_statistics reads them as one map."""
    from PIL import Image

    height = min(image.shape[0] for image in images)
    resized = [np.asarray(Image.fromarray(image).resize((max(1, int(image.shape[1] * height / image.shape[0])), height))) for image in images]
    return np.concatenate(resized, axis=1)


def execute(client, code, what):
    response = client.command("simulation.execute_script", {"code": code})
    result = response.get("result", {})
    if response.get("status") != "success" or result.get("status") != "success":
        raise RuntimeError(f"{what}: {response}")
    return result.get("stdout", "")


def tail_marker(log_path, marker, since_offset, stall_s, poll_s):
    """The next line carrying the marker written to the session log after since_offset; the wait is a stall window on the log growing."""
    started = time.monotonic()
    last_size = since_offset
    while True:
        with log_path.open("rb") as handle:
            handle.seek(since_offset)
            chunk = handle.read()
        for line in chunk.decode("utf-8", errors="replace").splitlines():
            if marker in line:
                return json.loads(line.split(marker, 1)[1].strip())
        size = log_path.stat().st_size
        if size != last_size:
            last_size = size
            started = time.monotonic()
        if time.monotonic() - started > stall_s:
            raise RuntimeError(f"no {marker} line within the {stall_s} s stall window")
        time.sleep(poll_s)


def capture_disc(client, log_path, image, stall_s):
    """Capture the viewport to image through the in-Kit writer and return the capture record."""
    offset = log_path.stat().st_size
    execute(client, capture_source(image), f"capture {image.stem}")
    capture = tail_marker(log_path, "PLANET CAPTURE ", offset, stall_s, knob("OBS_FILM_POLL_S", 1.0))
    if not capture["exists"]:
        raise RuntimeError(f"viewport capture did not appear at {image}")
    return capture


def solar_exposure_ladder(client, log_path, out, stall_s, settle_s):
    """Shorten the shutter from the daylight value until the Sun disc is no longer blown out, measuring each step; the ladder is the evidence, not a guessed exposure."""
    seconds = 1.0 / float(knob("OBS_EXPOSURE_SHUTTER_RECIPROCAL", 200.0))
    fstop = float(knob("OBS_EXPOSURE_FNUMBER", 16.0))
    iso = float(knob("OBS_EXPOSURE_ISO", 100.0))
    steps = []
    target = float(knob("OBS_PLANET_GATE_SUN_TARGET_LUMINANCE", 140.0))
    ceiling = float(knob("OBS_PLANET_GATE_SUN_MAX_SATURATED", 0.2))
    for step in range(int(knob("OBS_PLANET_GATE_SUN_LADDER_STEPS", 14))):
        exposure = action(client, "exposure", mode="custom", fstop=fstop, iso=iso, seconds=seconds)
        if exposure.get("status") == "accepted":
            wait_operation(client, exposure["operation"], stall_s, "exposure")
        time.sleep(settle_s)
        image = out / f"Sun_ladder_{step}.png"
        capture = capture_disc(client, log_path, image, stall_s)
        statistics = disc_statistics(read_image(image))
        steps.append({"seconds": seconds, "image": str(image), "sha256": sha256(image), "capture": capture, "statistics": statistics})
        mean = statistics.get("mean_luminance")
        saturated = statistics.get("saturated_fraction", 1.0)
        print(f"Planet gate Sun exposure ladder step={step} seconds={seconds:.3e} mean={mean} saturated={saturated} body_fraction={statistics.get('body_fraction')}", flush=True)
        if statistics.get("verdict") == "no_body":
            break
        if saturated <= ceiling and mean is not None and mean <= target:
            break
        # a blown-out disc reads as 255 everywhere and says nothing about how far over it is, so the ladder descends in coarse stops until the disc reads, then scales by the target over what was read
        coarse = 1.0 / float(knob("OBS_PLANET_GATE_SUN_LADDER_COARSE_STEP", 16.0))
        if saturated > float(knob("OBS_PLANET_GATE_SUN_LADDER_SATURATED_FRACTION", 0.9)):
            seconds *= coarse
        else:
            ratio = target / max(mean or 255.0, 1.0)
            seconds *= max(min(ratio, 0.9), coarse)
    return steps


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connection", type=Path, required=True)
    parser.add_argument("--attempt", type=Path, required=True)
    parser.add_argument("--body", action="append", help="bodies to gate; repeat the flag; default is every planet and the Moon")
    parser.add_argument("--preset", default="body")
    parser.add_argument(
        "--settle-s", type=float, default=knob("OBS_PLANET_GATE_SETTLE_S", 4.0), help="frames the renderer accumulates after arrival before the capture"
    )
    parser.add_argument("--stall-s", type=float, default=knob("OBS_FILM_ACTION_STALL_S", 120.0))
    args = parser.parse_args()
    attempt = args.attempt.resolve()
    bodies = tuple(args.body) if args.body else DEFAULT_BODIES
    connection = json.loads(args.connection.read_text())
    session = connection["session"]
    log_path = Path(connection["log_directory"]) / "isaac.log"
    out = attempt / "outputs/validation/planet_gate" / session / time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out.mkdir(parents=True, exist_ok=True)
    results = {}
    with SessionClient(args.connection) as client:
        exposure = action(client, "exposure", mode="daylight")
        if exposure.get("status") == "accepted":
            wait_operation(client, exposure["operation"], args.stall_s, "exposure")
        sky = action(client, "sky", enhanced=False)
        if sky.get("status") == "accepted":
            wait_operation(client, sky["operation"], args.stall_s, "sky")
        # a trajectory ribbon drawn across a framed disc is judged as the planet's own colour and detail, so the overlays are hidden for the captures and restored after
        state = client.command("observatory.state").get("result") or {}
        overlays = {name: bool(state.get(name, True)) for name in ("paths", "design_paths")}
        for name in overlays:
            action(client, name, visible=False)
        print(f"Planet gate overlays hidden for the captures: {overlays}", flush=True)
        try:
            gate_bodies(client, args, bodies, attempt, out, log_path, session, results)
        finally:
            for name, visible in overlays.items():
                action(client, name, visible=visible)
            print(f"Planet gate overlays restored: {overlays}", flush=True)
    record = {**gate_record(list(bodies), results, attempt), "utc": utc(), "session": session, "complete": True, "overlays_hidden_during_capture": overlays}
    atomic_json(out / "planet_gate.json", record)
    print(f"Planet gate done passed={record['passed']} bodies={len(results)} path={out / 'planet_gate.json'}", flush=True)
    return 0 if record["passed"] else 1


def gate_bodies(client, args, bodies, attempt, out, log_path, session, results):
    """Frame, capture and judge every body in turn, writing the partial record after each."""
    for body in bodies:
        print(f"Planet gate {body}: focusing preset={args.preset}", flush=True)
        focus = action(client, "focus", target=body, preset=args.preset)
        if focus.get("status") == "accepted":
            arrival = wait_operation(client, focus["operation"], args.stall_s, f"focus {body}")
        else:
            arrival = focus
        time.sleep(args.settle_s)
        # the synchronous script's print rides the response; the capture's completion print lands in the session log after the response returned
        stdout = execute(client, binding_source(body), f"binding {body}")
        binding = json.loads(stdout.split("PLANET BINDING ", 1)[1].strip().splitlines()[0])
        image = out / f"{body}.png"
        if body == "Sun":
            # the daylight camera is exposed for a planet; the photosphere is judged under a measured shorter exposure and the daylight exposure is restored afterwards
            ladder = solar_exposure_ladder(client, log_path, out, args.stall_s, args.settle_s)
            capture = capture_disc(client, log_path, image, args.stall_s)
            statistics_row = disc_statistics(read_image(image))
            profile = limb_profile(read_image(image))
            judgement = judge_sun(statistics_row, profile, binding)
            judgement["exposure_ladder"] = ladder
            restore = action(client, "exposure", mode="daylight")
            if restore.get("status") == "accepted":
                wait_operation(client, restore["operation"], args.stall_s, "exposure")
            textures = binding.get("textures") or []
            results[body] = {
                "binding": binding,
                "texture": {"file": textures[0]["file"], "sha256": sha256(Path(textures[0]["file"]))} if textures else None,
                "capture": {**capture, "sha256": sha256(image)},
                "arrival": arrival.get("result") if isinstance(arrival, dict) else arrival,
                "statistics": statistics_row,
                "judgement": judgement,
            }
            print(
                f"Planet gate Sun: verdict={judgement['verdict']} problems={judgement['problems']} limb_over_centre={profile.get('limb_over_centre')} highpass={statistics_row.get('highpass_residual_over_mean')} saturated={statistics_row.get('saturated_fraction')} textures={len(textures)} image={image}",
                flush=True,
            )
            atomic_json(out / "planet_gate.json", {**gate_record(list(bodies), results, attempt), "utc": utc(), "session": session, "complete": False})
            continue
        capture = capture_disc(client, log_path, image, args.stall_s)
        rendered_image = read_image(image)
        statistics_row = disc_statistics(rendered_image)
        # only the colour map shaders (the planet material's Texture, a terrain tile's Color) are compared; a tile also carries ocean and height rasters the gate does not judge
        colour_shaders = tuple(str(knob("OBS_PLANET_GATE_COLOUR_SHADERS", "Texture,Color")).split(","))
        # Earth's tiles bind their land colour through the albedo input of the lit Land/Surface material rather than a separate Color shader
        colour_inputs = tuple(str(knob("OBS_PLANET_GATE_COLOUR_INPUTS", "albedo")).split(","))
        textures = [item for item in (binding.get("textures") or []) if item["shader"].rsplit("/", 1)[-1] in colour_shaders or item.get("input") in colour_inputs]
        if textures:
            # a terrain body's visible tiles each carry a colour map; their statistics are pooled so one ocean or one desert tile does not stand for the disc
            images = [read_image(item["file"]) for item in textures[: int(knob("OBS_PLANET_GATE_MAX_TILE_TEXTURES", 64))]]
            source = texture_statistics(images[0] if len(images) == 1 else pooled_texture(images), statistics_row.get("disc_diameter_px"))
            source_evidence = earth_sources(binding, attempt) if body == "Earth" else None
            judgement = judge_earth(rendered_image, source, binding, source_evidence) if body == "Earth" else judge(statistics_row, source, colour_waivers().get(body))
        else:
            source = None
            source_evidence = None
            judgement = {"verdict": "failed", "problems": ["no texture shader bound to the surface material"]}
        results[body] = {
            "binding": binding,
            "texture": {**source, "file": textures[0]["file"], "sha256": sha256(Path(textures[0]["file"]))} if source else None,
            "capture": {**capture, "sha256": sha256(image)},
            "arrival": arrival.get("result") if isinstance(arrival, dict) else arrival,
            "statistics": statistics_row,
            "source_evidence": source_evidence,
            "judgement": judgement,
        }
        print(
            f"Planet gate {body}: verdict={judgement['verdict']} textures={len(textures)} featureless_source={source['featureless'] if source else None} hue={judgement.get('hue_deg', {}).get('difference')} saturation={judgement.get('saturation')} spread={statistics_row.get('luminance_std_over_mean')} highpass={statistics_row.get('highpass_residual_over_mean')} body_fraction={statistics_row.get('body_fraction')} image={image}",
            flush=True,
        )
        atomic_json(out / "planet_gate.json", {**gate_record(list(bodies), results, attempt), "utc": utc(), "session": session, "complete": False})


if __name__ == "__main__":
    sys.exit(main())
