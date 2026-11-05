"""Validate published target reuse and state-provider handoff without Kit or a GPU context."""

import argparse
import json
import os
import sys
import uuid
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

study = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from extract_spacecraft import compose_target

from dtlib import scratch
from observatory.common import atomic_json, sha256, utc
from observatory.ephemeris import Reference
from observatory.kinematics import reference_accelerations, rotating_rate
from observatory.state_provider import StateBoundary, contract_schema, packet_from_snapshot, policy_observations, world_metadata


def consume(attempt, directory, target_config):
    attempt = Path(attempt).resolve()
    directory = Path(directory).resolve()
    private = [folder.resolve() for folder in scratch.private_scratches(os.environ["USER"])]
    if not directory.is_relative_to(attempt) or not any(attempt.is_relative_to(folder) for folder in private):
        raise ValueError("consumer outputs must stay inside the selected private attempt")
    if directory.exists():
        raise FileExistsError(f"consumer receipt directory already exists: {directory}")
    directory.mkdir(parents=True)
    metadata = world_metadata(target_config)
    adapter = json.loads(Path(target_config).read_text())
    config_path = attempt / "outputs/config.json"
    config = json.loads(config_path.read_text())
    reference = Reference(attempt, config)
    et = reference.epoch(config["epoch_utc"])
    states, active = reference.states(et)
    orientations = reference.orientations(et, states)
    acceleration = reference_accelerations(reference, et)
    earth, sun = reference.indices["Earth"], reference.indices["Sun"]
    rate = rotating_rate(states[earth] - states[sun], acceleration[earth] - acceleration[sun])
    snapshot = {
        "et": et,
        "clock": reference.clock(et),
        "states": states,
        "active": active,
        "orientations": orientations,
        "mode": "reference",
        "branch": uuid.uuid4().hex,
        "frame_kinematics": {"sun_earth_rotating": {"angular_velocity_inertial_rad_s": rate.tolist()}},
    }
    boundary = StateBoundary(reference.names, reference.epoch)
    lease = boundary.claim("observatory.reference-consumer", "v1", uuid.uuid4().hex, reference.names)
    sources = {*reference.kernel_paths, config_path}
    for body in config["bodies"]:
        if "state_file" in body:
            sources.update(attempt / "inputs/predecessor" / body[key] for key in ("state_file", "sidecar"))
    for craft in reference.crafts.values():
        sources.update(Path(row["source"]) for row in craft.get("refinements", []))
    provenance = {
        "configuration": {"path": str(config_path), "sha256": sha256(config_path)},
        "inputs": [{"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in sorted(sources)],
        "source": "retained SPICE and Horizons reference inputs; handoff fixture, not active dynamics or a Group 3 controller",
        "angular_velocity": "unavailable where the existing snapshot does not supply a measured or modeled rate",
    }
    packet = packet_from_snapshot(snapshot, reference.names, lease, 0, provenance)
    boundary.publish(lease, packet)
    duplicate_rejected = False
    try:
        boundary.claim("second", "v1", uuid.uuid4().hex, reference.names)
    except RuntimeError:
        duplicate_rejected = True
    before = {target["name"]: boundary.query(target["name"], "earth") for target in adapter["targets"]}
    boundary.release(lease)
    external = boundary.claim("consumer.recorded-state", "v1", uuid.uuid4().hex, reference.names)
    replay = packet_from_snapshot(snapshot, reference.names, external, 0, provenance)
    replay["state_kind"] = "recorded"
    boundary.publish(external, replay)
    stale_rejected = False
    try:
        boundary.publish(lease, packet)
    except RuntimeError:
        stale_rejected = True
    rows = []
    for target in adapter["targets"]:
        name = target["name"]
        print(f"Headless consumer target={name} source={target['source']['path']} output={directory}", flush=True)
        flat = compose_target(target, adapter)
        stage = Usd.Stage.Open(flat)
        overrides = 0
        colliders = 0
        masses = 0
        semantics = 0
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
                overrides += 1
            colliders += int(prim.HasAPI(UsdPhysics.CollisionAPI))
            masses += int(prim.HasAPI(UsdPhysics.MassAPI))
            semantics += int(bool(prim.GetAttribute("semantic:class")))
        root = stage.GetDefaultPrim()
        root.CreateAttribute("observatory:stateOwner", Sdf.ValueTypeNames.String).Set(external.provider_id)
        root.CreateAttribute("observatory:originInertialM", Sdf.ValueTypeNames.Double3).Set(Gf.Vec3d(*snapshot["states"][reference.indices[name], :3]))
        root.CreateAttribute("observatory:localFrame", Sdf.ValueTypeNames.String).Set(
            "target mission body frame; physical state and frame orientation retained in sidecar"
        )
        output = directory / f"{name}.usdc"
        temporary = output.with_name(output.stem + ".partial.usdc")
        stage.GetRootLayer().Export(str(temporary))
        os.replace(temporary, output)
        reopened = Usd.Stage.Open(str(output))
        if not reopened or reopened.GetCompositionErrors():
            raise ValueError(f"headless target reload failed: {output}")
        queries = {frame: boundary.query(name, frame) for frame in config["frames"]}
        np.testing.assert_array_equal(queries["earth"]["position_m"], before[name]["position_m"])
        np.testing.assert_array_equal(queries["earth"]["velocity_m_s"], before[name]["velocity_m_s"])
        rows.append(
            {
                "target": name,
                "source": target["source"],
                "output": str(output),
                "sha256": sha256(output),
                "stage": {"meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage), "up_axis": UsdGeom.GetStageUpAxis(stage)},
                "local_rigid_body_solver_overrides": overrides,
                "retained_collision_api_prims": colliders,
                "retained_mass_api_prims": masses,
                "retained_semantic_prims": semantics,
                "queries": queries,
            }
        )
    if not duplicate_rejected or not stale_rejected:
        raise AssertionError("provider ownership gate did not reject dual or stale ownership")
    observations = policy_observations({"physical_truth": {"classification": "truth_label", "value": replay}}, {}, 0.0)
    if observations:
        raise AssertionError("undeclared physical truth leaked into the policy input")
    atomic_json(directory / "world_spec.json", metadata)
    atomic_json(directory / "state_provider.schema.json", contract_schema())
    atomic_json(directory / "state.json", replay)
    result = {
        "schema": "observatory-world-consumer-receipt-v1",
        "utc": utc(),
        "producer": {"state_provider_source_sha256": sha256(study / "src/observatory/state_provider.py"), "target_adapter_sha256": sha256(target_config)},
        "consumer": {"source": str(Path(__file__).resolve()), "sha256": sha256(__file__)},
        "status": "passed",
        "targets": rows,
        "checks": {
            "dual_owner_rejected": duplicate_rejected,
            "stale_owner_rejected": stale_rejected,
            "handoff_preserves_physical_state": True,
            "truth_not_in_policy_observations": True,
        },
        "scope": "CPU-only published high-fidelity composition, explicit solver handoff and frame/time/schema checks; no GPU, Kit, PhysX step, sensor rendering or Group 3 policy claim",
        "ownership": boundary.ownership(),
        "limitations": metadata["limitations"],
    }
    atomic_json(directory / "result.json", result)
    atomic_json(
        directory / "manifest.json",
        {
            "schema": "observatory-world-consumer-manifest-v1",
            "files": [{"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in sorted(directory.iterdir()) if path.is_file()],
        },
    )
    print(f"Headless consumer completed targets={len(rows)} receipt={directory / 'result.json'}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--attempt", required=True, type=Path)
    parser.add_argument("--target-config", type=Path, default=study / "config/observatory/reconstructed_targets.json")
    parser.add_argument("--output-directory", type=Path)
    args = parser.parse_args()
    directory = args.output_directory or args.attempt / "outputs/validation/world_consumer" / uuid.uuid4().hex
    consume(args.attempt, directory, args.target_config)


if __name__ == "__main__":
    main()
