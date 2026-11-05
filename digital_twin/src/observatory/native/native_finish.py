"""Retain the identified generated scene and physical snapshot before native shutdown."""

import asyncio
import os
import uuid

import omni.kit.app
import omni.usd

from observatory.common import atomic_json, sha256
from observatory.recorder import serializable
from observatory.runtime import Runtime

r = Runtime.active_instance
if r.session != os.environ["OBS_SESSION_ID"] or omni.usd.get_context().get_stage() != r.stage:
    raise RuntimeError("refuse to close a different native session or stage")
directory = r.root / "outputs/session_closure" / r.session / uuid.uuid4().hex
directory.mkdir(parents=True)

# the world snapshot carries immutable provenance views beside arrays; the recorder's serializer already knows every kind
snapshot = serializable(r.snapshot)
scene = directory / "scene.usdc"
if not r.stage.Export(str(scene)):
    raise RuntimeError("generated scene export failed; native session remains open")
atomic_json(
    directory / "state.json",
    {
        "identity": r.identity(),
        "state": r.state(),
        "snapshot": snapshot,
        "eye_m": r.eye.tolist(),
        "rotation": r.rotation.tolist(),
        "origin_m": r.origin.tolist(),
        "sky": r.sky.state(),
        "scene": str(scene),
        "scene_sha256": sha256(scene),
    },
)
r.activity.emit("session.saved_for_shutdown", directory=str(directory), scene=str(scene))


async def finish():
    await asyncio.shield(r.close())
    omni.usd.get_context().set_pending_edit(False)
    omni.kit.app.get_app().post_quit(0)
    print(f"Native shutdown requested after retained scene, snapshot and asynchronous cleanup: {directory}", flush=True)


shutdown_task = asyncio.ensure_future(finish())


def finished(task):
    if task.cancelled():
        r.activity.emit("session.shutdown.cancelled", directory=str(directory))
    elif task.exception():
        r.activity.emit("session.shutdown.failed", directory=str(directory), message=f"{type(task.exception()).__name__}: {task.exception()}")


shutdown_task.add_done_callback(finished)
