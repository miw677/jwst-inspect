"""Exercise native pointer input through the installed Kit UI query and input APIs."""

import uuid

import numpy as np

from observatory.common import atomic_json
from observatory.native_ui_validation import NativeDirector
from observatory.runtime import Runtime


async def checks():
    r = Runtime.active_instance
    out = r.root / "outputs/validation/native_buttons" / r.session / uuid.uuid4().hex
    out.mkdir(parents=True)
    rows = []
    physical = r.snapshot["states"].copy()
    if r.playing or r.physics.future:
        raise RuntimeError("pause and settle physical state before native pointer validation")
    navigator = NativeDirector(r)
    try:
        await navigator.prepare()
        for target in r.ref.names:
            if not r.snapshot["active"][r.ref.indices[target]]:
                continue
            control = navigator.select(target, "focus")
            result = await navigator.click(control)
            if r.focus != target or r.transition:
                raise RuntimeError(f"focus button did not settle on {target}")
            if not np.array_equal(physical, r.snapshot["states"]):
                raise RuntimeError("native focus changed physical state")
            rows.append({"target": target, **result, "eye_m": r.eye.tolist(), "origin_m": r.origin.tolist()})
            if target in r.ref.crafts:
                from observatory.telescope_views import PRESETS

                for preset in PRESETS:
                    view = await navigator.click(navigator.select(preset.replace("_", " "), "preset"))
                    if r.preset != preset or r.transition:
                        raise RuntimeError(f"telescope view button did not settle on {target} {preset}")
                    if not np.array_equal(physical, r.snapshot["states"]):
                        raise RuntimeError("native telescope view changed physical state")
                    rows[-1].setdefault("inspection_views", []).append({"preset": preset, **view, "eye_m": r.eye.tolist(), "target_m": r.target.tolist()})
            atomic_json(out / "progress.json", {"status": "running", "checks": rows})
        await navigator.restore()
        atomic_json(
            out / "result.json",
            {
                "status": "passed",
                "checks": rows,
                "physical_state_unchanged": True,
                "input_backend": "installed omni.kit.ui_test pointer emulation, not direct callback invocation",
                "scope": "every active native focus button; other controls and complete tour require separate matrix",
            },
        )
        r.activity.emit("validation.buttons.completed", path=str(out / "result.json"))
    except Exception as exc:
        atomic_json(out / "result.json", {"status": "failed", "checks": rows, "error": str(exc)})
        raise
    finally:
        await navigator.restore()


validation_task = Runtime.active_instance.track_task(checks(), "native_button_validation")
