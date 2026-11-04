"""We read every tunable limit of the harness from the environment through these helpers."""

from __future__ import annotations

import os

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}
_printed: set[str] = set()
_resolved: dict[str, object] = {}
_defaults: dict[str, object] = {}


def knob(name: str, default, cast=None):
    """We return the environment value of NAME cast like DEFAULT, printing the resolved value once."""
    raw = os.environ.get(name)
    if raw is None or raw == "":
        value, source = default, "default"
    else:
        value, source = _cast(name, raw, default if cast is None else cast), "env"
    _resolved[name] = value
    _defaults[name] = default
    if name not in _printed:
        _printed.add(name)
        print(f"knob {name}={value!r} source={source}", flush=True)
    return value


def default_of(name: str):
    """We return the inline default the last read of knob NAME applied, refusing a knob not read yet."""
    if name not in _defaults:
        raise ValueError(f"knob {name} has not been read yet, so its documented default is unknown here")
    return _defaults[name]


def knob_int(name: str, default: int) -> int:
    """We read an integer knob."""
    return int(knob(name, default, int))


def knob_float(name: str, default: float) -> float:
    """We read a float knob."""
    return float(knob(name, default, float))


def knob_bool(name: str, default: bool) -> bool:
    """We read a boolean knob accepting 1, 0, true, false, yes, no, on, off."""
    return bool(knob(name, default, bool))


def knob_str(name: str, default: str) -> str:
    """We read a string knob."""
    return str(knob(name, default, str))


def snapshot(names: list[str]) -> dict:
    """We return the resolved value of each named knob that was read, and the raw environment value for one not read yet."""
    return {name: _resolved[name] if name in _resolved else os.environ.get(name) for name in names}


def cast_value(name: str, raw: str, like):
    """We cast RAW text recorded for knob NAME to the type of LIKE with the rules knob applies, for readers of a recorded knob snapshot."""
    return _cast(name, raw, like)


def _cast(name: str, raw: str, like):
    """We cast RAW to the type of LIKE, failing loudly on a value the type refuses."""
    target = like if isinstance(like, type) else type(like)
    if target is bool:
        lowered = raw.strip().lower()
        if lowered in _TRUE:
            return True
        if lowered in _FALSE:
            return False
        raise ValueError(f"knob {name}={raw!r} is not a boolean; accepted {sorted(_TRUE | _FALSE)}")
    try:
        return target(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"knob {name}={raw!r} does not cast to {target.__name__}") from exc
