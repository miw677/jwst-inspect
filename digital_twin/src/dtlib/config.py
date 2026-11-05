"""Per-stage parameter registry: environment override, then layered YAML (common, target, experiment), then the call-site default."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ENV_PREFIX = "DT_"
RUN_MODES = ("full", "test")


def as_bool(text: Any) -> bool:
    """Parse a truthy string into a bool."""
    if isinstance(text, bool):
        return text
    return str(text).strip().lower() in ("1", "true", "yes", "on")


def as_path(text: Any) -> Path:
    """Parse a path, expanding a leading tilde."""
    return Path(str(text)).expanduser()


def path_resolver(root: Path) -> Callable[[Any], Path]:
    """Return a path caster that resolves a relative value against the given root, so tracked config files travel with the checkout."""
    def cast(text: Any) -> Path:
        path = Path(str(text)).expanduser()
        return path if path.is_absolute() else root / path
    return cast


def as_int_list(text: Any) -> list[int]:
    """Parse a comma-separated integer list."""
    if isinstance(text, list):
        return [int(item) for item in text]
    return [int(part) for part in str(text).replace(" ", "").split(",") if part]


def as_float_list(text: Any) -> list[float]:
    """Parse a comma-separated float list."""
    if isinstance(text, list):
        return [float(item) for item in text]
    return [float(part) for part in str(text).replace(" ", "").split(",") if part]


def as_str_list(text: Any) -> list[str]:
    """Parse a comma-separated string list."""
    if isinstance(text, list):
        return [str(item) for item in text]
    return [part for part in (chunk.strip() for chunk in str(text).split(",")) if part]


@dataclass(frozen=True)
class Knob:
    """One resolved parameter with the provenance of the value that won."""

    name: str
    value: Any
    source: str
    units: str
    valid: str
    note: str


class Registry:
    """Resolves and records every tunable a stage uses, then freezes so none can be added later.

    Accepts one YAML path or an ordered layer list (common, then target, then experiment); a later layer's knob overrides an earlier one's.
    """

    def __init__(self, stage: str, config_path: Path | list[Path] | tuple[Path, ...], *, environ: dict[str, str] | None = None) -> None:
        self.stage = stage
        self.config_paths = [Path(p) for p in (config_path if isinstance(config_path, list | tuple) else [config_path])]
        self._environ = os.environ if environ is None else environ
        self._file: dict[str, Any] = {}
        self._layer_of: dict[str, str] = {}
        self._knobs: dict[str, Knob] = {}
        self._frozen = False
        for layer in self.config_paths:
            if not layer.exists():
                continue
            loaded = yaml.safe_load(layer.read_text(encoding="utf-8"))
            knobs = loaded.get("knobs", {}) if isinstance(loaded, dict) else {}
            for name, entry in knobs.items():
                self._file[name] = entry
                self._layer_of[name] = layer.name
        self.run_mode = self("RUN_MODE", "full", valid="|".join(RUN_MODES), note="full is the release run on full data; test is a reduced pre-check over the same code paths")
        if self.run_mode not in RUN_MODES:
            raise ValueError(f"RUN_MODE={self.run_mode!r} is not one of {', '.join(RUN_MODES)}")

    def __call__(
        self,
        name: str,
        default: Any,
        cast: Callable[[Any], Any] | None = None,
        *,
        test: Any = None,
        units: str = "",
        valid: str = "",
        note: str = "",
    ) -> Any:
        """Resolve one parameter, recording which source supplied it."""
        if self._frozen:
            raise RuntimeError(f"knob {name} requested after the registry froze; every parameter belongs in the parameters section")
        if name in self._knobs:
            raise RuntimeError(f"knob {name} registered twice")

        entry = self._file.get(name)
        file_value = entry.get("value") if isinstance(entry, dict) else entry
        file_units = entry.get("units", "") if isinstance(entry, dict) else ""
        file_valid = entry.get("valid", "") if isinstance(entry, dict) else ""
        file_note = entry.get("note", "") if isinstance(entry, dict) else ""

        # A test-mode alternative is a named parameter rather than a branch, so both modes run one code path; it has
        # already been resolved through its own file and environment lookup, so in test mode it outranks this knob's file value.
        base = default
        source = "default"
        if file_value is not None:
            base = file_value
            source = f"file:{self._layer_of.get(name, self.config_paths[0].name)}"
        if test is not None and getattr(self, "run_mode", "full") == "test":
            base = test
            source = "default_test"
        raw = self._environ.get(f"{ENV_PREFIX}{name}")
        if raw is not None:
            base = raw
            source = "env"

        caster = cast if cast is not None else (type(default) if isinstance(default, bool | int | float) else None)
        if caster is bool:
            caster = as_bool
        value = caster(base) if caster is not None and not isinstance(base, type(None)) else base

        self._knobs[name] = Knob(name, value, source, units or file_units, valid or file_valid, note or file_note)
        return value

    def freeze(self) -> str:
        """Close the registry and return the sha256 of the resolved configuration."""
        self._frozen = True
        return self.config_hash

    @property
    def frozen(self) -> bool:
        return self._frozen

    @property
    def config_hash(self) -> str:
        payload = json.dumps({name: str(knob.value) for name, knob in sorted(self._knobs.items())}, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def values(self) -> dict[str, Any]:
        """Return the resolved value of every knob by name."""
        return {name: knob.value for name, knob in self._knobs.items()}

    def rows(self) -> list[dict[str, Any]]:
        """Return the resolved configuration as table rows."""
        return [
            {"knob": k.name, "value": str(k.value), "source": k.source, "units": k.units, "valid": k.valid, "note": k.note}
            for k in sorted(self._knobs.values(), key=lambda knob: knob.name)
        ]

    def to_yaml(self) -> str:
        """Serialise the resolved configuration for storage beside the artifacts."""
        payload = {
            "stage": self.stage,
            "config_hash": self.config_hash,
            "layers": [str(path) for path in self.config_paths],
            "knobs": {r["knob"]: r for r in self.rows()},
        }
        return yaml.safe_dump(payload, sort_keys=True)

    def __len__(self) -> int:
        return len(self._knobs)
