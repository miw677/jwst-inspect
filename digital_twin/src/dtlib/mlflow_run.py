"""MLflow tracking for a stage, under the experiment name the registry fixes. Absent credentials are recorded, never faked."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "http://jwst-ws:5000")


@dataclass
class Tracker:
    """A tracking session that reports plainly when tracking is off rather than pretending it is on."""

    experiment: str
    enabled: bool
    reason: str
    run_id: str = ""
    _client: Any = None

    @classmethod
    def open(cls, task_id: str, *, tags: dict[str, str] | None = None, timeout_s: float = 20.0) -> Tracker:
        """Open a tracking run for a task, or return a disabled tracker naming why."""
        experiment = f"digital_twin/{task_id}"
        if not os.environ.get("MLFLOW_TRACKING_USERNAME"):
            return cls(experiment=experiment, enabled=False, reason="credentials_absent")
        os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", str(int(timeout_s)))
        try:
            import mlflow  # noqa: PLC0415

            mlflow.set_tracking_uri(TRACKING_URI)
            mlflow.set_experiment(experiment)
            active = mlflow.start_run(tags=tags or {})
        except Exception as exc:  # noqa: BLE001 - the server being unreachable must not end the stage
            return cls(experiment=experiment, enabled=False, reason=f"server_unreachable:{type(exc).__name__}")
        return cls(experiment=experiment, enabled=True, reason="tracking_on", run_id=active.info.run_id, _client=mlflow)

    def params(self, values: dict[str, Any]) -> None:
        if self.enabled:
            self._client.log_params({k: str(v)[:500] for k, v in values.items()})

    def metrics(self, values: dict[str, float]) -> None:
        if self.enabled:
            self._client.log_metrics({k: float(v) for k, v in values.items()})

    def artifact(self, path: Path) -> None:
        if self.enabled and path.exists():
            self._client.log_artifact(str(path))

    def close(self, status: str = "FINISHED") -> None:
        if self.enabled:
            self._client.end_run(status=status)

    def state(self) -> dict[str, str]:
        """Return the tracking state for the run report."""
        return {"experiment": self.experiment, "enabled": str(self.enabled), "reason": self.reason, "mlflow_run_id": self.run_id, "uri": TRACKING_URI}
