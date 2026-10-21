"""Optional component observation and fresh visits, independent of the original Total NBV.

The engine supplies a deferred geometry reader. No eight-family sampling or candidate construction occurs
until history is enabled or a component task is accepted. Disabling history freezes its ledger; fresh visits
continue to measure only their requested samples, without retroactive credit when history resumes.
"""
from __future__ import annotations

import numpy as np

from autonomous.environment.segment_nbv_planner import (
    REGION_SAMPLE_COLUMNS, SEGMENT_REGIONS, SEGMENT_TELEMETRY_DEFAULTS, SegmentNBVPlanner,
)
from autonomous.environment.surface_survey import SurfaceSurvey


def normalize_history_command(parameters):
    """Require an explicit boolean so CLI, Dashboard and native controls cannot disagree about strings."""
    if not isinstance(parameters, dict) or set(parameters) != {"enabled"} or type(parameters["enabled"]) is not bool:
        raise ValueError("region_history requires exactly one boolean parameter: enabled")
    return dict(parameters)


class RegionalInspection:
    """Own the optional survey and planner while the environment retains flight state and safety rules."""

    def __init__(self, cfg, num_envs, geometry_factory=None, *, commands=True):
        self.cfg, self.num_envs, self.geometry_factory = cfg, num_envs, geometry_factory
        # A history-only flight (BC) measures the eight families but never takes a component task or toggle.
        self.commands = commands
        self.observer = self.planner = None
        self.history_enabled = False
        self.error = ""
        if cfg.inspection_mode == "segment_total_nbv":
            self.ensure_planner()
        if cfg.region_history_enabled:
            self.set_history(True)

    @property
    def available(self):
        """Advertise supported geometry before it is loaded, enabling a first task during Total."""
        return self.geometry_factory is not None and self.num_envs == 1

    @property
    def commands_available(self):
        """Offer component tasks and history toggles only to a flight whose controller follows them."""
        return self.available and self.commands

    def ensure_observer(self):
        """Load labelled geometry once; failure leaves original Total available for continued flight."""
        if self.observer is not None:
            return self.observer
        if not self.available:
            raise ValueError("Regional observation requires a supported single-vehicle scene")
        try:
            geometry = self.geometry_factory()
            if tuple(geometry.region_names) != SEGMENT_REGIONS:
                raise ValueError("Regional observation requires all eight labelled component families")
            self.observer = SurfaceSurvey(geometry, self.cfg, self.num_envs)
        except Exception as exc:
            self.error = f"Regional geometry unavailable: {exc}"
            raise ValueError(self.error) from exc
        self.error = ""
        return self.observer

    def ensure_planner(self):
        """Construct candidate views only for an explicitly requested regional task."""
        if self.planner is None:
            self.planner = SegmentNBVPlanner(self.ensure_observer().geometry, self.cfg, self.num_envs)
        return self.planner

    def set_history(self, enabled):
        """Pause or resume future historical measurement without clearing history or resetting a visit."""
        if enabled:
            self.ensure_observer()
        self.history_enabled = enabled

    def reset(self, indices):
        """Reset episode-owned ledgers; reuse immutable geometry and candidate visibility caches."""
        if self.observer is not None:
            self.observer.reset(indices)
        if self.planner is not None:
            self.planner.reset(indices)
        self.history_enabled = False
        if self.cfg.region_history_enabled:
            self.set_history(True)

    def observe(self, positions, rotations, phases, times):
        """Measure real camera views only while historical observation or a fresh task needs them."""
        active = self.planner is not None and self.planner.active.any()
        if not self.history_enabled and not active:
            return None
        requested = self.planner.requested_samples() if active else None
        return self.observer.observe(positions, rotations, phases, times, requested=requested,
                                     track_history=self.history_enabled)

    def telemetry(self, steps):
        """Publish missing history as null, never zero or a falsely complete historical observation."""
        values = {key: [value] * self.num_envs for key, value in SEGMENT_TELEMETRY_DEFAULTS.items()}
        if self.planner is not None:
            values.update(self.planner.telemetry(self.observer.covered, steps))
        history_keys = (*REGION_SAMPLE_COLUMNS, "whole_sample_coverage", "observed_sample_count",
                        "total_sample_count", "coverage_as_of_step", "selected_sample_coverage")
        if self.history_enabled and self.observer is not None:
            fractions = self.observer.fractions()
            for index, name in enumerate(REGION_SAMPLE_COLUMNS):
                values[name] = fractions[:, index].tolist()
            values["whole_sample_coverage"] = self.observer.covered.mean(axis=1).tolist()
            values["observed_sample_count"] = self.observer.covered.sum(axis=1).tolist()
            values["total_sample_count"] = [len(self.observer.geometry.points)] * self.num_envs
            values["coverage_as_of_step"] = np.asarray(steps).tolist()
        else:
            values.update({key: [None] * self.num_envs for key in history_keys})
        values["region_inspection_available"] = [self.available] * self.num_envs
        values["region_history_enabled"] = [self.history_enabled] * self.num_envs
        values["region_geometry_error"] = [self.error] * self.num_envs
        return values
