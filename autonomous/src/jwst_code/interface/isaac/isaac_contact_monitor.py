"""Observe native Inspector/target contacts without changing collision geometry or mission rules."""
from __future__ import annotations

import logging


class InspectorContactMonitor:
    """Own contact-report setup, native subscription and one-control-step contact evidence."""

    def __init__(self, stage, inspector_path, *, stage_id):
        self.available = False
        self.reason = "Contact reporting has not started"
        self._subscription = None
        self._stage_id = int(stage_id)
        self._inspector_path = str(inspector_path)
        self._target_colliders = set()
        self._pairs = set()
        self._step_contact = False
        self._configured = False
        try:
            from pxr import PhysicsSchemaTools, PhysxSchema, Usd, UsdPhysics
            from omni.physx.bindings._physx import ContactEventType

            self._decode_path = PhysicsSchemaTools.intToSdfPath
            self._contact_types = ContactEventType
            body = stage.GetPrimAtPath(self._inspector_path)
            if not body or not body.HasAPI(UsdPhysics.RigidBodyAPI):
                raise ValueError("Inspector rigid body is unavailable")
            mount_path = self._inspector_path.rsplit("/", 1)[0]
            mount = stage.GetPrimAtPath(mount_path)
            inspector_colliders = 0
            excluded = {"Inspector", "Zones", "InspectionZonesV2", "FlightGuides", "SpaceBackground", "Environment"}
            for prim in Usd.PrimRange(mount, Usd.TraverseInstanceProxies()):
                if not prim.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                if UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get() is False:
                    continue
                path = str(prim.GetPath())
                if path == self._inspector_path or path.startswith(self._inspector_path + "/"):
                    inspector_colliders += 1
                elif path.removeprefix(mount_path + "/").split("/")[0] not in excluded:
                    self._target_colliders.add(path)
            if not inspector_colliders or not self._target_colliders:
                raise ValueError("Inspector or target has no enabled collision shapes")
            # A session-only sensor override leaves the pinned USD assets and their collision shapes unchanged.
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                report = PhysxSchema.PhysxContactReportAPI.Apply(body)
                report.CreateThresholdAttr().Set(0.0)
                # Empty reportPairs requests all body contacts; exact target colliders are filtered below.
                report.CreateReportPairsRel().SetTargets([])
            self._configured = True
        except (ImportError, AttributeError, RuntimeError, ValueError) as exc:
            self.reason = f"Native contact reporting unavailable: {exc}"

    def start(self):
        """Subscribe after scene/solver initialization; no substitute estimate is used if unsupported."""
        if not self._configured or self._subscription is not None:
            return
        try:
            from isaaclab.app.settings_manager import get_settings_manager
            from omni.physx import get_physx_simulation_interface

            # Isaac Lab disables CPU contact processing by default; a subscription alone produces no reports.
            settings = get_settings_manager()
            settings.set_bool("/physics/disableContactProcessing", False)
            if settings.get("/physics/disableContactProcessing") is not False:
                raise RuntimeError("PhysX contact processing could not be enabled")
            self._subscription = get_physx_simulation_interface().subscribe_contact_report_events(self._on_contact)
            if self._subscription is None:
                raise RuntimeError("PhysX did not return a contact subscription")
            self.available, self.reason = True, ""
        except (ImportError, AttributeError, RuntimeError) as exc:
            self.available = False
            self.reason = f"Native contact reporting unavailable: {exc}"

    def snapshot(self):
        """Return contact at any physics substep in this control step, retaining persistent touching pairs."""
        detected = bool(self._pairs or self._step_contact) if self.available else None
        self._step_contact = False
        return detected, self.available

    def reset(self):
        """Forget the previous episode's contact pairs after an explicit physical reset."""
        self._pairs.clear()
        self._step_contact = False

    def close(self):
        """Release the callback before its stage or rigid body is destroyed."""
        subscription, self._subscription = self._subscription, None
        self.available = False
        try:
            if subscription is not None:
                subscription.unsubscribe()
        except Exception as exc:
            # Cleanup must reach the native environment and retain an earlier flight failure.
            self.reason = f"Native contact subscription cleanup failed: {exc}"
            logging.getLogger(__name__).warning(self.reason)
        finally:
            self.reset()

    def metadata(self):
        """Identify the capability and failure reason without claiming unobserved collision evidence."""
        return {"available": self.available, "source": "physx_contact_report", "reason": self.reason,
                "inspector_prim": self._inspector_path, "target_collider_count": len(self._target_colliders)}

    def _on_contact(self, headers, _data):
        """Copy pair identity from ephemeral native headers; distance-to-target is never a contact test."""
        if not self.available:
            return
        try:
            for header in headers:
                if int(header.stage_id) != self._stage_id:
                    continue
                actor0, actor1 = (str(self._decode_path(getattr(header, name))) for name in ("actor0", "actor1"))
                collider0, collider1 = (str(self._decode_path(getattr(header, name)))
                                        for name in ("collider0", "collider1"))
                if not ((actor0 == self._inspector_path and collider1 in self._target_colliders)
                        or (actor1 == self._inspector_path and collider0 in self._target_colliders)):
                    continue
                pair = tuple(sorted((collider0, collider1)))
                if header.type == self._contact_types.CONTACT_LOST:
                    self._pairs.discard(pair)
                elif header.type in (self._contact_types.CONTACT_FOUND, self._contact_types.CONTACT_PERSIST):
                    self._pairs.add(pair)
                    self._step_contact = True
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            # Callback errors must not leave a stale False that looks like verified absence of collision.
            self.available = False
            self.reason = f"Native contact report could not be decoded: {exc}"
