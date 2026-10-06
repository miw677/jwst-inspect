"""Native contact protocol and USD authoring checks; these do not simulate a physical collision."""
from types import ModuleType, SimpleNamespace
import sys

import pytest

from interface.isaac.isaac_contact_monitor import InspectorContactMonitor


@pytest.fixture
def contact_settings(monkeypatch):
    """Isolate the process setting API so startup checks also run on hosts without native USD."""
    values = {"/physics/disableContactProcessing": True}
    calls = []
    def set_bool(name, value):
        calls.append(("set", name, value))
        values[name] = value
    def get(name):
        calls.append(("get", name))
        return values.get(name)
    settings = SimpleNamespace(set_bool=set_bool, get=get, values=values, calls=calls)
    module = ModuleType("isaaclab.app.settings_manager")
    module.get_settings_manager = lambda: settings
    monkeypatch.setitem(sys.modules, "isaaclab.app.settings_manager", module)
    return settings


@pytest.fixture
def contact_startup(monkeypatch, contact_settings):
    """Supply only a configured monitor and runtime subscription; scene authoring is tested separately."""
    monitor = InspectorContactMonitor(None, "/World/envs/env_0/Inspector", stage_id=42)
    monitor._configured = True
    subscriptions, released = [], []
    def subscribe(callback):
        contact_settings.calls.append(("subscribe",))
        subscriptions.append(callback)
        return SimpleNamespace(unsubscribe=lambda: released.append(True))
    physx = ModuleType("omni.physx")
    physx.get_physx_simulation_interface = lambda: SimpleNamespace(subscribe_contact_report_events=subscribe)
    monkeypatch.setitem(sys.modules, "omni.physx", physx)
    return SimpleNamespace(monitor=monitor, settings=contact_settings, subscriptions=subscriptions,
                           released=released, physx=physx)


def test_start_enables_contact_processing_before_subscribing_and_close_leaves_it_enabled(contact_startup):
    native = contact_startup
    native.monitor.start()
    native.monitor.start()
    assert native.settings.calls == [("set", "/physics/disableContactProcessing", False),
                                     ("get", "/physics/disableContactProcessing"), ("subscribe",)]
    assert native.monitor.snapshot() == (False, True)
    native.monitor.close()
    assert native.released == [True]
    assert native.monitor.snapshot() == (None, False)
    assert native.settings.values["/physics/disableContactProcessing"] is False


@pytest.mark.parametrize("remaining_value", [True, None])
def test_disabled_or_unconfirmed_contact_processing_stays_unknown(contact_startup, remaining_value):
    native = contact_startup
    native.settings.get = lambda name: remaining_value
    native.monitor.start()
    assert native.monitor.snapshot() == (None, False)
    assert not native.subscriptions
    assert "could not be enabled" in native.monitor.metadata()["reason"]


def test_contact_setting_failure_stays_unknown_without_subscribing(contact_startup):
    native = contact_startup
    def failed_setting(name, value):
        raise RuntimeError("setting service unavailable")
    native.settings.set_bool = failed_setting
    native.monitor.start()
    assert native.monitor.snapshot() == (None, False)
    assert not native.subscriptions
    assert "setting service unavailable" in native.monitor.metadata()["reason"]


@pytest.fixture
def native_contacts(monkeypatch, contact_settings):
    pxr = pytest.importorskip("pxr")
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateInMemory()
    root = "/World/envs/env_0"
    UsdGeom.Xform.Define(stage, root)
    body = UsdGeom.Xform.Define(stage, root + "/Inspector").GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(body)
    for path in ("Inspector/Shape", "Target/Shape", "Target/Second", "Zones/KeepOut", "SpaceBackground/Planet"):
        prim = UsdGeom.Cube.Define(stage, root + "/" + path).GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
    disabled = UsdGeom.Cube.Define(stage, root + "/Target/Disabled").GetPrim()
    UsdPhysics.CollisionAPI.Apply(disabled).CreateCollisionEnabledAttr(False)

    class Report:
        def __init__(self, prim): self.prim = prim
        @classmethod
        def Apply(cls, prim): return cls(prim)
        def CreateThresholdAttr(self):
            return self.prim.CreateAttribute("physxContactReport:threshold", Sdf.ValueTypeNames.Float)
        def CreateReportPairsRel(self):
            return self.prim.CreateRelationship("physxContactReport:reportPairs")

    monkeypatch.setattr(pxr, "PhysxSchema", SimpleNamespace(PhysxContactReportAPI=Report), raising=False)
    monkeypatch.setattr(pxr, "PhysicsSchemaTools", SimpleNamespace(intToSdfPath=lambda path: Sdf.Path(path)), raising=False)
    event_types = SimpleNamespace(CONTACT_FOUND=1, CONTACT_PERSIST=2, CONTACT_LOST=3)
    registrations, released = [], []
    def subscribe(callback):
        registrations.append(callback)
        return SimpleNamespace(unsubscribe=lambda: released.append(True))
    omni = ModuleType("omni")
    physx = ModuleType("omni.physx")
    physx.get_physx_simulation_interface = lambda: SimpleNamespace(subscribe_contact_report_events=subscribe)
    omni.physx = physx
    for name, module in (("omni", omni), ("omni.physx", physx),
                         ("omni.physx.bindings", ModuleType("omni.physx.bindings")),
                         ("omni.physx.bindings._physx", SimpleNamespace(ContactEventType=event_types))):
        monkeypatch.setitem(sys.modules, name, module)
    return SimpleNamespace(stage=stage, root=root, registrations=registrations, released=released,
                           events=event_types, physx=physx)


def header(native, kind, *, target="Target/Shape", stage_id=42, reverse=False):
    inspector = native.root + "/Inspector"
    target = native.root + "/" + target
    left = (inspector, inspector + "/Shape")
    right = (target.rsplit("/", 1)[0], target)
    if reverse:
        left, right = right, left
    return SimpleNamespace(stage_id=stage_id, type=kind, actor0=left[0], collider0=left[1],
                           actor1=right[0], collider1=right[1])


def test_reports_only_target_colliders_and_preserves_short_contacts(native_contacts):
    native = native_contacts
    before = native.stage.GetRootLayer().ExportToString()
    monitor = InspectorContactMonitor(native.stage, native.root + "/Inspector", stage_id=42)
    assert monitor.snapshot() == (None, False)
    monitor.start()
    monitor.start()
    assert len(native.registrations) == 1
    assert monitor.metadata()["target_collider_count"] == 2
    assert native.stage.GetRootLayer().ExportToString() == before
    assert "physxContactReport:threshold = 0" in native.stage.GetSessionLayer().ExportToString()
    callback = native.registrations[0]
    callback([header(native, 1, stage_id=99), header(native, 1, target="Zones/KeepOut"),
              header(native, 1, target="SpaceBackground/Planet"), header(native, 1, target="Target/Disabled")], [])
    assert monitor.snapshot() == (False, True)
    callback([header(native, 1), header(native, 3)], [])
    assert monitor.snapshot() == (True, True)  # Contact began and ended between two control observations.
    assert monitor.snapshot() == (False, True)
    callback([header(native, 2, reverse=True), header(native, 1, target="Target/Second")], [])
    assert monitor.snapshot() == (True, True)
    callback([header(native, 3)], [])
    assert monitor.snapshot() == (True, True)  # A second shape is still touching, including a sleeping body.
    monitor.reset()
    assert monitor.snapshot() == (False, True)
    monitor.close()
    monitor.close()
    assert native.released == [True] and monitor.snapshot() == (None, False)


def test_native_contact_failure_is_unknown_not_false(native_contacts):
    native = native_contacts
    monitor = InspectorContactMonitor(native.stage, native.root + "/Inspector", stage_id=42)
    monitor.start()
    native.registrations[0]([SimpleNamespace(stage_id=42)], [])
    assert monitor.snapshot() == (None, False)
    assert "could not be decoded" in monitor.metadata()["reason"]
    monitor.close()
    assert native.released == [True]


def test_native_subscription_absence_is_unknown(native_contacts):
    native = native_contacts
    native.physx.get_physx_simulation_interface = lambda: SimpleNamespace(
        subscribe_contact_report_events=lambda callback: None)
    monitor = InspectorContactMonitor(native.stage, native.root + "/Inspector", stage_id=42)
    monitor.start()
    assert monitor.snapshot() == (None, False)
    assert "did not return" in monitor.metadata()["reason"]


def test_missing_collider_does_not_claim_contact_monitoring(native_contacts):
    native = native_contacts
    native.stage.RemovePrim(native.root + "/Target")
    monitor = InspectorContactMonitor(native.stage, native.root + "/Inspector", stage_id=42)
    monitor.start()
    assert native.registrations == [] and monitor.snapshot() == (None, False)
    assert "no enabled collision shapes" in monitor.metadata()["reason"]


def test_subscription_cleanup_failure_does_not_hide_flight_failure(native_contacts, caplog):
    native = native_contacts
    monitor = InspectorContactMonitor(native.stage, native.root + "/Inspector", stage_id=42)
    monitor.start()
    native.registrations[0]([header(native, 1)], [])
    def broken_unsubscribe():
        raise RuntimeError("native shutdown in progress")
    monitor._subscription = SimpleNamespace(unsubscribe=broken_unsubscribe)
    monitor.close()
    assert monitor.snapshot() == (None, False) and not monitor._pairs
    assert "native shutdown in progress" in caplog.text
