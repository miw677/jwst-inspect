"""Coordinate operator intent, solver backpressure and explicitly owned capture holds."""

import math
import uuid

from .common import knob, solver_owned


def bind_commands(registry, runtime):
    from .common import action_parameters

    r = runtime
    registry.update(
        {
            f"simulation.{name}": (lambda action: lambda **params: r.dispatch(action, source="mcp_simulation", **params))(action)
            for name, action in (("play", "play"), ("pause", "pause"), ("stop", "reset"), ("reset", "reset"), ("step", "step"))
        }
    )
    if not hasattr(r, "native_simulation_state"):
        r.native_simulation_state = registry["simulation.get_state"]

    def state():
        native = r.native_simulation_state()
        return {
            **native,
            "status": native.get("status", "success"),
            "session": r.session,
            "timeline_state": "playing" if r.transport.effective_playing else "paused",
            "current_time": r.transport.epoch - r.transport.reset_epoch,
            "native_physics_time_s": native.get("current_time"),
            "transport": r.transport_status(),
        }

    registry["simulation.get_state"] = state
    registry["observatory.transport"] = lambda: {"status": "success", "session": r.session, **r.transport_status()}

    def presentation_catalog():
        # the Director catalog rides on capabilities from the first frame on; the entrypoint registered it before
        # this binding and a later same-session refresh must not lose it (the retained closeout session only carried
        # it because a refresh transaction re-added it, which a fresh launch never ran)
        from . import director

        return director.director_catalog(r)

    registry["observatory.capabilities"] = lambda: {
        "presentation": presentation_catalog(),
        "status": "success",
        "session": r.session,
        "commands": sorted(registry),
        "actions": sorted(r.actions),
        "action_parameters": action_parameters(r.actions),
        "targets": r.targets() if hasattr(r, "targets") else r.ref.names,
        "frames": r.config["frames"],
        "presets": r.camera_presets(),
        "transport": r.transport_status(),
        "prerequisites": {
            "ready": bool(r.first_frame),
            "capture_active": bool(r.capture_hold),
            "terrain_ready": r.terrain.ready,
            "active_targets": [name for index, name in enumerate(r.ref.names) if r.snapshot["active"][index]],
            "surface_targets": list(r.terrain.factory.models) if r.terrain.ready else [],
        },
    }
    if hasattr(r, "encounter"):
        registry["observatory.encounter"] = lambda: {"status": "success", "session": r.session, **r.encounter.state()}
    r.connector_registry = registry


class Transport:
    def __init__(self, epoch, reset_epoch, emit, rate=1.0):
        self.epoch = float(epoch)
        self.reset_epoch = float(reset_epoch)
        self.emit = emit
        self.requested_epoch = self.epoch
        self.pending = False
        self.playing = False
        self.holds = {}
        self.rate = 1.0
        self.closed = False
        self.set_rate(rate)

    def set_playing(self, playing, source):
        self.playing = bool(playing)
        self.emit("transport.intent", source=source, playing=self.playing, holds=list(self.holds.values()))
        return self.state()

    def set_rate(self, value):
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("rate must be finite")
        self.rate = value
        return {"rate_s_s": value, "reverse": "recorded checkpoints and deterministic forward reconstruction" if value < 0 else None}

    def hold(self, owner, reason):
        if not owner or not reason:
            raise ValueError("transport hold requires an owner and reason")
        token = uuid.uuid4().hex
        self.holds[token] = {"owner": owner, "reason": reason}
        self.emit("transport.hold.acquired", token=token, **self.holds[token])
        return token

    def release(self, token):
        if token not in self.holds:
            raise ValueError("unknown or already released transport hold")
        held = self.holds.pop(token)
        self.emit("transport.hold.released", token=token, **held)

    @property
    def effective_playing(self):
        return self.playing and not self.holds and not self.closed

    def next_target(self, elapsed, busy=False, carry_s=0.0):
        """The next physical epoch to request after elapsed wall seconds. The wall time of frames that waited on a pending state or a busy solver is carried into the next request, up to carry_s, so playback holds the requested rate instead of losing every waited frame; carry_s 0 steps one frame at a time."""
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("transport update interval must be finite and nonnegative")
        if not self.effective_playing or self.rate == 0:
            self.carried_s = 0.0
            return None
        carried = min(getattr(self, "carried_s", 0.0) + elapsed, max(float(carry_s), 0.0))
        if self.pending or busy:
            self.carried_s = carried
            return None
        self.carried_s = 0.0
        target = self.epoch + max(elapsed, carried) * self.rate
        return target if target != self.epoch else None

    def submitted(self, epoch):
        if self.pending:
            raise RuntimeError("only one physical target may be pending")
        if not math.isfinite(epoch):
            raise ValueError("requested physical epoch must be finite")
        self.pending = True
        self.requested_epoch = float(epoch)

    def accepted(self, epoch):
        if not math.isfinite(epoch):
            raise ValueError("accepted physical epoch must be finite")
        if self.pending and epoch != self.requested_epoch:
            raise ValueError("physical result does not match the sole requested epoch")
        self.epoch = float(epoch)
        self.requested_epoch = self.epoch
        self.pending = False

    def rejected(self, reason):
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("rejecting an unpublished target requires a recorded reason")
        target = self.requested_epoch
        self.pending = False
        self.requested_epoch = self.epoch
        self.playing = False
        self.emit("transport.target.rejected", requested_epoch=target, accepted_epoch=self.epoch, reason=reason)
        return self.state()

    def state(self):
        return {
            "playing": self.playing,
            "effective_playing": self.effective_playing,
            "rate_s_s": self.rate,
            "applied_et": self.epoch,
            "requested_et": self.requested_epoch,
            "pending": self.pending,
            "holds": [dict(token=token, **value) for token, value in self.holds.items()],
            "reset_et": self.reset_epoch,
            "clock_owner": "accepted physical snapshots",
            "backpressure": "one pending target; elapsed solver wait is not accumulated",
            "reset_policy": "return to the session start epoch through checkpoints or an explicitly labeled reference-seeded branch",
            "closed": self.closed,
        }


class KitTimeline:
    def __init__(self, runtime, timeline=None, dispatcher=None, events=None, commands=None):
        if timeline is None:
            import omni.kit.commands
            import omni.timeline
            from carb.eventdispatcher import get_eventdispatcher

            timeline = omni.timeline.get_timeline_interface()
            dispatcher = get_eventdispatcher()
            events = omni.timeline
            commands = omni.kit.commands
        self.runtime = runtime
        self.timeline = timeline
        self.events = events
        self.closed = False
        self.previous_auto_update = timeline.is_auto_updating()
        self.pending_native = None
        self.written_time = None
        self.native_clock = False
        self.queue = []
        self.recorder_depth = 0
        self.draining = False
        self.commands = commands
        self.command_events = set()
        self.command_subscriptions = []
        if commands is not None:
            for name, action in (("Play", "play"), ("Pause", "pause"), ("Stop", "reset")):
                self.command_subscriptions.append(
                    commands.register_callback(
                        "Toolbar" + name + "ButtonClicked", commands.PRE_DO_CALLBACK, lambda info, action=action: self.toolbar_command(action)
                    )
                )
        self.subscriptions = [
            dispatcher.observe_event(
                filter=timeline.get_event_key(),
                event_name=getattr(events, "GLOBAL_EVENT_" + name),
                on_event=self.on_event,
                observer_name="observatory transport " + name,
            )
            for name in ("PLAY", "PAUSE", "STOP", "CURRENT_TIME_TICKED")
        ]
        timeline.set_auto_update(False)
        self.sync()

    def sync(self):
        if self.closed or self.recorder_depth or self.draining:
            return
        r = self.runtime
        desired = r.transport.effective_playing
        if self.timeline.is_auto_updating():
            self.timeline.set_auto_update(False)
            r.activity.emit(
                "transport.native_auto_update_restored", auto_update=False, clock_owner="accepted physical snapshots", recorder_owned_steps=self.recorder_depth
            )
        if self.pending_native is None and bool(self.timeline.is_playing()) != desired:
            self.pending_native = desired
            if desired:
                self.timeline.play(looping=False)
            else:
                self.timeline.pause()
        value = r.transport.epoch - r.transport.reset_epoch
        tolerance = knob("OBS_TIMELINE_TIME_TOLERANCE_S", 1e-7)
        if abs(self.timeline.get_current_time() - value) > tolerance and self.written_time != value:
            self.written_time = value
            self.timeline.set_current_time(value)

    def on_event(self, event):
        if self.closed:
            return
        value = float(event["currentTime"]) if event.event_name == self.events.GLOBAL_EVENT_CURRENT_TIME_TICKED else None
        command_owned = event.event_name in self.command_events
        self.command_events.discard(event.event_name)
        # whether Kit's own clock was running when the event fired; sync() turns it back off, so by drain time it no longer shows
        self.queue.append((event.event_name, value, bool(self.recorder_depth) or command_owned, bool(self.timeline.is_auto_updating())))

    def toolbar_command(self, action):
        event = {"play": self.events.GLOBAL_EVENT_PLAY, "pause": self.events.GLOBAL_EVENT_PAUSE, "reset": self.events.GLOBAL_EVENT_STOP}[action]
        changed = (not self.timeline.is_playing()) if action == "play" else self.timeline.is_playing() if action == "pause" else not self.timeline.is_stopped()
        self.draining = True
        try:
            result = self.runtime.dispatch(action, source="isaac_toolbar")
            if result.get("status") == "error":
                raise RuntimeError(f"native toolbar action rejected before timeline mutation: {result}")
            if changed:
                self.command_events.add(event)
        finally:
            self.draining = False

    def drain(self):
        if self.closed:
            self.queue = []
            return
        queued = self.queue
        self.queue = []
        stopping = any(item[0] == self.events.GLOBAL_EVENT_STOP for item in queued)
        # the transport was already playing, so a play in this batch changes nothing and a forward tick is Kit's own clock; the toolbar's frame step starts from a paused transport as play, tick, pause
        self.native_clock = bool(self.runtime.transport.effective_playing)
        self.draining = True
        try:
            for name, value, owned, auto in queued:
                if owned:
                    if (
                        name == self.events.GLOBAL_EVENT_STOP
                        or name in (self.events.GLOBAL_EVENT_PLAY, self.events.GLOBAL_EVENT_PAUSE)
                        and self.pending_native is (name == self.events.GLOBAL_EVENT_PLAY)
                    ):
                        self.pending_native = None
                    continue
                if stopping and name == self.events.GLOBAL_EVENT_CURRENT_TIME_TICKED:
                    continue
                self.handle(name, value, auto)
        finally:
            self.draining = False
        self.sync()

    def begin_recorder(self):
        self.drain()
        self.recorder_depth += 1

    def end_recorder(self):
        self.drain()
        self.recorder_depth -= 1
        self.sync()

    def handle(self, name, value, auto=False):
        r = self.runtime
        try:
            if name == self.events.GLOBAL_EVENT_CURRENT_TIME_TICKED:
                if self.written_time is not None and abs(value - self.written_time) <= knob("OBS_TIMELINE_TIME_TOLERANCE_S", 1e-7):
                    self.written_time = None
                    return
                current = r.transport.epoch - r.transport.reset_epoch
                if abs(value - current) <= knob("OBS_TIMELINE_TIME_TOLERANCE_S", 1e-7):
                    return
                # with /app/player/playSimulations off Kit advances a playing timeline on its own: one time code every few hundred frames with auto update off, or its frame time while it has switched auto update back on; the accepted snapshots own the clock, so that advance is written back, never dispatched as an operator seek
                advance = knob("OBS_TIMELINE_NATIVE_ADVANCE_CODES", 1) / self.timeline.get_time_codes_per_second()
                if auto or self.native_clock and 0.0 < value - current <= advance + knob("OBS_TIMELINE_TIME_TOLERANCE_S", 1e-7):
                    self.written_time = None
                    r.activity.emit("transport.native_advance_ignored", timeline_s=value, epoch_s=current, advance_limit_s=advance, auto_update=auto)
                    return
                target = r.transport.reset_epoch + value
                if solver_owned(getattr(r, "encounter", None)):
                    answer = r.dispatch("step", source="isaac_toolbar", seconds=target - r.transport.epoch)
                else:
                    answer = r.dispatch("seek", source="isaac_toolbar", tdb_et=target)
            elif name == self.events.GLOBAL_EVENT_STOP:
                self.pending_native = None
                answer = r.dispatch("reset", source="isaac_toolbar")
            else:
                playing = name == self.events.GLOBAL_EVENT_PLAY
                if self.pending_native is playing:
                    self.pending_native = None
                    return
                self.pending_native = None
                # the bridge keeps Kit's auto update off, so a play or pause fired while it is on is Kit replaying its own clock (every 11 to 13 s under playSimulations off, whether the transport plays or not); a native play while the transport was already playing changes nothing; the toolbar buttons reach the transport through toolbar_command before Kit mutates its timeline
                if auto or playing and self.native_clock and r.transport.effective_playing:
                    r.activity.emit("transport.native_redundant_ignored", native_event=name, auto_update=auto)
                    return
                answer = r.dispatch("play" if playing else "pause", source="isaac_toolbar")
            if answer.get("status") == "error":
                r.activity.emit("transport.native.rejected", result=answer)
        except Exception as exc:
            r.activity.emit("transport.native.failed", message=f"{type(exc).__name__}: {exc}")

    def state(self):
        return {
            "playing": self.timeline.is_playing(),
            "stopped": self.timeline.is_stopped(),
            "current_time_s": self.timeline.get_current_time(),
            "epoch_origin_tdb_et": self.runtime.transport.reset_epoch,
            "auto_update": self.timeline.is_auto_updating(),
            "time_codes_per_second": self.timeline.get_time_codes_per_second(),
            "pending_playback_echo": self.pending_native,
            "recorder_owned_steps": self.recorder_depth,
            "physics_ownership": "orbital state is solver-owned; native timeline cannot independently advance it",
        }

    def close(self):
        self.closed = True
        for subscription in self.subscriptions:
            subscription.reset()
        self.subscriptions = []
        for subscription in self.command_subscriptions:
            self.commands.unregister_callback(subscription)
        self.command_subscriptions = []
        if self.timeline.is_playing():
            self.timeline.pause()
        self.timeline.set_auto_update(self.previous_auto_update)
