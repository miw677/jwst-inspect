"""Check the film chapter runner: waits on every action, keeps the camera moving, refuses paused or interrupted films."""

import asyncio
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from observatory.film import Film, capture_preflight, load_script
from observatory.launching import capture_render_settings, render_launch_policy

PACKAGE = Path(__file__).resolve().parents[2]


RATE = 3600.0


def script(chapters, title="fixture", rate=RATE):
    # fixtures follow the shipped contract: one declared playback rate, set by the first chapter
    if chapters and not any(action == "rate" for action, _ in chapters[0].get("actions", [])):
        chapters = [{**chapters[0], "actions": [["rate", {"value": rate}], *chapters[0].get("actions", [])]}, *chapters[1:]]
    return {
        "schema": "observatory-film-v1",
        "title": title,
        "transport": {"require_playing": True},
        "years": [2026],
        "playback": {"rate_s_per_s": rate, "label": "Coast hour/s"},
        "chapters": chapters,
    }


# the sky rule: a zoomed-out framing runs the dark-sky camera with the enhanced sky, a close framing the daylight camera and the physical sky
DARK = [["exposure", {"mode": "dark_sky"}], ["sky", {"enhanced": True}]]
DAY = [["exposure", {"mode": "daylight"}], ["sky", {"enhanced": False}]]


class Activity:
    def __init__(self):
        self.operations = {}
        self.events = []

    def emit(self, event, **values):
        self.events.append({"event": event, **values})

    def progress(self, future, **values):
        pass

    def operation(self, identifier):
        return self.operations[identifier]


class LoadScriptTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def write(self, payload, name="fixture.json"):
        path = self.root / name
        path.write_text(json.dumps(payload))
        return path

    def test_shipped_scripts_load_and_every_chapter_dwells_in_motion(self):
        for name in ("film_phase1_v1", "film_mission_v1"):
            path = PACKAGE / "config/observatory" / f"{name}.json"
            if not path.is_file():
                continue
            with patch.dict(os.environ, {"OBS_CONFIG_DIR": str(PACKAGE / "config/observatory")}):
                loaded = load_script(name)
            self.assertEqual(loaded["path"], str(path))
            for chapter in loaded["script"]["chapters"]:
                self.assertTrue(chapter["dwell"]["seconds"] > 0 or chapter.get("until"), chapter["id"])
                self.assertNotEqual(chapter["dwell"].get("motion", {}).get("kind", "orbit"), "none", chapter["id"])
                self.assertFalse(any(action == "pause" for action, _ in chapter["actions"]), chapter["id"])

    def test_the_survey_film_flies_both_rotations_with_the_floodlights_on_the_shadowed_sides(self):
        loaded = load_script(str(PACKAGE / "config/observatory/film_mission_v3.json"))
        chapters = loaded["script"]["chapters"]
        actions = [(chapter["id"], action, params) for chapter in chapters for action, params in chapter["actions"]]
        self.assertEqual([params["mode"] for _, action, params in actions if action == "renderer"], ["realtime"])
        self.assertEqual([params.get("archive") for _, action, params in actions if action == "mission"], ["survey_playback"])
        for target in ("JWST", "Roman"):
            waits = [chapter["until"]["event"] for chapter in chapters if chapter.get("until", {}).get("event", "").startswith(f"{target} survey")]
            self.assertEqual(waits, [f"{target} survey {name}" for name in ("ring start", "deep shadow", "deep shadow end", "sunlit side", "full rotation")])
            prefix = target.lower()
            lamps = [(chapter_id, params.get("on")) for chapter_id, action, params in actions if action == "veritas_lamp" and chapter_id.startswith(prefix) and "on" in params]
            self.assertEqual(lamps, [(f"{prefix}-approach", False), (f"{prefix}-shadow-lamps-off", False), (f"{prefix}-shadow-lamps-on", True), (f"{prefix}-ring-return", False)])
        # the floodlights' design exposure runs only across the darkest stretch, lamps off and then on
        states = {state["id"]: state for state in loaded["sky_states"]}
        custom = [chapter["id"] for chapter in chapters if states[chapter["id"]]["camera"] == "custom"]
        self.assertEqual(custom, ["jwst-shadow-lamps-off", "jwst-shadow-lamps-on", "roman-shadow-lamps-off", "roman-shadow-lamps-on"])
        self.assertTrue(all(states[name]["role"] == "shadowed_side" for name in custom))
        focus = None
        for chapter in chapters:
            focus = next((params for action, params in reversed(chapter["actions"]) if action == "focus"), focus)
            if chapter["dwell"].get("motion", {}).get("kind") == "none":
                # the camera rides VERITAS H through its follow, so a still dwell is the vehicle's own motion
                self.assertTrue(chapter["id"].startswith(("jwst-", "roman-")), chapter["id"])
                self.assertEqual(focus["target"], "VERITAS", chapter["id"])
                self.assertIn(focus["preset"], ("inspector_camera", "inspector_chase"), chapter["id"])
        # the dark-chapter wait accumulates under the path tracer, which this film must never select
        self.assertFalse(any(chapter.get("wait", {}).get("dark_sky") for chapter in chapters))
        self.assertEqual((chapters[-1]["id"], loaded["sky_states"][-1]["camera"], loaded["sky_states"][-1]["enhanced_sky"]), ("finale", "dark_sky", True))

    def test_a_shadowed_side_runs_the_custom_exposure_after_a_daylight_arrival(self):
        arrive = {"id": "a", "title": "arrive", "sky": "planet", "actions": [*DAY, ["focus", {"target": "JWST", "preset": "body"}]], "dwell": {"seconds": 1.0}}
        shadow = {"id": "b", "title": "shadow", "sky": "shadowed_side", "actions": [["exposure", {"mode": "custom", "fstop": 1.6, "iso": 100.0, "seconds": 0.2}]], "dwell": {"seconds": 1.0}}
        self.assertEqual(load_script(str(self.write(script([arrive, shadow]))))["sky_states"][1]["camera"], "custom")
        daylight = {**shadow, "actions": [["exposure", {"mode": "daylight"}]]}
        cruise = {"id": "a", "title": "cruise", "sky": "zoomed_out", "actions": [*DARK, ["focus", {"target": "Sun", "preset": "solar_system"}]], "dwell": {"seconds": 1.0}}
        for chapters in ([arrive, daylight], [cruise, shadow]):
            with self.assertRaisesRegex(ValueError, "shadowed side"):
                load_script(str(self.write(script(chapters))))

    def test_the_survey_film_layouts_turn_every_hud_readout_on(self):
        from observatory.film_layout import load_layout

        wanted = {"renderFPS", "deviceMemory", "processMemory", "renderResolution", "renderProgress", "cameraSpeed"}
        for name in ("film_layout_v2", "film_layout_graphics_v2"):
            spec = load_layout(str(PACKAGE / f"config/observatory/{name}.json"))["spec"]
            self.assertEqual({key for key, on in spec["hud"].items() if on}, wanted, name)

    def test_named_chapter_rates_are_the_only_other_rates_a_chapter_may_set(self):
        chapters = [
            {"id": "a", "title": "cruise", "sky": "zoomed_out", "actions": [*DARK, ["focus", {"target": "Sun", "preset": "solar_system"}]], "dwell": {"seconds": 1.0}},
            {"id": "b", "title": "ascent", "sky": "planet", "actions": [["rate", {"value": 60.0}], *DAY, ["focus", {"target": "Earth", "preset": "body"}]], "dwell": {"seconds": 1.0}},
        ]
        payload = script(chapters)
        with self.assertRaises(ValueError):
            load_script(str(self.write(payload)))
        payload["playback"]["chapter_rates"] = {"ascent": 60.0}
        self.assertEqual(len(load_script(str(self.write(payload)))["script"]["chapters"]), 2)
        payload["playback"]["chapter_rates"] = {"ascent": -60.0}
        with self.assertRaises(ValueError):
            load_script(str(self.write(payload)))

    def test_mission_waits_for_both_passes_and_completed_retreat_before_departure(self):
        loaded = load_script(str(PACKAGE / "config/observatory/film_mission_v1.json"))["script"]
        self.assertTrue(loaded["transport"]["require_encounter_complete"])
        self.assertGreater(loaded["playback"]["chapter_rates"]["proximity"], 1.0)
        chapters = loaded["chapters"]
        for target, departure in (("jwst", "hop-to-roman-departure"), ("roman", "return-departure")):
            start = next(i for i, chapter in enumerate(chapters) if chapter["id"] == f"{target}-handover")
            end = next(i for i, chapter in enumerate(chapters) if chapter["id"] == departure)
            survey = chapters[start:end]
            self.assertEqual([row["until"] for row in survey], [
                {"kind": "encounter_packet", "key": "phase", "equals": "survey"},
                {"kind": "encounter_packet", "key": "evidence.survey_pass", "equals": 2},
                {"kind": "encounter_packet", "key": "phase", "equals": "retreat"},
                {"kind": "encounter_packet", "key": "status", "equals": "complete"},
            ])
            self.assertTrue(all(row["dwell"]["seconds"] == 0 for row in survey))
            for chapter in survey[1:3]:
                self.assertTrue(any(action == "capture" for action, _ in chapter["actions"]))
            config = json.loads((PACKAGE / f"config/observatory/encounter_{target}.json").read_text())
            self.assertEqual(config["parameters"]["survey_passes"], survey[1]["until"]["equals"])
        broken = json.loads(json.dumps(loaded))
        broken["chapters"] = [row for row in broken["chapters"] if row["id"] != "roman-retreat"]
        with self.assertRaisesRegex(ValueError, "before its complete wait"):
            load_script(str(self.write(broken)))
        completed = next(row for row in loaded["chapters"] if row["id"] == "roman-retreat")
        completed["dwell"]["seconds"] = 1.0
        with self.assertRaisesRegex(ValueError, "close immediately"):
            load_script(str(self.write(loaded)))

    def test_renderer_action_accepts_only_known_modes(self):
        good = script(
            [{"id": "a", "title": "A", "actions": [["renderer", {"mode": "pathtraced"}], ["rate", {"value": RATE}], *DARK, ["focus", {"target": "Sun", "preset": "solar_system"}]], "dwell": {"seconds": 1.0}}]
        )
        self.assertEqual(load_script(str(self.write(good)))["script"]["chapters"][0]["actions"][0], ["renderer", {"mode": "pathtraced"}])
        bad = script(
            [{"id": "a", "title": "A", "actions": [["renderer", {"mode": "raster"}], ["rate", {"value": RATE}], *DARK, ["focus", {"target": "Sun", "preset": "solar_system"}]], "dwell": {"seconds": 1.0}}]
        )
        with self.assertRaisesRegex(ValueError, "realtime or pathtraced"):
            load_script(str(self.write(bad)))

    def test_recorded_handover_rebases_environment_without_unloading_inspector(self):
        handover = {"id": "h", "title": "H", "sky": "planet", "actions": [*DAY, ["mission", {"running": True}], ["seek", {"tdb_et": 100.0}], ["encounter", {"running": True, "config": "encounter_jwst.json"}], ["play", {}]], "dwell": {"seconds": 1.0}}
        with self.assertRaisesRegex(ValueError, "explicitly reseed the environment"):
            load_script(str(self.write(script([handover]))))
        handover["actions"].insert(-2, ["reseed", {}])
        self.assertEqual(len(load_script(str(self.write(script([handover]))))["script"]["chapters"]), 1)
        reload_chapter = {"id": "r", "title": "R", "sky": "planet", "actions": [*DAY, ["mission", {"running": True}]], "dwell": {"seconds": 1.0}}
        with self.assertRaisesRegex(ValueError, "encounter is still open"):
            load_script(str(self.write(script([handover, reload_chapter]))))
        reload_chapter["actions"] = [*DAY, ["encounter", {"running": False}], ["mission", {"running": True}]]
        self.assertEqual(len(load_script(str(self.write(script([handover, reload_chapter]))))["script"]["chapters"]), 2)
        handover["actions"].insert(-2, ["seek", {"tdb_et": 101.0}])
        with self.assertRaisesRegex(ValueError, "explicitly reseed the environment"):
            load_script(str(self.write(script([handover]))))

    def test_local_seed_requires_explicit_mission_unload_and_seek_requires_play(self):
        chapter = {"id": "h", "title": "H", "sky": "planet", "actions": [*DAY, ["encounter", {"running": True}]], "dwell": {"seconds": 1.0}}
        with self.assertRaisesRegex(ValueError, "explicitly stop it before a local encounter seed"):
            load_script(str(self.write(script([chapter]))))
        chapter["actions"].insert(-1, ["mission", {"running": False}])
        self.assertEqual(len(load_script(str(self.write(script([chapter]))))["script"]["chapters"]), 1)
        chapter["actions"] = [*DAY, ["seek", {"tdb_et": 100.0}]]
        with self.assertRaisesRegex(ValueError, "resume play after seeking or reseeding"):
            load_script(str(self.write(script([chapter]))))
        chapter["actions"].append(["play", {}])
        self.assertEqual(len(load_script(str(self.write(script([chapter]))))["script"]["chapters"]), 1)

    def test_malformed_scripts_are_refused(self):
        dwell = {"dwell": {"seconds": 1}}
        cases = [
            ({"schema": "other", "chapters": [{"id": "a", "title": "A", **dwell}]}, "schema"),
            (script([]), "nonempty"),
            (script([{"id": "a", "title": "A", **dwell}, {"id": "a", "title": "B", **dwell}]), "duplicate"),
            (script([{"id": "a", "title": "A", "actions": [["rate", {"value": RATE}], ["focus"]], **dwell}]), "pairs"),
            ({**script([{"id": "a", "title": "A", **dwell}]), "playback": {}}, "playback.rate_s_per_s"),
            (script([{"id": "a", "title": "A", "actions": [["rate", {"value": 60.0}]], **dwell}]), "declared playback rate"),
            (
                script(
                    [
                        {"id": "a", "title": "A", "actions": [["rate", {"value": RATE}], ["focus", {"target": "Earth", "preset": "body"}]], **dwell},
                        {"id": "b", "title": "B", "actions": [["rate", {"value": 1.0}]], **dwell},
                    ]
                ),
                "declared playback rate",
            ),
            (script([{"id": "a", "title": "A", "dwell": {"seconds": -1}}]), "nonnegative"),
            (script([{"id": "a", "title": "A", "dwell": {"seconds": 1, "motion": {"kind": "spin"}}}]), "motion kind"),
            (script([{"id": "a", "title": "A", "until": {"kind": "weather"}, **dwell}]), "until kind"),
            (script([{"id": "a", "title": "A", "wait": {"clouds": True}, **dwell}]), "terrain and dark_sky"),
            (script([{"id": "a", "title": "A", "dwell": {"seconds": 0}}]), "nothing to dwell on"),
            ({**script([{"id": "a", "title": "A", **dwell}]), "years": []}, "calendar years"),
            ({**script([{"id": "a", "title": "A", **dwell}]), "years": ["2026"]}, "calendar years"),
        ]
        for payload, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                load_script(str(self.write(payload)))
        with self.assertRaises(FileNotFoundError):
            load_script(str(self.root / "missing.json"))

    def test_sky_rule_is_enforced_across_the_script(self):
        dwell = {"dwell": {"seconds": 1}}
        close = ["focus", {"target": "Earth", "preset": "body"}]
        far = ["focus", {"target": "Sun", "preset": "solar_system"}]
        cases = [
            (script([{"id": "a", "title": "A", "actions": [far], **dwell}]), "zoomed out but runs camera=daylight"),
            (
                script([{"id": "a", "title": "A", "actions": [*DARK, far], **dwell}, {"id": "b", "title": "B", "actions": [close], **dwell}]),
                "physical dimensions but runs camera=dark_sky",
            ),
            (
                script(
                    [{"id": "a", "title": "A", "actions": [*DARK, far], **dwell}, {"id": "b", "title": "B", "sky": "planet_compare", "actions": DAY, **dwell}]
                ),
                "without a daylight arrival",
            ),
            (
                script(
                    [
                        {"id": "a", "title": "A", "actions": [close], **dwell},
                        {"id": "b", "title": "B", "sky": "planet_compare", "actions": [*DARK, close], **dwell},
                    ]
                ),
                "moves the camera during a sky compare",
            ),
            (script([{"id": "a", "title": "A", "sky": "twilight", "actions": [close], **dwell}]), "sky role must be one of"),
        ]
        for payload, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                load_script(str(self.write(payload)))
        # a legal sequence: a close arrival under the daylight camera, a compare, back to daylight, then a zoomed-out chapter with both on
        legal = script(
            [
                {"id": "arrive", "title": "A", "actions": [close], **dwell},
                {"id": "compare", "title": "B", "sky": "planet_compare", "actions": DARK, **dwell},
                {"id": "back", "title": "C", "sky": "planet", "actions": DAY, **dwell},
                {"id": "out", "title": "D", "actions": [*DARK, far], **dwell},
            ]
        )
        loaded = load_script(str(self.write(legal)))
        self.assertEqual([row["role"] for row in loaded["sky_states"]], ["planet", "planet_compare", "planet", "zoomed_out"])
        self.assertEqual(loaded["sky_states"][1], {"id": "compare", "role": "planet_compare", "camera": "dark_sky", "enhanced_sky": True})

    def test_shipped_scripts_exercise_the_sky_rule_in_both_directions(self):
        with patch.dict(os.environ, {"OBS_CONFIG_DIR": str(PACKAGE / "config/observatory")}):
            loaded = load_script("film_phase1_v1")
        roles = [row["role"] for row in loaded["sky_states"]]
        self.assertIn("planet_compare", roles)
        self.assertIn("zoomed_out", roles)
        self.assertEqual(roles[0], "zoomed_out", "the film opens zoomed out with the dark-sky camera and the enhanced sky")
        self.assertIn("planet", roles)


class FilmCapturePreflightTests(unittest.TestCase):
    def setUp(self):
        self.mission = load_script(str(PACKAGE / "config/observatory/film_mission_v1.json"))["script"]

    def test_shipped_film_environment_supports_every_mission_photograph(self):
        environment = json.loads((PACKAGE / "config/observatory/film_launch_env.json").read_text())["environment"]
        with patch.dict(os.environ, environment):
            policy = render_launch_policy()
            receipt = capture_preflight(self.mission, policy["settings"])
        photos = [chapter["id"] for chapter in self.mission["chapters"] if any(action == "capture" for action, _ in chapter["actions"])]
        self.assertTrue(photos)
        self.assertEqual([row["chapter"] for row in receipt["captures"]], photos)
        self.assertTrue(policy["capture_compatible"])
        self.assertEqual(receipt["render_policy"]["settings"], capture_render_settings())

    def test_effective_async_or_unknown_settings_are_refused_without_mutation(self):
        for value in (True, None, 0, "false"):
            settings = capture_render_settings()
            settings["/app/asyncRendering"] = value
            before = dict(settings)
            with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, "jwst-photo-1.*synchronous startup"):
                capture_preflight(self.mission, settings)
            self.assertEqual(settings, before)

    def test_display_only_script_needs_no_scientific_capture_policy(self):
        display = load_script(str(PACKAGE / "config/observatory/film_phase1_v1.json"))["script"]
        self.assertFalse(capture_preflight(display, {})["scientific_capture_required"])
        stopped_sequence = {"chapters": [{"id": "stop", "actions": [["record_sequence", {"running": False}]]}]}
        self.assertFalse(capture_preflight(stopped_sequence, {})["scientific_capture_required"])
        stopped_sequence["chapters"][0]["actions"][0][1]["running"] = True
        with self.assertRaisesRegex(RuntimeError, "film chapter stop"):
            capture_preflight(stopped_sequence, {})

    def test_film_constructor_refuses_incompatible_capture_before_starting(self):
        settings = SimpleNamespace(get_settings=lambda: {**capture_render_settings(), "/app/asyncRendering": True})
        with tempfile.TemporaryDirectory() as temporary, patch.dict(sys.modules, {"carb": SimpleNamespace(settings=settings), "carb.settings": settings}):
            root = Path(temporary)
            with self.assertRaisesRegex(RuntimeError, "jwst-photo-1.*synchronous startup"):
                Film(SimpleNamespace(root=root), str(PACKAGE / "config/observatory/film_mission_v1.json"))
            self.assertEqual(list(root.iterdir()), [])

    def test_external_recorder_refuses_before_encoder_or_scene_actions(self):
        import record_film

        settings = {**capture_render_settings(), "/app/asyncRendering": True}
        client = Mock()
        client.command.side_effect = [
            {"status": "success", "result": {"session": "fixture"}},
            {"status": "success", "result": {"status": "success", "stdout": json.dumps({"settings": settings, "requested_policy": "asynchronous"})}},
        ]
        session = Mock()
        session.__enter__ = Mock(return_value=client)
        session.__exit__ = Mock(return_value=False)
        gate = Mock(counts={"error": 0, "warning": 0})
        with tempfile.TemporaryDirectory() as temporary:
            argv = ["record_film.py", "--connection", str(Path(temporary) / "connection.json"), "--attempt", temporary,
                    "--script", str(PACKAGE / "config/observatory/film_mission_v1.json"), "--prefetch-manifest", "unused", "--pyramid-manifest", "unused"]
            with patch.object(sys, "argv", argv), patch.object(record_film, "SessionClient", return_value=session), patch.object(record_film, "ConsoleGate", return_value=gate), patch.object(record_film.subprocess, "Popen") as encoder:
                with self.assertRaisesRegex(RuntimeError, "jwst-photo-1.*synchronous startup"):
                    record_film.main()
                encoder.assert_not_called()
            self.assertEqual([call.args[0] for call in client.command.call_args_list], ["observatory.identity", "simulation.execute_script"])
            take = next(Path(temporary).glob("outputs/film_takes/*/take.json"))
            self.assertEqual(json.loads(take.read_text())["status"], "refused")

    def test_external_readback_reports_native_requested_policy(self):
        import record_film

        client = Mock()
        settings = Mock()
        settings.get.side_effect = capture_render_settings().get
        provider = SimpleNamespace(get_settings=lambda: settings)

        def command(name, params):
            self.assertEqual(name, "simulation.execute_script")
            output = io.StringIO()
            with patch.dict(sys.modules, {"carb": SimpleNamespace(settings=provider), "carb.settings": provider}), patch.dict(os.environ, {"OBS_CAPTURE_RENDER_POLICY": "native-session-policy"}), redirect_stdout(output):
                exec(params["code"], {})
            return {"status": "success", "result": {"status": "success", "stdout": output.getvalue()}}

        client.command.side_effect = command
        with patch.dict(os.environ, {"OBS_CAPTURE_RENDER_POLICY": "different-client-policy"}):
            receipt = record_film.preflight_capture(client, self.mission)
        self.assertEqual(receipt["render_policy"]["requested_policy"], "native-session-policy")
        self.assertEqual(receipt["observed"]["settings"], capture_render_settings())
        settings.set.assert_not_called()


class FilmRunTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.addCleanup(self.loop.close)
        self.activity = Activity()
        self.dispatched = []
        self.r = SimpleNamespace(
            root=self.root,
            session="fixture",
            activity=self.activity,
            snapshot={"et": 100.0},
            playing=True,
            transition=None,
            eye=np.array([0.0, 0.0, 10.0]),
            target=np.zeros(3),
            rotation=np.eye(3),
            camera_owned=True,
            encounter_overview_autofit=False,
            terrain=SimpleNamespace(failure=None, plan=None, visible=set()),
            film=None,
            exposure_mode="daylight",
            sky_enhanced=False,
        )
        self.r.dispatch = self.dispatch
        self.operation_counter = 0

    def dispatch(self, action, source="mcp", **params):
        self.dispatched.append((action, source, params))
        self.operation_counter += 1
        identifier = f"op{self.operation_counter}"
        if action in ("focus", "preset"):
            self.activity.operations[identifier] = {"event": "action.accepted", "source": source, "action": action}
            return {"status": "accepted", "operation": identifier}
        if action == "exposure":
            self.r.exposure_mode = params.get("mode", "daylight")
        if action == "sky":
            self.r.sky_enhanced = bool(params.get("enhanced", False))
        if action == "curtain":
            # a stub curtain is already at its hold: the fade frames are done
            self.r.curtain_plan = {"fade": 5, "hold": 14, "frame": 5, "total": 24}
        return {"status": "success", "operation": identifier, "result": params}

    def write(self, chapters):
        path = self.root / "script.json"
        path.write_text(json.dumps(script(chapters)))
        return str(path)

    def complete(self, identifier, event="action.completed"):
        self.activity.operations[identifier]["event"] = event

    def test_epoch_transition_pauses_and_drains_owned_work_before_seek(self):
        path = self.write([{"id": "a", "title": "A", "actions": [["rate", {"value": RATE}], *DAY, ["seek", {"tdb_et": 101.0}], ["play", {}]], "dwell": {"seconds": 1.0}}])
        self.r.physics = SimpleNamespace(future=object())
        original = self.r.dispatch

        def dispatch(action, **kwargs):
            result = original(action, **kwargs)
            if action in ("pause", "play"):
                self.r.playing = action == "play"
            return result

        self.r.dispatch = dispatch
        film = Film(self.r, path)
        self.r.film = film
        film.update(0.0)
        self.assertEqual(self.dispatched[-1][0], "pause")
        film.update(0.1)
        self.assertFalse(any(action == "seek" for action, _, _ in self.dispatched))
        self.r.physics.future = None
        film.update(0.2)
        self.assertEqual(self.dispatched[-1][0], "curtain")
        film.update(0.25)
        self.assertEqual([action for action, _, _ in self.dispatched][-3:], ["curtain", "seek", "play"])
        self.assertTrue(self.r.playing)
        film.update(1.3)
        self.assertTrue(film.future.done())
        film.future.result()

    def reseed_film_actions(self, knobs):
        path = self.write([{"id": "a", "title": "A", "actions": [["rate", {"value": RATE}], *DAY, ["seek", {"tdb_et": 101.0}], ["reseed", {}], ["play", {}]], "dwell": {"seconds": 1.0}}])
        original = self.r.dispatch

        def dispatch(action, **kwargs):
            result = original(action, **kwargs)
            if action in ("pause", "play"):
                self.r.playing = action == "play"
            return result

        self.r.dispatch = dispatch
        with patch.dict(os.environ, knobs):
            film = Film(self.r, path)
            self.r.film = film
            for step in range(12):
                film.update(0.01 * step)
        return [action for action, _, _ in self.dispatched]

    def test_a_reseed_waits_behind_a_curtain_because_it_holds_the_main_thread(self):
        actions = self.reseed_film_actions({})
        self.assertEqual(actions[actions.index("reseed") - 1], "curtain")
        self.assertEqual(actions[-1], "play")

    def test_a_reseed_curtain_holds_longer_than_an_exposure_curtain(self):
        self.reseed_film_actions({"OBS_FILM_TRANSITION_CURTAIN_HOLD_FRAMES": "33"})
        curtains = [kwargs for action, _, kwargs in self.dispatched if action == "curtain"]
        self.assertEqual(curtains[-1].get("hold_frames"), 33)

    def test_a_seek_waits_behind_its_own_curtain_before_the_reseed(self):
        actions = self.reseed_film_actions({})
        self.assertEqual(actions[actions.index("seek") - 1], "curtain")
        self.assertEqual(actions[actions.index("reseed") - 1], "curtain")

    def test_a_curtain_requested_over_another_continues_from_its_darkness(self):
        from observatory.film import curtain_alpha, curtain_plan

        held = {"fade": 5, "hold": 14, "frame": 9, "total": 24}
        follow = curtain_plan(5, 40, held)
        self.assertEqual(curtain_alpha(follow, follow["frame"]), 1.0)
        # it still runs as long as a fresh curtain from here on
        self.assertEqual(follow["total"] - follow["frame"], curtain_plan(5, 40)["total"])
        self.assertEqual(sum(curtain_alpha(follow, frame) == 1.0 for frame in range(follow["frame"], follow["total"])), 40 + 5)
        lifting = {"fade": 5, "hold": 14, "frame": 21, "total": 24}
        shown = curtain_alpha(lifting, 20)
        follow = curtain_plan(5, 40, lifting)
        self.assertGreaterEqual(curtain_alpha(follow, follow["frame"]), shown)
        self.assertLess(curtain_alpha(follow, follow["frame"]) - shown, 0.2 + 1e-9)
        self.assertEqual(curtain_plan(5, 14)["frame"], 0)
        self.assertEqual([round(curtain_alpha({"fade": 2, "hold": 1}, frame), 2) for frame in range(5)], [0.5, 1.0, 1.0, 0.5, 0.0])

    def test_the_renderer_and_the_mounted_camera_wait_behind_a_curtain(self):
        film = Film.__new__(Film)
        film.runtime = SimpleNamespace(exposure_mode="daylight")
        self.assertTrue(film._needs_curtain("renderer", {"mode": "realtime"}, {}))
        self.assertTrue(film._needs_curtain("focus", {"target": "VERITAS", "preset": "inspector_camera"}, {}))
        self.assertFalse(film._needs_curtain("focus", {"target": "VERITAS", "preset": "inspector_chase"}, {}))
        with patch.dict(os.environ, {"OBS_FILM_TRANSITION_CURTAIN": "0"}):
            self.assertFalse(film._needs_curtain("renderer", {"mode": "realtime"}, {}))

    def test_the_transition_curtain_has_its_own_switch(self):
        actions = self.reseed_film_actions({"OBS_FILM_TRANSITION_CURTAIN": "0"})
        self.assertNotIn("curtain", actions)
        self.assertIn("reseed", actions)

    def test_film_waits_for_each_accepted_action_dwells_in_motion_and_completes(self):
        path = self.write(
            [
                {
                    "id": "a",
                    "title": "A",
                    "actions": [["rate", {"value": RATE}], *DARK, ["focus", {"target": "Sun", "preset": "solar_system"}]],
                    "dwell": {"seconds": 1.0, "motion": {"kind": "orbit", "yaw_deg_per_s": 90.0}},
                },
                {
                    "id": "b",
                    "title": "B",
                    "actions": [*DAY, ["focus", {"target": "Earth", "preset": "body"}]],
                    "dwell": {"seconds": 0.5, "motion": {"kind": "none"}},
                },
            ]
        )
        film = Film(self.r, path)
        self.r.film = film
        self.assertTrue((film.directory / "chapters.json").is_file())
        film.update(0.0)
        # the dark-sky exposure switch gets a planned curtain and waits behind it until the curtain is fully black (the stub's curtain plan sits at its hold, so one more update lets the action through)
        self.assertEqual([a for a, _, _ in self.dispatched], ["rate", "curtain"])
        film.update(0.01)
        self.assertEqual([a for a, _, _ in self.dispatched], ["rate", "curtain", "exposure", "sky", "curtain"])
        film.update(0.02)
        self.assertEqual([a for a, _, _ in self.dispatched], ["rate", "curtain", "exposure", "sky", "curtain", "focus"])
        self.assertEqual(self.dispatched[5][1], "film")
        # every film blend rolls at its edges unless the script chose an ease itself
        self.assertEqual(self.dispatched[5][2]["ease"], "rolling")
        # while the focus is pending and no camera blend is running, the camera already keeps the chapter's motion
        eye_pending = self.r.eye.copy()
        film.update(0.05)
        self.assertFalse(np.allclose(self.r.eye, eye_pending), "the camera never sits still while an action is waited on")
        self.r.transition = object()
        eye_blend = self.r.eye.copy()
        film.update(0.08)
        np.testing.assert_array_equal(self.r.eye, eye_blend, "a camera blend owns the camera; the idle motion yields to it")
        self.r.transition = None
        film.update(0.1)
        self.assertEqual(len(self.dispatched), 6, "a pending focus is never re-dispatched or superseded")
        self.complete("op6")
        eye_before = self.r.eye.copy()
        film.update(0.2)
        self.assertEqual(film.phase, "dwelling")
        film.update(0.7)
        self.assertFalse(np.allclose(self.r.eye, eye_before), "the dwell moves the camera every frame")
        self.assertAlmostEqual(np.linalg.norm(self.r.eye - self.r.target), 10.0)
        film.update(1.3)
        self.assertEqual(film.index, 1)
        # back on the daylight camera no curtain precedes the exposure switch or the route
        self.assertEqual([a for a, _, _ in self.dispatched], ["rate", "curtain", "exposure", "sky", "curtain", "focus", "exposure", "sky", "focus"])
        self.complete("op9")
        film.update(1.4)
        eye_before = self.r.eye.copy()
        film.update(1.6)
        np.testing.assert_array_equal(self.r.eye, eye_before)
        film.update(2.0)
        self.assertTrue(film.future.done())
        self.assertEqual(film.future.result()["chapters"], 2)
        self.assertIsNone(self.r.film)
        rows = [json.loads(line) for line in (film.directory / "timeline.jsonl").read_text().splitlines()]
        self.assertEqual([row["outcome"] for row in rows], ["completed", "completed"])
        self.assertTrue(all("utc_start" in row and "utc_end" in row for row in rows))
        # every chapter row carries the sky the script promised beside the sky the runtime reported
        self.assertEqual([row["sky"]["role"] for row in rows], ["zoomed_out", "planet"])
        self.assertEqual(rows[0]["sky"]["expected"], {"camera": "dark_sky", "enhanced_sky": True})
        self.assertEqual(rows[1]["sky"]["observed"], {"camera": "daylight", "enhanced_sky": False})
        self.assertEqual(json.loads((film.directory / "result.json").read_text())["status"], "completed")

    def test_cancelled_action_fails_the_film_loudly(self):
        path = self.write([{"id": "a", "title": "A", "actions": [*DARK, ["focus", {"target": "Sun", "preset": "solar_system"}]], "dwell": {"seconds": 1.0}}])
        film = Film(self.r, path)
        self.r.film = film
        # three updates: the curtain, the toggles behind it and the second curtain, then the focus behind that one
        film.update(0.0)
        film.update(0.01)
        film.update(0.02)
        self.complete("op6", "action.cancelled")
        film.update(0.1)
        self.assertTrue(film.future.done())
        with self.assertRaisesRegex(RuntimeError, "did not complete: action.cancelled"):
            film.future.result()
        self.assertEqual(json.loads((film.directory / "result.json").read_text())["status"], "failed")
        self.assertIsNone(self.r.film)

    def test_dispatch_error_fails_the_film(self):
        path = self.write([{"id": "a", "title": "A", "actions": [["frame", {"frame": "nowhere"}]], "dwell": {"seconds": 1.0}}])
        self.r.dispatch = lambda action, source="mcp", **params: {"status": "error", "message": "unknown frame"}
        film = Film(self.r, path)
        film.update(0.0)
        with self.assertRaisesRegex(RuntimeError, "failed: unknown frame"):
            film.future.result()

    def test_paused_transport_during_a_dwell_fails_the_film(self):
        path = self.write([{"id": "a", "title": "A", "actions": [], "dwell": {"seconds": 5.0}}])
        film = Film(self.r, path)
        film.update(0.0)
        self.assertEqual(film.phase, "dwelling")
        self.r.playing = False
        film.update(0.5)
        with self.assertRaisesRegex(RuntimeError, "never pauses the world"):
            film.future.result()

    def terminal_encounter(self):
        config = json.loads((PACKAGE / "config/observatory/encounter_jwst.json").read_text())
        return SimpleNamespace(config=config, packet={
            "status": "complete", "phase": "retreat", "tdb_et_s": 100.0, "reason": None,
            "events": [{"event": "retreat"}, {"event": "complete"}],
            "evidence": {"survey_pass": config["parameters"]["survey_passes"], "survey_passes": config["parameters"]["survey_passes"],
                         "actual_survey_angle_rad": config["parameters"]["survey_angle_rad"], "survey_ring_radius_m": 40.0},
        })

    def test_terminal_pause_closes_only_the_completed_retreat_boundary(self):
        path = self.write([{"id": "retreat", "title": "Retreat", "actions": [], "dwell": {"seconds": 0.0},
                            "until": {"kind": "encounter_packet", "key": "status", "equals": "complete"}}])
        self.r.encounter = self.terminal_encounter()
        self.r.encounter.packet["status"] = "running"
        film = Film(self.r, path)
        film.update(0.0)
        self.assertFalse(film.future.done())
        self.r.encounter.packet["status"] = "complete"
        self.r.playing = False
        film.update(0.5)
        film.future.result()
        receipt = film.timeline[-1]["encounter_completion"]
        self.assertEqual(receipt["status"], "complete")
        self.assertEqual(receipt["phase"], "retreat")
        self.assertEqual(receipt["survey_pass"], receipt["survey_passes"])
        self.assertGreaterEqual(receipt["actual_survey_angle_rad"], receipt["required_survey_angle_rad"] - receipt["angle_tolerance_rad"])
        self.assertEqual(receipt["epoch_tdb_s"], self.r.snapshot["et"])
        self.assertEqual(receipt["abort_events"], 0)

    def test_terminal_pause_refuses_abort_missing_pass_or_incomplete_angle(self):
        path = self.write([{"id": "retreat", "title": "Retreat", "actions": [], "dwell": {"seconds": 0.0},
                            "until": {"kind": "encounter_packet", "key": "status", "equals": "complete"}}])
        for change in ("abort", "missing_pass", "incomplete_angle"):
            with self.subTest(change=change):
                self.r.encounter = self.terminal_encounter()
                self.r.encounter.packet["status"] = "running"
                self.r.playing = True
                film = Film(self.r, path)
                film.update(0.0)
                self.r.encounter.packet["status"] = "complete"
                if change == "abort":
                    self.r.encounter.packet["events"].append({"event": "abort"})
                elif change == "missing_pass":
                    self.r.encounter.packet["evidence"]["survey_pass"] -= 1
                else:
                    self.r.encounter.packet["evidence"]["actual_survey_angle_rad"] = 0.0
                self.r.playing = False
                film.update(0.5)
                with self.assertRaisesRegex(RuntimeError, "lacks all configured survey passes"):
                    film.future.result()

    def test_pass_wait_uses_vehicle_packet_and_measures_accepted_rate(self):
        path = self.write([{"id": "pass", "title": "Pass", "actions": [], "dwell": {"seconds": 0.0},
                            "until": {"kind": "encounter_packet", "key": "evidence.survey_pass", "equals": 2}}])
        self.r.encounter = SimpleNamespace(packet={"status": "running", "phase": "survey", "evidence": {"survey_pass": 1}})
        self.r.rate = 60.0
        film = Film(self.r, path)
        film.update(0.0)
        self.r.snapshot["et"] += 5.0
        film.update(1.0)
        self.assertFalse(film.future.done())
        self.r.encounter.packet["evidence"]["survey_pass"] = 2
        self.r.snapshot["et"] += 5.0
        film.update(2.0)
        film.future.result()
        self.assertEqual(film.timeline[-1]["playback"], {"requested_s_per_s": 60.0, "elapsed_s": 2.0, "advanced_s": 10.0, "achieved_s_per_s": 5.0})

    def test_operator_action_during_the_film_fails_it(self):
        path = self.write([{"id": "a", "title": "A", "actions": [], "dwell": {"seconds": 5.0}}])
        film = Film(self.r, path)
        film.update(0.0)
        self.activity.operations["manual"] = {"event": "action.completed", "source": "mcp", "action": "orbit"}
        film.update(0.5)
        with self.assertRaisesRegex(RuntimeError, "operator action orbit"):
            film.future.result()

    def test_read_only_inspection_during_the_film_does_not_fail_it(self):
        path = self.write([{"id": "a", "title": "A", "actions": [], "dwell": {"seconds": 5.0}}])
        film = Film(self.r, path)
        film.update(0.0)
        self.activity.operations["poll"] = {"event": "action.completed", "source": "mcp", "action": "inspect"}
        film.update(0.5)
        self.assertFalse(film.future.done(), "a monitor's inspect poll leaves the film running")
        self.activity.operations["manual"] = {"event": "action.completed", "source": "mcp", "action": "zoom"}
        film.update(1.0)
        with self.assertRaisesRegex(RuntimeError, "operator action zoom"):
            film.future.result()

    def test_terrain_wait_holds_until_desired_tiles_are_visible_and_fails_on_terrain_failure(self):
        path = self.write([{"id": "a", "title": "A", "actions": [], "wait": {"terrain": True}, "dwell": {"seconds": 0.5}}])
        film = Film(self.r, path)
        film.update(0.0)
        self.assertEqual(film.phase, "waiting")
        self.r.terrain.plan = {"selection_started": 0.1, "desired": {"tile-1"}}
        film.update(0.2)
        self.assertEqual(film.phase, "waiting")
        self.r.terrain.visible = {"tile-1"}
        film.update(0.3)
        self.assertEqual(film.phase, "dwelling")
        self.r.terrain.failure = None
        film.update(0.9)
        self.assertTrue(film.future.done())
        other = Film(self.r, path)
        other.update(0.0)
        self.r.terrain.failure = "tile fetch refused"
        other.update(0.1)
        with self.assertRaisesRegex(RuntimeError, "tile fetch refused"):
            other.future.result()

    def test_until_conditions_gate_chapter_completion(self):
        path = self.write(
            [
                {"id": "a", "title": "A", "actions": [], "dwell": {"seconds": 0.0}, "until": {"kind": "et_at_least", "et": 200.0}},
                {"id": "b", "title": "B", "actions": [], "dwell": {"seconds": 0.0}, "until": {"kind": "encounter_packet", "key": "phase", "equals": "RETREAT"}},
                {"id": "c", "title": "C", "actions": [], "dwell": {"seconds": 0.0}, "until": {"kind": "mission_event", "event": "capture_burn_complete"}},
            ]
        )
        self.r.encounter = SimpleNamespace(packet={"phase": "SURVEY"})
        film = Film(self.r, path)
        film.update(0.0)
        self.assertEqual(film.index, 0)
        self.r.snapshot["et"] = 250.0
        film.update(0.1)
        self.assertEqual(film.index, 1)
        film.update(0.2)
        self.assertEqual(film.index, 1)
        self.r.encounter.packet["phase"] = "RETREAT"
        film.update(0.3)
        self.assertEqual(film.index, 2)
        film.update(0.4)
        with self.assertRaisesRegex(RuntimeError, "mission sequencer"):
            film.future.result()

    def test_cancel_writes_the_result_and_closes_the_open_chapter(self):
        path = self.write([{"id": "a", "title": "A", "actions": [], "dwell": {"seconds": 5.0}}])
        film = Film(self.r, path)
        film.update(0.0)
        film.cancel("operator changed film playback")
        self.assertTrue(film.future.cancelled())
        rows = [json.loads(line) for line in (film.directory / "timeline.jsonl").read_text().splitlines()]
        self.assertTrue(rows[0]["outcome"].startswith("cancelled"))
        self.assertEqual(json.loads((film.directory / "result.json").read_text())["status"], "cancelled")
        self.assertTrue(any(event["event"] == "film.cancelled" for event in self.activity.events))

    def test_dark_sky_chapter_applies_and_restores_the_calibrated_state(self):
        path = self.write([{"id": "a", "title": "A", "actions": [], "wait": {"dark_sky": True}, "dwell": {"seconds": 0.5, "motion": {"kind": "none"}}}])
        dark = Mock()
        dark.update.side_effect = [False, True, True]
        dark.state.return_value = {"samples": 64}
        dark.restore.return_value = {"errors": []}
        with (
            patch("observatory.calibration_state.DarkSkyChapter", return_value=dark),
            patch.dict("sys.modules", {"carb": SimpleNamespace(settings=SimpleNamespace(get_settings=lambda: {}))}),
        ):
            film = Film(self.r, path)
            film.update(0.0)
            dark.apply.assert_called_once()
            self.assertEqual(film.phase, "waiting")
            film.update(0.1)
            self.assertEqual(film.phase, "dwelling")
            film.update(0.7)
        self.assertTrue(film.future.done())
        dark.restore.assert_called_once()


if __name__ == "__main__":
    unittest.main()
