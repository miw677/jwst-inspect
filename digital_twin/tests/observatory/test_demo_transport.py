"""Check the streamed transport, the member-safe card inventory, the Kit cache and log knobs and the screen-share layout without opening a native window."""

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from observatory import film_layout

STUDY = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("launch_transport_fixture", STUDY / "tools/observatory/launch.py")
launch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launch)

GRES = "Name=shard Type=user Count=32 File=/dev/nvidia0\nName=shard Type=workstation Count=32 File=/dev/nvidia1\n"
NODE = "NodeName=jwst-ws\n   AllocTRES=cpu=8,gres/shard:user=6\n"


def proc_tree(root, cards):
    for index, (model, uuid, minor) in enumerate(cards):
        folder = root / f"0000:0{index}:00.0"
        folder.mkdir(parents=True)
        (folder / "information").write_text(f"Model: \t\t {model}\nIRQ:   \t\t 42\nGPU UUID: \t {uuid}\nDevice Minor: \t {minor}\n")


class InventoryTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.proc = Path(self.temporary.name) / "gpus"
        proc_tree(self.proc, [("NVIDIA RTX PRO 6000 Max-Q", "GPU-team", "0"), ("NVIDIA RTX PRO 6000 Workstation", "GPU-display", "1")])

    def test_identities_come_from_proc_without_opening_a_device(self):
        rows = launch.gpu_identities(self.proc)
        self.assertEqual([row["uuid"] for row in rows], ["GPU-team", "GPU-display"])
        self.assertEqual(rows[0]["minor"], "0")
        self.assertEqual(rows[1]["name"], "NVIDIA RTX PRO 6000 Workstation")

    def test_closed_devices_leave_memory_unknown_and_a_stream_never_reads_displays(self):
        real_read = Path.read_text

        def read(path, *args, **kwargs):
            return GRES if str(path) == "/etc/slurm/gres.conf" else real_read(path, *args, **kwargs)

        with (
            patch.object(launch, "gpu_identities", return_value=launch.gpu_identities(self.proc)),
            patch.object(
                launch,
                "output",
                side_effect=lambda command: (_ for _ in ()).throw(subprocess.CalledProcessError(9, command)) if command[0] == "nvidia-smi" else NODE,
            ),
            patch.object(launch, "display_records", side_effect=AssertionError("a stream reads no X display")),
            patch.object(Path, "read_text", read),
        ):
            devices = launch.inventory("webrtc")
        team = next(device for device in devices if device["type"] == "user")
        self.assertIsNone(team["memory_total_mib"])
        self.assertEqual(team["shards_available"], 26)
        self.assertFalse(team["native_display"])


class AccountingStartTests(unittest.TestCase):
    def test_a_pacific_evening_launch_queries_its_local_date(self):
        import time

        previous = os.environ.get("TZ")
        os.environ["TZ"] = "America/Los_Angeles"
        time.tzset()
        try:
            self.assertEqual(launch.accounting_start("2026-10-01T01:01:02.373454+00:00"), "2026-09-30T18:01:02")
        finally:
            if previous is None:
                os.environ.pop("TZ")
            else:
                os.environ["TZ"] = previous
            time.tzset()


class PartitionPolicyTests(unittest.TestCase):
    def table(self, directory):
        path = Path(directory) / "policy.conf"
        rows = [
            "META\trev\tnow",
            "USER\t1007\tmember\tdigital_twin",
            "USER\t1010\tteammate\tdigital_twin",
            "USER\t1020\tnarrow\tdigital_twin",
            "PART\tdigital_twin\t*\t*\tinteractive\t1\t2\t12\t12\t32\t64\t480\t12",
            "PART\tdigital_twin\tmember\t1007\tinteractive\t1\t2\t12\t12\t16\t48\t240\t12",
            "PART\tdigital_twin\tnarrow\t1020\tbatch\t1\t2\t12\t12\t32\t64\t4320\t12",
        ]
        path.write_text("\n".join(rows) + "\n")
        return path

    def test_a_personal_row_wins_over_the_account_row(self):
        with tempfile.TemporaryDirectory() as directory:
            limits = launch.partition_limits("interactive", uid=1007, conf=self.table(directory))
        self.assertEqual((limits["max_cpus"], limits["max_memory_gib"], limits["max_wall_minutes"]), (16, 48, 240))
        self.assertTrue(limits["source"].endswith("digital_twin:1007"))

    def test_an_account_member_without_a_row_takes_the_account_row(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SLURM_ACCOUNT", None)
            limits = launch.partition_limits("interactive", uid=1010, conf=self.table(directory))
        self.assertEqual((limits["max_cpus"], limits["max_memory_gib"], limits["max_wall_minutes"]), (32, 64, 480))
        self.assertTrue(limits["source"].endswith("digital_twin:*"))
        cpus, memory, time_limit, notes = launch.within_policy(32, "96G", "08:00:00", limits)
        self.assertEqual((cpus, memory, time_limit, len(notes)), (32, "64G", "08:00:00", 1))

    def test_personal_rows_without_the_partition_do_not_fall_back(self):
        with tempfile.TemporaryDirectory() as directory:
            self.assertIsNone(launch.partition_limits("interactive", uid=1020, conf=self.table(directory)))

    def test_no_account_leaves_the_requests(self):
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SLURM_ACCOUNT", None)
            self.assertIsNone(launch.partition_limits("interactive", uid=4242, conf=self.table(directory)))
        self.assertEqual(launch.within_policy(32, "96G", "08:00:00", None), (32, "96G", "08:00:00", []))

    def test_time_and_memory_units(self):
        limits = {"max_cpus": 32, "max_memory_gib": 64, "max_wall_minutes": 480}
        self.assertEqual(launch.within_policy(48, "48000", "10:00:00", limits)[:3], (32, "48000", "08:00:00"))
        self.assertEqual(launch.memory_gib("96G"), 96.0)
        self.assertEqual(launch.memory_gib("65536M"), 64.0)
        self.assertEqual(launch.memory_gib("1T"), 1024.0)


class StreamEndpointTests(unittest.TestCase):
    def runner(self, address="4: tailscale0    inet 100.64.0.7/32 scope global tailscale0", listening=()):
        def run(command, **_kwargs):
            if command[0] == "ip":
                return SimpleNamespace(stdout=address)
            rows = "\n".join(f"LISTEN 0 128 0.0.0.0:{port} 0.0.0.0:*" for port in listening)
            return SimpleNamespace(stdout=rows)

        return run

    def test_first_free_slot_from_the_account_offset_skips_listening_and_reserved_ports(self):
        environment = {"OBS_STREAM_SLOTS": "10", "OBS_STREAM_RESERVED_SLOTS": "4"}
        start = os.getuid() % 10
        busy = 49100 + start
        with patch.dict(os.environ, environment):
            endpoint = launch.stream_endpoint(self.runner(listening=(busy,)))
        self.assertEqual(endpoint["server"], "100.64.0.7")
        self.assertNotEqual(endpoint["signal_port"], busy)
        self.assertNotEqual(endpoint["slot"], 4)
        self.assertEqual(endpoint["stream_port"] - 47998, endpoint["signal_port"] - 49100)

    def test_a_tailnet_without_an_address_is_refused(self):
        with self.assertRaisesRegex(RuntimeError, "no IPv4 address"):
            launch.stream_endpoint(self.runner(address=""))

    def test_every_slot_in_use_is_refused(self):
        with patch.dict(os.environ, {"OBS_STREAM_SLOTS": "2", "OBS_STREAM_RESERVED_SLOTS": ""}):
            with self.assertRaisesRegex(RuntimeError, "slots"):
                launch.stream_endpoint(self.runner(listening=(49100, 49101)))


class KitArgumentTests(unittest.TestCase):
    def test_unset_knobs_add_nothing(self):
        with patch.dict(os.environ, {"OBS_KIT_CACHE_ROOT": "", "OBS_KIT_LOG_FILE": ""}):
            self.assertEqual(launch.kit_cache_and_log_arguments(), [])

    def test_cache_root_and_log_file_become_kit_arguments(self):
        root = "/data/shared/ov-cache/digital-twin-demo/kit/users/member/kit"
        log = "/data/shared/ov-cache/logs/member/run/kit.log"
        with patch.dict(os.environ, {"OBS_KIT_CACHE_ROOT": root, "OBS_KIT_LOG_FILE": log}):
            arguments = launch.kit_cache_and_log_arguments()
        self.assertEqual(arguments[:2], ["--portable-root", root])
        self.assertIn(f"--/rtx-transient/resourcemanager/localTextureCachePath={root}/cache/texturecache", arguments)
        self.assertIn(f"--/log/file={log}", arguments)

    def test_paths_outside_the_mounted_tree_are_refused(self):
        with patch.dict(os.environ, {"OBS_KIT_CACHE_ROOT": "/home/member/kit", "OBS_KIT_LOG_FILE": ""}):
            with self.assertRaisesRegex(ValueError, "under /data"):
                launch.kit_cache_and_log_arguments()

    def test_member_sampling_runs_inside_the_session_job(self):
        calls = []

        def run(command, **_kwargs):
            calls.append(command)
            return SimpleNamespace(stdout="")

        launch.session_vram_row("8901", "GPU-team", run=run, inside=True)
        self.assertEqual(calls[1][:5], ["srun", "--overlap", "--jobid=8901", "-n1", "--quiet"])
        self.assertEqual(calls[1][5], "nvidia-smi")


class ScreenShareLayoutTests(unittest.TestCase):
    path = str(STUDY / "config/observatory/demo_screenshare_v1.json")

    def test_demo_layout_keeps_the_director_to_a_quarter_and_the_console_to_warnings(self):
        with patch.dict(os.environ, {"OBS_DIRECTOR_DOCK_FRACTION": "", "OBS_CONSOLE_DOCK_FRACTION": ""}):
            spec = film_layout.load_layout(self.path)["spec"]
        self.assertLessEqual(spec["director"]["fraction"], 0.25)
        self.assertFalse(spec["director"]["require_no_scroll"])
        self.assertEqual(spec["console"]["minimum_level"], "warn")
        self.assertTrue(all(spec["hud"].values()))
        self.assertEqual(spec["overrides"], {})

    def test_knob_overrides_resize_the_docks_and_are_recorded(self):
        with patch.dict(os.environ, {"OBS_DIRECTOR_DOCK_FRACTION": "0.2", "OBS_CONSOLE_DOCK_FRACTION": "0.12"}):
            spec = film_layout.load_layout(self.path)["spec"]
        self.assertEqual(spec["director"]["fraction"], 0.2)
        self.assertEqual(spec["console"]["fraction"], 0.12)
        self.assertEqual(spec["overrides"], {"OBS_DIRECTOR_DOCK_FRACTION": 0.2, "OBS_CONSOLE_DOCK_FRACTION": 0.12})

    def test_an_out_of_range_override_is_refused(self):
        with patch.dict(os.environ, {"OBS_DIRECTOR_DOCK_FRACTION": "1.4"}):
            with self.assertRaisesRegex(ValueError, "between zero and one"):
                film_layout.load_layout(self.path)

    def test_an_unknown_console_level_is_refused(self):
        import json

        with tempfile.TemporaryDirectory() as directory:
            spec = json.loads(Path(self.path).read_text())
            spec["console"]["minimum_level"] = "verbose"
            path = Path(directory) / "layout.json"
            path.write_text(json.dumps(spec))
            with self.assertRaisesRegex(ValueError, "minimum_level"):
                film_layout.load_layout(str(path))

    def test_the_layout_level_reaches_the_console(self):
        with patch.dict(os.environ, {"OBS_DIRECTOR_DOCK_FRACTION": "", "OBS_CONSOLE_DOCK_FRACTION": ""}):
            spec = film_layout.load_layout(self.path)["spec"]
        window = SimpleNamespace(visible=True, dock_in=lambda *args: None, focus=lambda: None)
        workspace = SimpleNamespace(get_window=lambda name: window)
        settings = SimpleNamespace(set=lambda key, value: None)
        runtime = SimpleNamespace(window=window, view=SimpleNamespace(id="Viewport"))
        levels = []
        inspectors = SimpleNamespace(enable_console_activity=lambda level="info": levels.append(level) or {"minimum_display_level": level})
        with patch.dict(sys.modules, {"observatory.inspectors": inspectors}):
            applied = film_layout.apply_film_layout(runtime, spec, workspace, SimpleNamespace(RIGHT="right", BOTTOM="bottom"), settings)
        self.assertEqual(levels, ["warn"])
        self.assertEqual(applied["console"]["minimum_display_level"], "warn")


class AdapterLinkTests(unittest.TestCase):
    def test_a_hydration_link_into_the_publication_is_verified_by_its_bytes(self):
        from observatory.common import sha256
        from observatory.encounter_runtime import adapter_file_digest

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            published = root / "publication/veritas/source.usdz"
            published.parent.mkdir(parents=True)
            published.write_bytes(b"published adapter bytes")
            adapter = root / "attempt/veritas"
            adapter.mkdir(parents=True)
            (adapter / "source.usdz").symlink_to(published)
            self.assertEqual(adapter_file_digest(adapter, "source.usdz"), sha256(published))
            (root / "attempt/secret.json").write_text("{}")
            self.assertIsNone(adapter_file_digest(adapter, "../secret.json"))
            self.assertIsNone(adapter_file_digest(adapter, "textures/../../secret.json"))


class LeadGroupTests(unittest.TestCase):
    def test_named_groups_lead_in_order_and_transport_keeps_its_place(self):
        from observatory.director import lead_groups

        groups = {"Transport": [], "Context & Views": [], "Demo Scenes": []}
        with patch.dict(os.environ, {"OBS_DIRECTOR_LEAD_GROUPS": "Demo Scenes, Missing, Transport, Context & Views"}):
            self.assertEqual(lead_groups(groups), ["Demo Scenes", "Context & Views"])
        with patch.dict(os.environ, {"OBS_DIRECTOR_LEAD_GROUPS": ""}):
            self.assertEqual(lead_groups(groups), [])


if __name__ == "__main__":
    unittest.main()
