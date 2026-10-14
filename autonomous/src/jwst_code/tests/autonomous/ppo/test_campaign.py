"""Resumable PPO campaign: segment planning, kill/resume without redone updates, retention and curves."""

from autonomous.evaluation.artifact_io import atomic_json
from autonomous.ppo import campaign as cp
from launchers import run_ppo_campaign
from pathlib import Path
import csv
import hashlib
import json
import pytest


REQUEST = {"seed": 50, "iterations": 400, "save_interval": 10, "checkpoint": "", "run_config": {"gpu_slices": 4}}


class FakeTrainer:
    """Mimic run_training: checkpoints every save_interval and at the end, each recorded after its bytes exist.

    `kill_after` stops a segment after that many updates, before its final save, as a cancelled job would.
    """

    def __init__(self, save_interval=10, kill_after=None):
        self.save_interval, self.kill_after, self.calls = save_interval, kill_after, []

    def __call__(self, directory: Path, request: dict) -> int:
        self.calls.append(request)
        start = -1
        if request["checkpoint"]:
            start = json.loads(Path(request["checkpoint"]).read_text())["iter"]
        first, last = start + 1, start + request["iterations"]
        manifest = {"initial_iteration": start, "iteration": start, "latest_checkpoint": None}
        killed = self.kill_after is not None and request["iterations"] > self.kill_after
        stop = first + self.kill_after - 1 if killed else last
        for it in range(first, stop + 1):
            if it % self.save_interval == 0 or (it == last and not killed):
                self._save(directory, manifest, it)
            (directory / "scalars.jsonl").open("a").write(json.dumps({"tag": "Loss/value", "step": it, "v": it}) + "\n")
        self.kill_after = None if killed else self.kill_after   # only the first segment is killed
        return 1 if killed else 0

    @staticmethod
    def _save(directory, manifest, it):
        path = directory / f"model_{it}.pt"
        path.write_text(json.dumps({"iter": it}))
        manifest.update(iteration=it, latest_checkpoint=str(path),
                        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        atomic_json(directory / "training_manifest.json", manifest)


def _scalars(segment):
    path = segment / "scalars.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            yield row["tag"], row["step"], row["v"], 0.0


def test_settings_reject_bad_values():
    with pytest.raises(ValueError):
        cp.CampaignSettings(0, 10)
    with pytest.raises(ValueError):
        cp.CampaignSettings(10, 10, retain_last=-1)


def test_init_refuses_a_different_campaign_in_the_same_root(tmp_path):
    cp.init_campaign(tmp_path, REQUEST, cp.CampaignSettings(100, 40))
    cp.init_campaign(tmp_path, REQUEST, cp.CampaignSettings(100, 40))       # same campaign: idempotent
    with pytest.raises(ValueError, match="different campaign"):
        cp.init_campaign(tmp_path, REQUEST, cp.CampaignSettings(200, 40))
    with pytest.raises(ValueError, match="from scratch"):
        cp.init_campaign(tmp_path / "x", {**REQUEST, "checkpoint": "/a/model_9.pt"}, cp.CampaignSettings(10, 10))


def test_segments_cover_the_target_exactly(tmp_path):
    cp.init_campaign(tmp_path, REQUEST, cp.CampaignSettings(100, 40))
    trainer = FakeTrainer()
    state = cp.run_campaign(tmp_path, trainer, log=lambda _: None)
    assert state == {"state": "completed", "completed_iterations": 100, "total_iterations": 100}
    assert [c["iterations"] for c in trainer.calls] == [40, 40, 20]
    assert [Path(c["checkpoint"]).name if c["checkpoint"] else "" for c in trainer.calls] == ["", "model_39.pt", "model_79.pt"]
    assert cp.latest_checkpoint(tmp_path)["iteration"] == 99
    assert cp.next_segment(tmp_path) is None


def test_kill_then_restart_resumes_from_last_checkpoint_without_redoing_saved_updates(tmp_path):
    cp.init_campaign(tmp_path, REQUEST, cp.CampaignSettings(100, 40, max_failed_segments=0))
    # First job: killed after 25 updates (last durable checkpoint model_20), then the job ends.
    stop_after_first = iter([False, True])
    first = cp.run_campaign(tmp_path, FakeTrainer(kill_after=25), should_stop=lambda: next(stop_after_first),
                            log=lambda _: None)
    assert first["state"] == "stopped" and cp.completed_iterations(tmp_path) == 21
    # Requeued job: a fresh process resumes from model_20 and asks only for what is missing.
    trainer = FakeTrainer()
    assert cp.run_campaign(tmp_path, trainer, log=lambda _: None)["state"] == "completed"
    assert Path(trainer.calls[0]["checkpoint"]).name == "model_20.pt"
    assert sum(c["iterations"] for c in trainer.calls) == 100 - 21
    assert cp.completed_iterations(tmp_path) == 100


def test_corrupted_checkpoint_is_skipped(tmp_path):
    cp.init_campaign(tmp_path, REQUEST, cp.CampaignSettings(80, 40))
    cp.run_campaign(tmp_path, FakeTrainer(), log=lambda _: None)
    newest = Path(cp.latest_checkpoint(tmp_path)["path"])
    newest.write_text("truncated")
    assert cp.latest_checkpoint(tmp_path)["iteration"] == 39     # falls back to the earlier segment's record


def test_segments_without_progress_stop_the_campaign(tmp_path):
    cp.init_campaign(tmp_path, REQUEST, cp.CampaignSettings(50, 25, max_failed_segments=1))
    calls = []
    state = cp.run_campaign(tmp_path, lambda d, r: calls.append(r) or 1, log=lambda _: None)
    assert state["state"] == "failed" and len(calls) == 2


def test_retention_keeps_segment_finals_and_newest_periodic(tmp_path):
    cp.init_campaign(tmp_path, REQUEST, cp.CampaignSettings(60, 30, retain_last=2))
    cp.run_campaign(tmp_path, FakeTrainer(), log=lambda _: None)
    kept = sorted(p.name for p in tmp_path.rglob("model_*.pt"))
    # finals model_29 and model_59, plus the two newest periodic ones (model_40, model_50)
    assert kept == ["model_29.pt", "model_40.pt", "model_50.pt", "model_59.pt"]
    assert cp.latest_checkpoint(tmp_path)["iteration"] == 59


def test_retention_zero_keeps_everything(tmp_path):
    cp.init_campaign(tmp_path, REQUEST, cp.CampaignSettings(40, 20))
    cp.run_campaign(tmp_path, FakeTrainer(), log=lambda _: None)
    assert len(list(tmp_path.rglob("model_*.pt"))) == 6           # 0, 10, 19 | 20, 30, 39


def test_heartbeat_records_progress(tmp_path):
    cp.init_campaign(tmp_path, REQUEST, cp.CampaignSettings(20, 20))
    cp.run_campaign(tmp_path, FakeTrainer(), log=lambda _: None)
    beat = json.loads((tmp_path / "heartbeat.json").read_text())
    assert beat["state"] == "completed" and beat["completed_iterations"] == 20 and beat["time_unix"] > 0


def test_curves_join_segments_and_keep_the_later_value_of_a_redone_step(tmp_path):
    cp.init_campaign(tmp_path, REQUEST, cp.CampaignSettings(50, 30, max_failed_segments=0))
    stop = iter([False, True])
    cp.run_campaign(tmp_path, FakeTrainer(kill_after=25), should_stop=lambda: next(stop), log=lambda _: None)
    cp.run_campaign(tmp_path, FakeTrainer(), log=lambda _: None)
    rows = cp.export_curves(tmp_path, tmp_path / "curves.csv", reader=_scalars)
    table = list(csv.DictReader((tmp_path / "curves.csv").open()))
    assert rows == len(table) == 50                                  # steps 0..49, each once
    assert [int(r["iteration"]) for r in table] == list(range(50))
    assert {r["segment"] for r in table if int(r["iteration"]) in (21, 22, 23, 24)} == {"seg_001"}


def test_launcher_init_validates_through_the_training_contract(tmp_path, capsys):
    root = tmp_path / "c"
    assert run_ppo_campaign.main(["init", "--root", str(root), "--total-iterations", "100",
                                  "--segment-iterations", "40", "--seed", "51", "--gpu-slices", "2"]) == 0
    record = json.loads((root / "campaign.json").read_text())
    assert record["request"]["seed"] == 51 and record["request"]["run_config"]["gpu_slices"] == 2
    assert record["settings"]["total_iterations"] == 100
    with pytest.raises(SystemExit):
        run_ppo_campaign.main(["init", "--root", str(tmp_path / "d"), "--total-iterations", "0",
                               "--segment-iterations", "40"])
    capsys.readouterr()
    assert run_ppo_campaign.main(["status", "--root", str(root)]) == 0
    status = json.loads(capsys.readouterr().out)
    assert status["completed_iterations"] == 0 and status["latest_checkpoint"] is None and status["seed"] == 51
