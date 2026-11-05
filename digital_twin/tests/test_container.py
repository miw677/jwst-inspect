"""Container steps never inherit a personal credential, because a profiled step records its whole environment."""

from __future__ import annotations

from dtlib import container


def test_credentials_are_withheld_and_the_rest_passes() -> None:
    environ = {
        "HUGGING_FACE_HUB_TOKEN": "hf_x",
        "HF_TOKEN": "hf_x",
        "GITTEMU_API_KEY": "k",
        "AWS_SECRET_ACCESS_KEY": "s",
        "SSH_AUTH_SOCK": "/run/user/1/agent",
        "PATH": "/usr/bin",
        "HOME": "/tmp/home",
        "SLURM_JOB_ID": "1",
        "PYTHONPATH": "/src",
        "OMNI_KIT_ACCEPT_EULA": "Y",
    }
    kept, dropped = container.without_credentials(environ)
    assert dropped == ["AWS_SECRET_ACCESS_KEY", "GITTEMU_API_KEY", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "SSH_AUTH_SOCK"]
    assert kept == {"PATH": "/usr/bin", "HOME": "/tmp/home", "SLURM_JOB_ID": "1", "PYTHONPATH": "/src", "OMNI_KIT_ACCEPT_EULA": "Y"}


def test_lines_a_wedged_kit_keeps_writing_are_not_progress() -> None:
    import re

    noise = re.compile(container.NOISE_PATTERN)
    # the two line shapes job 26581's hung capture kept appending (D-apmc5-727)
    assert noise.search("sh: 1: zenity: not found")
    assert noise.search('2026-10-26T16:49:08Z [7,737ms] [Warning] [carb.omniclient.plugin]  1733096: OmniHub: ThreadId(02) Hub encountered error. Trying to reconnect to Hub.')
    assert not noise.search("[CAPTURE view] name=g00_c15 status=MEASURED")


def test_concurrent_launches_set_up_one_home_without_racing(tmp_path, monkeypatch) -> None:
    import pathlib
    import threading

    # two capture lanes of g1_24_core_visual_v4 (job 36642) set up a new home at once and one lost its temporary file to the other's rename
    monkeypatch.setenv("DT_OMNIVERSE_HOME", str(tmp_path))
    workers = 4
    barrier = threading.Barrier(workers, timeout=10)
    original = pathlib.Path.replace

    def replace(self, target):
        if self.name.endswith(".tmp"):
            barrier.wait()
        return original(self, target)

    monkeypatch.setattr(pathlib.Path, "replace", replace)
    errors = []

    def launch() -> None:
        try:
            container.omniverse_home("race_case")
        except Exception as exc:  # noqa: BLE001 - every lane's failure is the finding
            errors.append(exc)

    lanes = [threading.Thread(target=launch) for _ in range(workers)]
    for lane in lanes:
        lane.start()
    for lane in lanes:
        lane.join()
    config = tmp_path / "race_case/.nvidia-omniverse/config"
    assert errors == []
    assert (config / "privacy.toml").read_text(encoding="utf-8").startswith("[privacy]")
    assert not list(config.glob("*.tmp"))
