"""Read the scheduler's view of who else holds the shared team card, so a measurement names its co-tenants instead of guessing."""

import getpass
import re
import subprocess

from .common import knob


def gres_cards(tres):
    """The card types a job's GRES names (shard:user, gpu:admin, ...), so tenancy is judged per card and not per node."""
    return {f"{kind}:{card}" for kind, card in re.findall(r"gres/(shard|gpu):([a-z0-9]+)", tres)}


def gpu_cotenants(own_job_id=None, user=None, squeue=None):
    """Running jobs of other accounts (or other jobs of this account) that hold a GPU or shard GRES on the same card as our own job; read from squeue, never remembered. Without an own job every GPU job on the node is listed."""
    user = user or getpass.getuser()
    if squeue is None:
        try:
            squeue = subprocess.run(
                ["squeue", "-h", "-t", "RUNNING", "-o", "%i|%u|%j|%b|%M"],
                capture_output=True,
                text=True,
                timeout=knob("OBS_SQUEUE_TIMEOUT_S", 20.0),
                check=True,
            ).stdout
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"co-tenant probe failed: squeue unavailable: {exc}") from exc
    parsed = []
    for line in squeue.splitlines():
        parts = line.strip().split("|")
        if len(parts) < 5:
            continue
        parsed.append(parts[:5])
    own_cards = set()
    if own_job_id is not None:
        for job_id, _account, _name, tres, _elapsed in parsed:
            if str(job_id) == str(own_job_id):
                # the card is the type name; shard and whole-card grants of one type share the physical device
                own_cards = {card.split(":", 1)[1] for card in gres_cards(tres)}
    rows = []
    for job_id, account, name, tres, elapsed in parsed:
        if own_job_id is not None and str(job_id) == str(own_job_id):
            continue
        cards = {card.split(":", 1)[1] for card in gres_cards(tres)}
        if not cards:
            continue
        if own_cards and not (cards & own_cards):
            continue
        rows.append({"job_id": job_id, "user": account, "name": name, "tres": tres, "elapsed": elapsed, "same_account": account == user})
    return rows
