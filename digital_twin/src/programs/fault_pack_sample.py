"""Load one visual and one temporal G1-24 example from a fault pack folder using only the pack's own tables and files."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main(argv: list[str] | None = None) -> int:
    """Print one observable visual pair with its mask and one thrust-fault episode pair with its command and channel verdicts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pack", type=Path, help="the fault pack folder")
    root = parser.parse_args(argv).pack
    events = pd.read_parquet(root / "event_truth.parquet")
    pairs = pd.read_parquet(root / "pairs.parquet")
    masks = pd.read_parquet(root / "spatial_masks.parquet")
    observability = pd.read_parquet(root / "channel_observability.parquet")
    print(f"events={len(events)} pairs={len(pairs)} masks={len(masks)} observability={len(observability)} truth_access={events.truth_access.iloc[0]}")
    visual = pairs[(pairs.group == "visual") & (pairs.observable_positive.astype("boolean").fillna(False))].iloc[0]
    images = {}
    for state in ("healthy", "anomalous"):
        sidecar_path = root / visual[state]
        sidecar = json.loads(sidecar_path.read_text(encoding="utf-8"))
        images[state] = np.load(sidecar_path.parent / sidecar["buffers"]["rgb"]["path"])
    mask_row = masks[(masks.target == visual.target) & (masks.severity == visual.severity) & (masks.pair_id == visual.pair_id.split("__", 2)[2])].iloc[0]
    mask = np.load(root / mask_row["mask"])
    change = np.abs(images["healthy"][..., :3].astype(float) - images["anomalous"][..., :3].astype(float)).max(axis=2)
    print(f"visual pair={visual.pair_id} label={visual.label} image={images['healthy'].shape} mask_pixels={int(mask.sum())} mean_change_in_mask={change[mask].mean():.2f} mean_change_outside={change[~mask].mean():.2f}")
    temporal = pairs[(pairs.group == "temporal") & (pairs.family == "thrust_underperformance")].iloc[0]
    event = events[events.event_id == temporal.event_id].iloc[0]
    command = json.loads((root / event.truth_record).read_text(encoding="utf-8"))
    healthy, anomalous = pd.read_parquet(root / temporal.healthy), pd.read_parquet(root / temporal.anomalous)
    inside = (healthy.t_s >= command["onset_s"]) & (healthy.t_s < command["onset_s"] + command["duration_s"])
    columns = ["relative_m_0", "relative_m_1", "relative_m_2"]
    drift = np.abs(anomalous.loc[inside, columns].to_numpy() - healthy.loc[inside, columns].to_numpy()).max()
    print(f"temporal pair={temporal.pair_id} {event.parameter}={event.value:.4f} thruster={command['thruster']} onset_s={command['onset_s']:.1f} rows={len(healthy)} max_position_change_m={drift:.4g}")
    seen = observability[observability.event_id == temporal.event_id]
    print("channels: " + ", ".join(f"{row.channel}={row.observable}" for row in seen.itertuples()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
