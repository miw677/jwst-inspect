"""Figure publication: display inline, save under the run, validate the file, and write the sidecar it is cited by."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt

# The project document theme, applied once so every figure in every stage matches the exported PDF.
DARK_BACKGROUND = "#121212"
BODY_TEXT = "#e8e8e8"
ACCENT = "#76b900"
GRID = "#3a3a3a"
PANEL = "#1a1a1a"

SERIES_COLORS = (ACCENT, "#4da3ff", "#ff8c42", "#c678dd", "#e5c07b", "#56b6c2")


def use_project_theme() -> dict[str, str]:
    """Apply the project dark theme to matplotlib and report the palette in force."""
    mpl.rcParams.update(
        {
            "figure.facecolor": DARK_BACKGROUND,
            "axes.facecolor": PANEL,
            "savefig.facecolor": DARK_BACKGROUND,
            "text.color": BODY_TEXT,
            "axes.labelcolor": BODY_TEXT,
            "axes.edgecolor": GRID,
            "axes.titlecolor": "#f2f2f2",
            "xtick.color": BODY_TEXT,
            "ytick.color": BODY_TEXT,
            "grid.color": GRID,
            "grid.alpha": 0.5,
            "axes.grid": True,
            "axes.prop_cycle": mpl.cycler(color=list(SERIES_COLORS)),
            "figure.dpi": 110,
            "savefig.bbox": "tight",
            "legend.framealpha": 0.85,
            "legend.facecolor": PANEL,
            "legend.edgecolor": GRID,
        }
    )
    return {"background": DARK_BACKGROUND, "text": BODY_TEXT, "accent": ACCENT}


COMPUTE_SERIES = (("cpu_pct", "CPU (%)", "left"), ("gpu_util_pct", "GPU util (%)", "left"), ("ram_used_gib", "RAM (GiB)", "right"), ("gpu_mem_mib", "GPU mem (GiB)", "right"), ("disk_write_mib", "disk write (MiB)", "right"), ("net_recv_mib", "net recv (MiB)", "right"))


def compute_plot(samples, *, title: str) -> plt.Figure:
    """Draw the whole-notebook compute usage on one figure: percentages on the left axis, sizes on the right, phases shaded."""
    fig, left = plt.subplots(figsize=(13, 5.2))
    right = left.twinx()
    right.grid(False)
    for column, label, side in COMPUTE_SERIES:
        if column not in samples.columns:
            continue
        values = samples[column] / 1024.0 if column == "gpu_mem_mib" else samples[column]
        (left if side == "left" else right).plot(samples["elapsed_s"], values, label=label, linewidth=1.2)
    if "phase" in samples.columns:
        phases = samples["phase"].astype(str).tolist()
        starts = [0] + [i for i in range(1, len(phases)) if phases[i] != phases[i - 1]]
        for index, start in enumerate(starts):
            end = starts[index + 1] if index + 1 < len(starts) else len(phases)
            left.axvspan(samples["elapsed_s"].iloc[start], samples["elapsed_s"].iloc[end - 1], alpha=0.06 if index % 2 else 0.12, color=ACCENT)
            left.text(samples["elapsed_s"].iloc[start], left.get_ylim()[1] * 0.98, phases[start], fontsize=6, rotation=90, va="top", color=BODY_TEXT)
    left.set_xlabel("elapsed (s)")
    left.set_ylabel("percent")
    right.set_ylabel("GiB, MiB")
    handles = left.get_legend_handles_labels()[0] + right.get_legend_handles_labels()[0]
    labels = left.get_legend_handles_labels()[1] + right.get_legend_handles_labels()[1]
    left.legend(handles, labels, fontsize=7, ncol=3, loc="upper left")
    left.set_title(title)
    return fig


def publish(fig: plt.Figure, path: Path, *, subject: str, sidecar: dict[str, Any], dpi: int = 140) -> Path:
    """Display a figure, save it, validate the file, and write the sidecar that prose cites instead of the image."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    # matplotlib infers the container from the extension, and the atomic temporary name ends in .tmp, so the
    # format is stated rather than inferred.
    fig.savefig(temporary, dpi=dpi, format=path.suffix.lstrip("."))
    temporary.replace(path)
    # the notebook frontend is a display concern of the publishing cell, not of every consumer that imports dtlib for materials or config
    from IPython.display import display

    display(fig)
    plt.close(fig)

    if not path.exists() or path.stat().st_size == 0:
        raise OSError(f"figure write failed or produced an empty file: {path}")

    sidecar_path = path.with_suffix(path.suffix + ".sidecar.json")
    payload = {"subject": subject, "figure": path.name, **sidecar}
    sidecar_temp = sidecar_path.with_suffix(".tmp")
    sidecar_temp.write_text(json.dumps(payload, indent=2, default=str) + "\n", encoding="utf-8")
    sidecar_temp.replace(sidecar_path)

    print(f"[FIGURE] path={path} kib={path.stat().st_size / 1024:,.1f} sidecar={sidecar_path.name} subject={subject}", flush=True)
    return path
