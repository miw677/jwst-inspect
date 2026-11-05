"""Epoch grid of a scientific sequence: the indices its frames carry and how a capture window's closure is checked against them."""


def frame_indices(record):
    """Check a sequence's frame indices against its epoch grid and return them; with a capture window every epoch below next_index is either photographed or listed as skipped."""
    indices = [frame["index"] for frame in record.get("frames", [])]
    window = record.get("capture_window")
    if window is None:
        if indices != list(range(len(indices))):
            raise ValueError("recorded frame identifiers are not contiguous")
        return indices
    skipped = [item["index"] for item in record.get("skipped", [])]
    if indices != sorted(indices) or skipped != sorted(skipped) or sorted(indices + skipped) != list(range(record.get("next_index", -1))):
        raise ValueError("captured and skipped epochs do not partition the sequence epochs below next_index")
    return indices


def epoch(record, index):
    """TDB seconds of one epoch on the sequence cadence."""
    return record["initial_et"] + index * record["step_tdb_seconds"]


def window_closure(record, last_packet):
    """Why a capture-window sequence may count as complete, or raise: the next cadence epoch left the photographed phases without an abort, and the last photograph belongs to the recorded encounter inside the window."""
    window, completion, frames = record.get("capture_window"), record.get("completion", {}), record.get("frames", [])
    if window is None or completion.get("reason") != "capture_window_closed" or not frames:
        raise ValueError("sequence did not close a capture window after photographing it")
    frame_indices(record)
    phases = window.get("phases")
    if completion.get("phase") == "abort" or phases is not None and completion.get("phase") in phases:
        raise ValueError(f"capture window closed in phase {completion.get('phase')!r}, not after the photographed phases {phases}")
    if completion.get("et") != epoch(record, record["next_index"]) or not frames[-1]["et"] < completion["et"]:
        raise ValueError("capture window closure is not the cadence epoch after the last recorded one")
    identity = record.get("encounter_identity") or {}
    if not identity:
        raise ValueError("capture window sequence carries no encounter identity")
    if (
        last_packet.get("status") != "running" or phases is not None and last_packet.get("phase") not in phases
        or last_packet.get("et") != frames[-1]["et"] or any(last_packet.get(key) != value for key, value in identity.items())
    ):
        raise ValueError("last photograph's encounter packet is not the recorded encounter running inside the capture window")
    closing = completion.get("packet")
    if closing is not None and (
        closing.get("phase") != completion["phase"] or closing.get("et") != completion["et"]
        or closing.get("status") not in ("running", "complete") or any(closing.get(key) != value for key, value in identity.items())
    ):
        raise ValueError("capture window closing packet disagrees with the recorded closure")
    return {"reason": "capture_window_closed", "phase": completion["phase"], "et": completion["et"], "closing_packet": closing is not None}
