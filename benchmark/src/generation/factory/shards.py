"""Frame-range shards of one run; no Isaac imports.

Several renderer processes write disjoint global frame ranges into one named run
directory (``FACTORY_RUN_ID``). Frame-indexed reseeding preserves sampled scene state
across process boundaries; RGB and raw bounding boxes can still differ between runs. The refined-bbox pass is deferred and finished
by ``finalize_run.py`` once every shard is complete.
"""
import os
import fcntl
from pathlib import Path

REFINED_PATTERNS = ('refined_bbox_{:04d}.json', 'refined_bbox_preview_{:04d}.png')


def frame_range(frames, environ=None):
    """Return (start, stop) from FACTORY_FRAME_START/STOP, defaulting to the whole run."""
    environ = os.environ if environ is None else environ
    start = int(environ.get('FACTORY_FRAME_START', 0))
    stop = int(environ.get('FACTORY_FRAME_STOP', frames))
    if not 0 <= start < stop <= frames:
        raise ValueError(f'Frame range {start}..{stop} does not fit inside 0..{frames}')
    return start, stop


def is_partial(frames, environ=None):
    """True when the environment selects fewer than all frames."""
    return frame_range(frames, environ) != (0, frames)


def split_frames(total, workers):
    """Split 0..total into ``workers`` contiguous, disjoint (start, stop) ranges that cover it."""
    if total < 1 or workers < 1 or workers > total:
        raise ValueError(f'Cannot split {total} frames across {workers} workers')
    base, extra = divmod(total, workers)
    ranges, start = [], 0
    for index in range(workers):
        stop = start + base + (1 if index < extra else 0)
        ranges.append((start, stop))
        start = stop
    return ranges


def refined_present(dataset, frame):
    """True when both refined-bbox artifacts of a frame exist and are non-empty."""
    dataset = Path(dataset)
    return all((dataset / pattern.format(frame)).is_file() and (dataset / pattern.format(frame)).stat().st_size > 0
               for pattern in REFINED_PATTERNS)


def frames_missing_refinement(dataset, frames):
    """Frame ids in 0..frames that still need the refined-bbox pass."""
    return [frame for frame in range(frames) if not refined_present(dataset, frame)]


def acquire_launch_lock(bundle, frames, environ=None):
    """Hold a byte-range lock so overlapping frame writers cannot share a bundle."""
    environ = os.environ if environ is None else environ
    start, stop = frame_range(frames, environ)
    lock = (Path(bundle) / '.launch.lock').open('a')
    try:
        fcntl.lockf(lock, fcntl.LOCK_EX | fcntl.LOCK_NB, stop - start, start)
    except BaseException:
        lock.close()
        raise
    return lock
