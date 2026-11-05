"""Decide where a benchmark run may write: private scratch or the team run tree, never published source, sealed records or the shared tree."""
import os
from pathlib import Path


def knob(name, default):
    """Read one environment knob with its documented default."""
    return os.environ.get(name, default)


def roots(value):
    """Expand a colon-separated root list, substituting {user} with the invoking account."""
    user = os.environ['USER']
    return tuple(Path(part.replace('{user}', user)).expanduser().resolve() for part in value.split(':') if part)


def allowed_roots():
    """Roots a run may write under; the team run tree is readable and writable by every teammate."""
    return roots(knob('BENCHMARK_RUN_ROOTS', '/data/scratch/{user}:/data/groups/benchmark/runs'))


def protected_roots():
    """Roots no run may write under, even when an allowed root contains them."""
    return roots(knob('BENCHMARK_PROTECTED_ROOTS', '/data/groups/benchmark/source:/data/groups/benchmark/records:/data/shared'))


def refusal(path):
    """Return why a run path is refused, or None when it may be written."""
    resolved = Path(path).expanduser().resolve()
    for root in protected_roots():
        if resolved.is_relative_to(root):
            return f'{resolved} is inside protected root {root}'
    allowed = allowed_roots()
    if not any(resolved.is_relative_to(root) for root in allowed):
        listed = ', '.join(str(root) for root in allowed)
        return f'{resolved} is outside the allowed run roots ({listed}); add a root with BENCHMARK_RUN_ROOTS'
    return None
