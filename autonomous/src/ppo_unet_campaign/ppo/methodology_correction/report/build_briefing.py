"""Current public briefing entry point; actual accepted paired-seed results only.

The historical six-model-only draft is preserved byte-for-byte in
source-snapshots/build_briefing-before-public013.py. The current renderer
consumes full-study012's strict schema: actually frozen expected_seeds,
all attempted pairs/failures, equal training budgets and a separately
pinned independent root acceptance. Reviewed prospective clock-prefix
reduction is supported; unexplained omissions and winning-seed selection
are rejected. A one-pair result is not called repeatable.

No report is exported without actual accepted inputs. No PDF operation
marker, model inference, scoring, archive or browser work is added here.
"""
from pathlib import Path
import runpy

if __name__ == "__main__":
    runpy.run_path(str(Path(__file__).resolve().parent / "render_public013.py"),
                   run_name="__main__")
