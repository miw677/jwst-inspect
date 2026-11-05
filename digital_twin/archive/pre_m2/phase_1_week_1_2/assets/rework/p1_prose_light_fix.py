#!/usr/bin/env python3
"""Follow-up to the light prose pass: three comment blocks trimmed to the house limits."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prose_edit

EDITS = [
    (3, "# OpenUSD schemas and dependency analysis (usd-core)", "# OpenUSD schemas and dependencies"),
    (3,
     "# The one card this run may place work on. A CUDA context binds the ordinal it was created with, so the scope\n"
     "# is set above every import that could create one, and section 4.5 asserts RUN_GPU_UUID still agrees with it.\n"
     "# A UUID rather than an index: the site publishes the shared Max-Q as /dev/nvidia0 (NVML minor 0) while CUDA\n"
     "# enumerates the administrative card as ordinal 0, so an index here can name either card.",
     "# The one card this run may place work on, scoped above every import that could create a CUDA context and\n"
     "# bind an ordinal. A UUID rather than an index: the site publishes the shared Max-Q as /dev/nvidia0 (NVML\n"
     "# minor 0) while CUDA calls the administrative card ordinal 0, so an index here can name either card."),
    (281,
     "# One authoritative release gate: the gate file names every required state with its exact required value,\n"
     "# carries the hash chain a promotion must match, and fails closed on anything it cannot prove. The notebook\n"
     "# resolves what it can and leaves the packaging-decided states unevaluated, so an unfinished run never reads\n"
     "# as ready.",
     "# One authoritative release gate: it names every required state with its exact required value, carries the\n"
     "# hash chain a promotion must match, and fails closed on anything it cannot prove. The notebook leaves the\n"
     "# packaging-decided states unevaluated, so an unfinished run never reads as ready."),
]

if __name__ == "__main__":
    prose_edit.apply(EDITS)
