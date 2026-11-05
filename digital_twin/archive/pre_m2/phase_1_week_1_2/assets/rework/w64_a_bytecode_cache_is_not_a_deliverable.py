"""w64: the provenance bar reads the tree the run produced, not the caches produced by reading it.

Packaging requires every manifest path to carry a provenance row, minus a list of volatile paths that no step
claims: checkpoints, temporary files, the run log that is being written while it is hashed. The container
imports src/kit_app.py and CPython writes src/__pycache__/kit_app.cpython-312.pyc beside it. Nothing produced
that file on purpose, nothing can register it, and packaging stopped on it at the last bar of the run.

A bytecode cache is a byproduct of reading a deliverable, so it joins the volatile list with the other
byproducts. Its source is registered, hashed, and in the bundle; the cache is what an interpreter derives from
that source while reading it, and a second interpreter would derive a different name for it.

Both statements of the list move together: the knob the notebook's own coverage bar reads, and the default the
packaging script falls back to when the environment does not override it.
"""

KNOB_OLD = '''REGISTRY_VOLATILE_GLOBS = knob("REGISTRY_VOLATILE_GLOBS", "**/.ipynb_checkpoints/**,**/*.tmp,**/cufile.log,outputs/logs/run_*.log,outputs/reports/artifact_registry.*,checkpoints/**"'''
KNOB_NEW = '''REGISTRY_VOLATILE_GLOBS = knob("REGISTRY_VOLATILE_GLOBS", "**/.ipynb_checkpoints/**,**/__pycache__/**,**/*.pyc,**/*.tmp,**/cufile.log,outputs/logs/run_*.log,outputs/reports/artifact_registry.*,checkpoints/**"'''

PKG_OLD = '''os.environ.get("DT_P1_REGISTRY_VOLATILE_GLOBS", "**/.ipynb_checkpoints/**,**/*.tmp,**/cufile.log,outputs/logs/run_*.log,outputs/reports/artifact_registry.*,checkpoints/**")'''
PKG_NEW = '''os.environ.get("DT_P1_REGISTRY_VOLATILE_GLOBS", "**/.ipynb_checkpoints/**,**/__pycache__/**,**/*.pyc,**/*.tmp,**/cufile.log,outputs/logs/run_*.log,outputs/reports/artifact_registry.*,checkpoints/**")'''


def apply(nbk):
    nbk.sub(KNOB_OLD, KNOB_NEW)
    nbk.sub(PKG_OLD, PKG_NEW)
