
# %% [markdown]
# ## 1.9 Readback Boundary
# #### 1.9.1 Captured Frame & Restoration
# Verify that the real capture callback disables sensor rendering until file completion and restores the previous update state. Preserve frame identifiers to detect queued rendering after the boundary.

# %%
# Check every paired capture without assuming application updates equal rendered frames.
BOUNDARY_ROOT = Path(os.environ['G2_READBACK_BOUNDARY_OUTPUT'])
BOUNDARY_ROWS = [load_json(p) for p in sorted(BOUNDARY_ROOT.glob('capture_*.json'))]
if len(BOUNDARY_ROWS) != len(TRACE_ROWS) or not all(r['complete'] and r['updates_restored'] for r in BOUNDARY_ROWS):
    raise ValueError('Readback boundary omitted completed captures or viewport restoration')
FRAME_HELD = all(r['captured_frame'] is not None and r['completion_frame']==r['captured_frame'] for r in BOUNDARY_ROWS)
install(BOUNDARY_ROOT/'summary.json', {'capture_sides':len(BOUNDARY_ROWS),'frame_held':FRAME_HELD,'renderer_determinism_established':False,'production_enabled':False,'sources':{p.name:digest(p) for p in BOUNDARY_ROOT.glob('capture_*.json')}})
print(f'Readback boundary captures={len(BOUNDARY_ROWS)} frame_held={FRAME_HELD} output={BOUNDARY_ROOT}',flush=True)
