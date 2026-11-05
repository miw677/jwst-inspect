
# %% [markdown]
# ## 1.8 Renderer Wait Evidence
# #### 1.8.1 Actual Capture Updates
# Retain the actual update counts for viewport readiness and asynchronous PNG readback. Compare full-fidelity captures without changing settings or claiming renderer determinism from a single diagnostic.

# %%
# Verify every native paired capture has complete renderer diagnostics.
TRACE_ROOT = Path(os.environ['G2_RENDER_TRACE_OUTPUT'])
TRACE_ROWS = [load_json(p) for p in sorted(TRACE_ROOT.glob('capture_*.json'))]
EXPECTED = sum(row['captures'] for row in SUMMARY['native_execution']['roles'].values())
MODES = {row['renderer_mode'] for row in TRACE_ROWS}
if len(MODES) != 2 or len(TRACE_ROWS) != EXPECTED*len(MODES) or not all(row['complete'] for row in TRACE_ROWS):
    raise ValueError('Render tracing omitted native paired captures')
TRACE_COUNTS = {mode:{key:sorted({row[key]['updates'] for row in TRACE_ROWS if row['renderer_mode']==mode}) for key in ('wait_for_viewport_frames_steps','_write_viewport_png_steps','total')} for mode in MODES}
install(TRACE_ROOT/'summary.json', {'capture_sides':len(TRACE_ROWS),'counts':TRACE_COUNTS,'torch_seeds':sorted({row['torch_seed'] for row in TRACE_ROWS}),'settings_modified':False,'renderer_determinism_established':False,'sources':{p.name:digest(p) for p in TRACE_ROOT.glob('capture_*.json')}})
display(TRACE_COUNTS)
print(f'Render trace verified sides={len(TRACE_ROWS)} evidence={TRACE_ROOT} deterministic={False}',flush=True)
