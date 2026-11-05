# %% [markdown]
# ## 1.3 Abort Retreat Evidence
# Retain the native command and full trajectory from normal reset. Native navigation inputs establish a mechanism diagnostic, not camera-policy or continuous collision-safety acceptance.

# %%
# Bind actual commands and retained physics telemetry to the executed notebook.
RETREAT = load_json(NATIVE/'result.json')
if RETREAT['schema'] != 'g2_native_abort_retreat_v1' or RETREAT['failure'] is not None or RETREAT['trajectory_sha256'] != digest(NATIVE/'trajectory.csv'):
    raise ValueError('Native abort retreat evidence failed or changed')
AUDIT = load_json(NATIVE/'retreat-audit.json')
if AUDIT['trajectory_sha256'] != RETREAT['trajectory_sha256']:
    raise ValueError('Abort audit trajectory binding changed')
install(OUTPUT/'retreat-proof.json', {'native_sha256':digest(NATIVE/'result.json'),'trajectory_sha256':digest(NATIVE/'trajectory.csv'),'configuration_sha256':digest(NATIVE/'configuration.json'),'job_id':os.environ['SLURM_JOB_ID'],'audit_sha256':digest(NATIVE/'retreat-audit.json'),'mechanism_validated':AUDIT['mechanism_validated'],'flight_acceptance':False})
print(f'Native abort retreat result={RETREAT} audit={AUDIT}',flush=True)
