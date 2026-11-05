# %% [markdown]
# ## 1.3 Free Decay Evidence
# Retain every actual native step from the separate zero-input physics experiment. Do not count it as paired capture, abort completion or a flight dataset.

# %%
# Bind complete native decay measurements to the executed proof.
DECAY = load_json(NATIVE/'result.json')
if DECAY['schema'] != 'g2_native_free_decay_v1' or len(DECAY['records']) != DECAY['steps']+1:
    raise ValueError('Native decay evidence is incomplete')
install(OUTPUT/'decay-proof.json', {'native_sha256':digest(NATIVE/'result.json'),'body_parameters_sha256':digest(NATIVE/'body-parameters.json'),'job_id':os.environ['SLURM_JOB_ID'],'experiment':'zero-input native decay','flight_acceptance':False})
print(f'Native free decay result={DECAY}',flush=True)
