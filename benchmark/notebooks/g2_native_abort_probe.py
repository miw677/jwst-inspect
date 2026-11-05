# %% [markdown]
# ## 1.8 Native Parameters & Abort Requests
# #### 1.8.1 Diagnostic Evidence
# Read the actual rigid-body properties and public abort-request responses. An approach-phase rejection is a negative test; it does not establish a successful retreat, settled clearance or abort completion.

# %%
# Bind native parameter and command receipts to the complete retained probe.
BODY_PARAMETERS = load_json(NATIVE/'parameter-audit/body-parameters.json')
ABORT_RESPONSES = {role:load_json(NATIVE/role/'abort-diagnostic/abort-requests.json') for role in SUMMARY['native_execution']['roles']}
if any(not row['requests'] for row in ABORT_RESPONSES.values()):
    raise ValueError('Abort diagnostic did not record its actual command response')
install(OUTPUT/'abort-diagnostic.json',{'schema':'g2_native_abort_probe_v1','body_parameters':BODY_PARAMETERS,'roles':ABORT_RESPONSES,'native_sha256':digest(NATIVE/'result.json'),'parameters_sha256':digest(NATIVE/'parameter-audit/body-parameters.json'),'request_sha256':{role:digest(NATIVE/role/'abort-diagnostic/abort-requests.json') for role in ABORT_RESPONSES},'abort_completion_validated':False,'scientific_acceptance':False})
print(f'Native body parameters={BODY_PARAMETERS} abort_responses={ABORT_RESPONSES} abort_completion_validated={False}',flush=True)
