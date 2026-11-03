"""Versioned partial quality-history ablation, applied only to observations.

True geometric/accepted ledgers, completion and physical state are untouched.
This is not total feedback removal. It does not rewrite or mask any action.
"""
import numpy as np

ABLATION_VERSION='jwst-partial-quality-history-v1'
SUPPORTED_OBSERVATION_VERSION='full-jwst-measured-image-state-v3'

def partial_quality_history(observation,n_views=192,n_groups=4,observation_version=SUPPORTED_OBSERVATION_VERSION):
    """Accept one observation or a batch; return a same-dtype independent copy."""
    if observation_version!=SUPPORTED_OBSERVATION_VERSION:raise ValueError('Unsupported ablation observation schema')
    if not isinstance(n_views,int) or not isinstance(n_groups,int) or n_views<1 or n_groups<1:raise ValueError('Invalid observation dimensions')
    obs=np.asarray(observation);g=n_groups;global_dim=8*g+22;view_dim=4*g+15
    if obs.ndim not in (1,2) or obs.shape[-1]!=global_dim+n_views*view_dim or not np.issubdtype(obs.dtype,np.floating) or not np.isfinite(obs).all():
        raise ValueError('Expected finite floating v3 observation or batch')
    result=obs.copy();batch=result.reshape(-1,result.shape[-1]);glob=batch[:,:global_dim];views=batch[:,global_dim:].reshape(-1,n_views,view_dim)
    global_history=8*g+12;view_history=4*g+7
    # Preserve observed/attempt/age; hide local measured outcomes and the
    # evidence-derived no-new-evidence counter to prevent outcome leakage.
    glob[:,global_history+3:global_history+8]=0.
    views[:,:,view_history+3:view_history+8]=0.
    potential=views[:,:,4+g:4+2*g];prior=views[:,:,4+3*g:4+4*g]
    expected=potential*prior;views[:,:,4+2*g:4+3*g]=expected
    accepted_deficit=glob[:,6*g:7*g]
    remaining=np.minimum(expected,accepted_deficit[:,None,:]).sum(-1)
    views[:,:,4*g+6]=(remaining>1e-9).astype(obs.dtype)
    current=views[:,:,4*g+4]
    if not np.isin(current,[0.,1.]).all() or np.any(current.sum(-1)>1):raise ValueError('Malformed current-view indicators')
    current_expected=(remaining*current).sum(-1)
    glob[:,8*g+7]=current_expected
    glob[:,8*g+11]=(glob[:,8*g+6]+current_expected>1e-9).astype(obs.dtype)
    return result
