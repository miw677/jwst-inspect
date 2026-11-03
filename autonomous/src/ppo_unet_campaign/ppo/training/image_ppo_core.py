"""Existing finite-horizon GAE/clipped PPO, adapted only for full critic parameter API.
Source: continuation/task/train.py::ppo_update. No action substitution.
"""
import torch

def ppo_update(net,actor_optimizer,critic_optimizer,rollout,cfg):
    x=rollout['observations'].flatten(0,1);a=rollout['proposed_actions'].flatten();old=rollout['old_logprobs'].flatten();values=rollout['values']
    with torch.no_grad():
        d,v=net.distribution(x)
        torch.testing.assert_close(d.log_prob(a),old,rtol=1e-5,atol=2e-6)
        torch.testing.assert_close(v,values.flatten(),rtol=1e-5,atol=2e-6)
    # Mission budgets end a finite-horizon objective, so they have zero
    # bootstrap. Collector horizon itself preserves continuing episodes.
    done=rollout['terminated']|rollout['truncated'];adv=torch.zeros_like(values);running=torch.zeros_like(values[0])
    for t in reversed(range(len(values))):
        alive=(~done[t]).float()
        delta=rollout['rewards'][t]+cfg['gamma']*alive*rollout['next_values'][t]-values[t]
        running=delta+cfg['gamma']*cfg['gae_lambda']*alive*running;adv[t]=running
    targets=(adv+values).flatten();adv=adv.flatten();adv=(adv-adv.mean())/adv.std(unbiased=False).clamp_min(1e-8)
    initial=torch.cat([p.detach().flatten().clone() for p in net.actor_parameters()]);logs=[];stop=False
    for epoch in range(cfg['epochs']):
        for ids in torch.randperm(len(x)).split(cfg['minibatch_size']):
            d,v=net.distribution(x[ids]);logp=d.log_prob(a[ids]);ratio=(logp-old[ids]).exp()
            actor_loss=-torch.minimum(ratio*adv[ids],ratio.clamp(1-cfg['clip'],1+cfg['clip'])*adv[ids]).mean()-cfg['entropy']*d.entropy().mean()
            critic_loss=.5*(v-targets[ids]).square().mean()
            actor_optimizer.zero_grad();actor_loss.backward();anorm=torch.nn.utils.clip_grad_norm_(net.actor_parameters(),cfg['grad_norm']);actor_optimizer.step()
            critic_optimizer.zero_grad();critic_loss.backward();cnorm=torch.nn.utils.clip_grad_norm_(net.critic_parameters(),cfg['grad_norm']);critic_optimizer.step()
            with torch.no_grad():
                updated=net.distribution(x[ids])[0].log_prob(a[ids]);lr=updated-old[ids];kl=((lr.exp()-1)-lr).mean()
            if not all(torch.isfinite(v) for v in [actor_loss,critic_loss,anorm,cnorm,kl]):raise RuntimeError('Nonfinite PPO update')
            logs.append({'actor_loss':float(actor_loss.detach()),'critic_loss':float(critic_loss.detach()),'approx_kl':float(kl),'entropy':float(d.entropy().mean().detach())})
            if float(kl)>cfg['target_kl']:stop=True;break
        if stop:break
    final=torch.cat([p.detach().flatten() for p in net.actor_parameters()])
    return {'fresh_samples':len(x),'optimizer_steps':len(logs),'actor_parameter_l2_delta':float(torch.linalg.norm(final-initial)),
            'behavior_logprobs_verified':True,'early_kl_stop':stop,'optimization':logs}


