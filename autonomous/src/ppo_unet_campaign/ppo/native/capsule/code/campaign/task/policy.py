"""Categorical learned actor and disjoint value network for expanded views."""
import torch
from torch import nn


class Policy(nn.Module):
    def __init__(self,n_views,n_groups,hidden=64,feature_scale=False,observation_version='full-jwst-geometric-state-v1'):
        super().__init__();self.n_views=n_views;self.n_groups=n_groups;self.hidden=hidden;self.feature_scale=feature_scale
        self.observation_version=observation_version
        self.binary_features=observation_version in ('full-jwst-geometric-state-v4-binary','full-jwst-geometric-state-v4-binary-signed')
        self.signed_binary=observation_version=='full-jwst-geometric-state-v4-binary-signed'
        self.component_features=(4 if observation_version in ('full-jwst-geometric-state-v2','full-jwst-geometric-state-v3','full-jwst-geometric-state-v4-binary','full-jwst-geometric-state-v4-binary-signed') else 3)*n_groups
        self.base_global_dim=self.component_features+8+int(observation_version=='full-jwst-geometric-state-v3');self.base_view_dim=n_groups+5
        self.global_dim=self.base_global_dim+2*int(self.binary_features);self.view_dim=self.base_view_dim+int(self.binary_features)
        self.actor_views=nn.Sequential(nn.Linear(self.base_global_dim+self.base_view_dim,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,1))
        self.actor_special=nn.Sequential(nn.Linear(self.base_global_dim,hidden),nn.Tanh(),nn.Linear(hidden,2))
        # No shared actor/critic trunk or embeddings: value gradients cannot
        # directly change the policy's logits.
        self.critic=nn.Sequential(nn.Linear(self.base_global_dim+2*self.base_view_dim,hidden),nn.Tanh(),nn.Linear(hidden,hidden),nn.Tanh(),nn.Linear(hidden,1))
        if self.binary_features:
            # Extra input columns are evaluated separately to preserve the
            # original matrix-product order exactly at zero initialization.
            self.actor_views_binary=nn.Linear(3,hidden,bias=False)
            self.actor_special_binary=nn.Linear(2,hidden,bias=False)
            self.critic_binary=nn.Linear(4,hidden,bias=False)
            for layer in (self.actor_views_binary,self.actor_special_binary,self.critic_binary):nn.init.zeros_(layer.weight)

    def split(self,obs):
        return obs[...,:self.global_dim],obs[...,self.global_dim:].reshape(-1,self.n_views,self.view_dim)

    def distribution(self,obs):
        global_x,views=self.split(obs)
        if self.feature_scale:
            # Geometry-derived gain is often 0.001 near completion. A smooth
            # monotone scale keeps it observable to the network; no actions
            # are masked or selected by this feature transform.
            global_x=global_x.clone();views=views.clone()
            deficit=global_x[:,2*self.n_groups:3*self.n_groups]
            views[:,:,4:4+self.n_groups]=torch.log1p(1000*torch.minimum(views[:,:,4:4+self.n_groups],deficit[:,None,:]).clamp_min(0))/5
            global_x[:,self.component_features+5]=torch.log1p(1000*global_x[:,self.component_features+5].clamp_min(0))/5
            global_x[:,2*self.n_groups:3*self.n_groups]=torch.log1p(1000*deficit.clamp_min(0))/5
        if self.binary_features:
            bits=global_x[:,self.base_global_dim:];view_bits=views[:,:,self.base_view_dim:]
            if self.signed_binary:bits=2*bits-1;view_bits=2*view_bits-1
            global_x=global_x[:,:self.base_global_dim];views=views[:,:,:self.base_view_dim]
        context=global_x[:,None,:].expand(-1,self.n_views,-1)
        view_input=torch.cat([context,views],-1);critic_input=torch.cat([global_x,views.mean(1),views.max(1).values],-1)
        if self.binary_features:
            extra=torch.cat([bits[:,None,:].expand(-1,self.n_views,-1),view_bits],-1)
            view_logits=self.actor_views[1:](self.actor_views[0](view_input)+self.actor_views_binary(extra)).squeeze(-1)
            special=self.actor_special[1:](self.actor_special[0](global_x)+self.actor_special_binary(bits))
            critic_extra=torch.cat([bits,view_bits.mean(1),view_bits.max(1).values],-1)
            value=self.critic[1:](self.critic[0](critic_input)+self.critic_binary(critic_extra)).squeeze(-1)
        else:
            view_logits=self.actor_views(view_input).squeeze(-1);special=self.actor_special(global_x)
            value=self.critic(critic_input).squeeze(-1)
        logits=torch.cat([view_logits,special],-1)
        return torch.distributions.Categorical(logits=logits),value

    def actor_parameters(self):
        parameters=list(self.actor_views.parameters())+list(self.actor_special.parameters())
        if self.binary_features:parameters+=list(self.actor_views_binary.parameters())+list(self.actor_special_binary.parameters())
        return parameters

    def critic_parameters(self):
        parameters=list(self.critic.parameters())
        if self.binary_features:parameters+=list(self.critic_binary.parameters())
        return parameters

    def architecture(self):return {'n_views':self.n_views,'n_groups':self.n_groups,'hidden':self.hidden,'feature_scale':self.feature_scale,'observation_version':self.observation_version}


def load_policy(path,device='cpu'):
    checkpoint=torch.load(path,map_location=device,weights_only=False)
    net=Policy(**checkpoint['architecture']).to(device);net.load_state_dict(checkpoint['model']);net.eval()
    return net
