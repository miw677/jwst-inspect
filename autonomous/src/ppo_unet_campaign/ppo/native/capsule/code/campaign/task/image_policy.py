"""Image-feedback policy scaffold with exact zero-column geometry transfer.

The transferred actor is an initialization, not an image-task baseline. No
action masks, return substitution, or hidden outcome table is present.
"""
import torch
from torch import nn
from policy import Policy
from image_environment import IMAGE_OBSERVATION_VERSION

class ImagePolicy(nn.Module):
    def __init__(self,n_views,n_groups,hidden=64,feature_scale=True,
                 geometry_observation_version='full-jwst-geometric-state-v4-binary-signed',
                 observation_version=IMAGE_OBSERVATION_VERSION,view_identity_embedding=False):
        super().__init__()
        if observation_version!=IMAGE_OBSERVATION_VERSION:raise ValueError('Unknown image observation schema')
        if geometry_observation_version not in ('full-jwst-geometric-state-v2','full-jwst-geometric-state-v4-binary','full-jwst-geometric-state-v4-binary-signed'):
            raise ValueError('Unsupported geometry transfer schema')
        self.n_views=n_views;self.n_groups=n_groups;self.hidden=hidden;self.feature_scale=feature_scale
        self.geometry_observation_version=geometry_observation_version;self.observation_version=observation_version
        self.view_identity_embedding=bool(view_identity_embedding)
        self.global_dim=8*n_groups+22;self.view_dim=4*n_groups+15
        self.base=Policy(n_views,n_groups,hidden,feature_scale,geometry_observation_version)
        self.actor_image_views=nn.Linear(self.global_dim+self.view_dim,hidden,bias=False)
        self.actor_image_special=nn.Linear(self.global_dim,hidden,bias=False)
        self.critic_image=nn.Linear(self.global_dim+2*self.view_dim,hidden,bias=False)
        for layer in (self.actor_image_views,self.actor_image_special,self.critic_image):nn.init.zeros_(layer.weight)
        if self.view_identity_embedding:
            self.actor_view_identity=nn.Embedding(n_views,hidden)
            nn.init.zeros_(self.actor_view_identity.weight)

    def split(self,obs):
        return obs[:,:self.global_dim],obs[:,self.global_dim:].reshape(-1,self.n_views,self.view_dim)

    def geometry_observation(self,obs):
        """Recover exact old geometric inputs from the explicit image schema."""
        g=self.n_groups;x,v=self.split(obs);start=8*g
        glob=torch.cat([x[:,:4*g],x[:,start:start+5],x[:,start+6:start+7],x[:,start+8:start+10]],-1)
        views=torch.cat([v[:,:,:4+g],v[:,:,4+4*g:5+4*g]],-1)
        if self.base.binary_features:
            # Use explicit pre-cast booleans, not thresholds recomputed from
            # float32 fractions that can round across a completion boundary.
            geo_met=(x[:,3*g:4*g]>0).all(-1,keepdim=True)
            view_gain=v[:,:,5+4*g:6+4*g]>0
            current_gain=((v[:,:,4+4*g:5+4*g]>0)&view_gain).any(1)
            glob=torch.cat([glob,geo_met,current_gain],-1)
            views=torch.cat([views,view_gain],-1)
        return torch.cat([glob,views.flatten(1)],-1)

    def distribution(self,obs):
        image_global,image_views=self.split(obs)
        b=self.base;global_x,views=b.split(self.geometry_observation(obs));g=self.n_groups
        if self.feature_scale:
            global_x=global_x.clone();views=views.clone();deficit=global_x[:,2*g:3*g]
            views[:,:,4:4+g]=torch.log1p(1000*torch.minimum(views[:,:,4:4+g],deficit[:,None,:]).clamp_min(0))/5
            global_x[:,b.component_features+5]=torch.log1p(1000*global_x[:,b.component_features+5].clamp_min(0))/5
            global_x[:,2*g:3*g]=torch.log1p(1000*deficit.clamp_min(0))/5
        if b.binary_features:
            bits=global_x[:,b.base_global_dim:];view_bits=views[:,:,b.base_view_dim:]
            if b.signed_binary:bits=2*bits-1;view_bits=2*view_bits-1
            global_x=global_x[:,:b.base_global_dim];views=views[:,:,:b.base_view_dim]
        context=global_x[:,None,:].expand(-1,self.n_views,-1)
        view_input=torch.cat([context,views],-1);critic_input=torch.cat([global_x,views.mean(1),views.max(1).values],-1)
        view_hidden=b.actor_views[0](view_input);special_hidden=b.actor_special[0](global_x);critic_hidden=b.critic[0](critic_input)
        if b.binary_features:
            extra=torch.cat([bits[:,None,:].expand(-1,self.n_views,-1),view_bits],-1)
            view_hidden=view_hidden+b.actor_views_binary(extra);special_hidden=special_hidden+b.actor_special_binary(bits)
            critic_extra=torch.cat([bits,view_bits.mean(1),view_bits.max(1).values],-1)
            critic_hidden=critic_hidden+b.critic_binary(critic_extra)
        # Monotone scaling exposes tiny accepted deficits without selecting actions.
        ig=image_global.clone();iv=image_views.clone()
        if self.feature_scale:
            ad=ig[:,6*g:7*g].clone()
            ig[:,6*g:7*g]=torch.log1p(1000*ad.clamp_min(0))/5
            ig[:,8*g+7]=torch.log1p(1000*ig[:,8*g+7].clamp_min(0))/5
            for begin in (4+g,4+2*g):
                iv[:,:,begin:begin+g]=torch.log1p(1000*torch.minimum(iv[:,:,begin:begin+g],ad[:,None,:]).clamp_min(0))/5
        image_input=torch.cat([ig[:,None,:].expand(-1,self.n_views,-1),iv],-1)
        view_pre_activation=view_hidden+self.actor_image_views(image_input)
        if self.view_identity_embedding:
            view_pre_activation=view_pre_activation+self.actor_view_identity.weight[None,:,:]
        view_logits=b.actor_views[1:](view_pre_activation).squeeze(-1)
        special=b.actor_special[1:](special_hidden+self.actor_image_special(ig))
        value=b.critic[1:](critic_hidden+self.critic_image(torch.cat([ig,iv.mean(1),iv.max(1).values],-1))).squeeze(-1)
        return torch.distributions.Categorical(logits=torch.cat([view_logits,special],-1)),value

    def actor_parameters(self):
        return self.base.actor_parameters()+list(self.actor_image_views.parameters())+list(self.actor_image_special.parameters())+(list(self.actor_view_identity.parameters()) if self.view_identity_embedding else [])
    def critic_parameters(self):return self.base.critic_parameters()+list(self.critic_image.parameters())
    def architecture(self):return dict(n_views=self.n_views,n_groups=self.n_groups,hidden=self.hidden,feature_scale=self.feature_scale,
                                      geometry_observation_version=self.geometry_observation_version,observation_version=self.observation_version,
                                      view_identity_embedding=self.view_identity_embedding)

def load_policy(path,device='cpu'):
    saved=torch.load(path,map_location=device,weights_only=False)
    if saved.get('observation_version')!=IMAGE_OBSERVATION_VERSION:raise ValueError('Image checkpoint observation mismatch')
    if not saved.get('image_config_sha256'):raise ValueError('Missing frozen image configuration binding')
    net=ImagePolicy(**saved['architecture']).to(device);net.load_state_dict(saved['model']);net.eval();return net
