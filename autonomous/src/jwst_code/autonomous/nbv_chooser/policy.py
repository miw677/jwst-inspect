"""Candidate-scoring actor-critic with saved input normalization.

The actor scores each eligible candidate from its features and the decision context (one shared network over the
candidates, a masked softmax over the scores), so the Scripted choice, a linear score, is inside the family and a
cloned start can reproduce it. The critic reads the context and pooled candidate features.
"""
from __future__ import annotations

import torch
from torch import nn

from autonomous.nbv_chooser.features import CANDIDATE_FEATURES, CONTEXT_FEATURES

POLICY_VERSION = "nbv-chooser-policy-v1"


class RunningNorm(nn.Module):
    """Running mean/variance (parallel update); a buffer, so it is saved with the model state."""

    def __init__(self, size, clip=8.0):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(1e-4))
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1])
        if not len(x):
            return
        mean, var, count = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta, total = mean - self.mean, self.count + count
        self.mean += delta * count / total
        self.var = (self.var * self.count + var * count + delta ** 2 * self.count * count / total) / total
        self.count = total

    def forward(self, x):
        return ((x - self.mean) / (self.var + 1e-8).sqrt()).clamp(-self.clip, self.clip)


def _mlp(inputs, hidden):
    layers, size = [], inputs
    for width in hidden:
        layers += [nn.Linear(size, width), nn.Tanh()]
        size = width
    return nn.Sequential(*layers, nn.Linear(size, 1))


class ChooserPolicy(nn.Module):
    def __init__(self, hidden=(64, 64)):
        super().__init__()
        f, g = len(CANDIDATE_FEATURES), len(CONTEXT_FEATURES)
        self.config = {"version": POLICY_VERSION, "hidden": list(hidden), "candidate_features": list(CANDIDATE_FEATURES),
                       "context_features": list(CONTEXT_FEATURES)}
        self.candidate_norm, self.context_norm = RunningNorm(f), RunningNorm(g)
        self.actor = _mlp(f + g, hidden)
        self.critic = _mlp(g + 2 * f, hidden)

    def update_normalization(self, candidate, context, mask):
        self.candidate_norm.update(candidate[mask])
        self.context_norm.update(context)

    def forward(self, candidate, context, mask):
        """Masked logits (D, C) and values (D,)."""
        c, g = self.candidate_norm(candidate), self.context_norm(context)
        logits = self.actor(torch.cat([c, g[:, None, :].expand(-1, c.shape[1], -1)], 2)).squeeze(2)
        logits = logits.masked_fill(~mask, -1e9)
        weight = mask.float()[..., None]
        pooled_mean = (c * weight).sum(1) / weight.sum(1).clamp_min(1.0)
        pooled_max = c.masked_fill(~mask[..., None], -1e9).max(1).values
        value = self.critic(torch.cat([g, pooled_mean, pooled_max], 1)).squeeze(1)
        return logits, value

    @torch.no_grad()
    def act(self, candidate, context, mask, *, deterministic, generator=None):
        logits, value = self(candidate, context, mask)
        if deterministic:
            action = logits.argmax(1)
        else:
            probs = torch.softmax(logits, 1)
            action = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        logp = torch.log_softmax(logits, 1).gather(1, action[:, None]).squeeze(1)
        return action, logp, value
