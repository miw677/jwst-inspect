"""The viewpoint policy: one shared network scores every candidate from the global observation and that candidate's
own features (so it works for any number of candidates in any order), and a value head reads the global observation
with the pooled candidate embeddings. Logits of masked candidates are -inf, so the policy can only choose a
reachable, unvisited viewpoint.
"""
from __future__ import annotations

import torch
from torch import nn

from autonomous.viewpoint_policy.env import CANDIDATE_SIZE, GLOBAL_SIZE

CHECKPOINT_SCHEMA = "jwst-viewpoint-policy-v1"


class SetPolicy(nn.Module):
    def __init__(self, hidden: int = 128, global_size: int = GLOBAL_SIZE, candidate_size: int = CANDIDATE_SIZE):
        super().__init__()
        self.hidden, self.global_size, self.candidate_size = hidden, global_size, candidate_size
        self.encoder = nn.Sequential(nn.Linear(global_size + candidate_size, hidden), nn.Tanh(),
                                     nn.Linear(hidden, hidden), nn.Tanh())
        self.logit = nn.Linear(hidden, 1)
        self.value = nn.Sequential(nn.Linear(global_size + 2 * hidden, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, glob: torch.Tensor, cand: torch.Tensor, mask: torch.Tensor):
        """(masked logits (N, K), value (N,))."""
        k = cand.shape[1]
        embedded = self.encoder(torch.cat([glob[:, None, :].expand(-1, k, -1), cand], -1))      # (N, K, H)
        logits = self.logit(embedded).squeeze(-1).masked_fill(~mask, float("-inf"))
        weights = mask.float()[:, :, None]
        mean = (embedded * weights).sum(1) / weights.sum(1).clamp_min(1.0)
        peak = embedded.masked_fill(~mask[:, :, None], -1.0).max(1).values
        value = self.value(torch.cat([glob, mean, peak], -1)).squeeze(-1)
        return logits, value

    def act(self, glob, cand, mask, *, greedy: bool = True, generator=None) -> torch.Tensor:
        """Actions for every row; rows with nothing to choose return 0 (the environment ignores finished rows)."""
        with torch.no_grad():
            logits, _ = self(glob, cand, mask)
            safe = torch.where(mask.any(1, keepdim=True), logits, torch.zeros_like(logits))
            if greedy:
                return safe.argmax(1)
            return torch.distributions.Categorical(logits=safe).sample() if generator is None else \
                torch.multinomial(torch.softmax(safe, 1), 1, generator=generator).squeeze(1)

    def checkpoint(self, **provenance) -> dict:
        return {"schema": CHECKPOINT_SCHEMA, "hidden": self.hidden, "global_size": self.global_size,
                "candidate_size": self.candidate_size, "state_dict": self.state_dict(), "provenance": provenance}

    @classmethod
    def from_checkpoint(cls, blob: dict) -> "SetPolicy":
        if blob.get("schema") != CHECKPOINT_SCHEMA:
            raise ValueError(f"Not a {CHECKPOINT_SCHEMA} checkpoint")
        net = cls(blob["hidden"], blob["global_size"], blob["candidate_size"])
        net.load_state_dict(blob["state_dict"])
        return net
