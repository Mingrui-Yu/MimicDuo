"""Legacy SuperMimic Encoder-Decoder Actor for Baseline Checkpoint Evaluation (`eval_bones_unified.py`).

Provides the exact ELU encoder-decoder architecture and JAX dict loader required to evaluate
archived NablaMimic / SuperMimic checkpoints under the unified evaluator.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from mimicduo.data.motion import G1_NU, GOAL_ANC_DIM, GOAL_REF_DIM, HIST_DIM

ACTOR_HIDDEN: tuple[int, ...] = (2048, 1024, 512, 256)
ACTOR_LATENT: int = 32


def _make_elu_mlp(sizes: Sequence[int], out_scale: float = 1.0) -> nn.Sequential:
    layers: list[nn.Module] = []
    n_lin = len(sizes) - 1
    for i in range(n_lin):
        lin = nn.Linear(int(sizes[i]), int(sizes[i + 1]))
        gain = math.sqrt(2.0) * (out_scale if i == n_lin - 1 else 1.0)
        nn.init.orthogonal_(lin.weight, gain=gain)
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if i < n_lin - 1:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


def _mlp_linear_layers(seq: nn.Sequential) -> list[nn.Linear]:
    return [m for m in seq if isinstance(m, nn.Linear)]


class SuperMimicActor(nn.Module):
    """Exact SuperMimic encoder-decoder actor (--anchor-to-decoder)."""

    def __init__(
        self,
        hidden: Sequence[int] = ACTOR_HIDDEN,
        latent: int = ACTOR_LATENT,
        goal_ref_dim: int = GOAL_REF_DIM,
        hist_dim: int = HIST_DIM,
        anchor_dim: int = GOAL_ANC_DIM,
        action_dim: int = G1_NU,
    ):
        super().__init__()
        self.hidden = tuple(int(h) for h in hidden)
        self.latent = int(latent)
        self.goal_ref_dim = int(goal_ref_dim)
        self.hist_dim = int(hist_dim)
        self.anchor_dim = int(anchor_dim)
        self.action_dim = int(action_dim)

        self.enc = _make_elu_mlp([self.goal_ref_dim, *self.hidden, self.latent], out_scale=1.0)
        self.dec = _make_elu_mlp(
            [self.latent + self.hist_dim + self.anchor_dim, *self.hidden, self.action_dim],
            out_scale=0.01,
        )
        self._enc_fn = self.enc
        self._dec_fn = self.dec

    def compile_blocks(self, enabled: bool = True) -> None:
        if not enabled:
            self._enc_fn = self.enc
            self._dec_fn = self.dec
            return
        opts = {"triton.cudagraphs": False}
        self._enc_fn = torch.compile(self.enc, dynamic=False, options=opts)
        self._dec_fn = torch.compile(self.dec, dynamic=False, options=opts)

    def encode(self, goal_ref: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self._enc_fn(goal_ref))

    def decode(self, z: torch.Tensor, hist_flat: torch.Tensor, anchor6: torch.Tensor) -> torch.Tensor:
        return self._dec_fn(torch.cat([z, hist_flat, anchor6], dim=-1))

    def forward(self, hist_flat: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        z = self.encode(goal[..., : self.goal_ref_dim])
        return self.decode(z, hist_flat, goal[..., self.goal_ref_dim :])

    @torch.no_grad()
    def from_jax_dict_(self, d: dict[str, Any]) -> None:
        """Load weights in-place from an official NablaMimic JAX checkpoint dict."""
        enc_layers = _mlp_linear_layers(self.enc)
        dec_layers = _mlp_linear_layers(self.dec)
        assert len(d["enc"]) == len(enc_layers), f"enc depth mismatch: {len(d['enc'])} vs {len(enc_layers)}"
        assert len(d["dec"]) == len(dec_layers), f"dec depth mismatch: {len(d['dec'])} vs {len(dec_layers)}"
        for lin, (w_np, b_np) in zip(enc_layers, d["enc"]):
            lin.weight.copy_(torch.as_tensor(np.asarray(w_np, dtype=np.float32).T, device=lin.weight.device))
            lin.bias.copy_(torch.as_tensor(np.asarray(b_np, dtype=np.float32), device=lin.bias.device))
        for lin, (w_np, b_np) in zip(dec_layers, d["dec"]):
            lin.weight.copy_(torch.as_tensor(np.asarray(w_np, dtype=np.float32).T, device=lin.weight.device))
            lin.bias.copy_(torch.as_tensor(np.asarray(b_np, dtype=np.float32), device=lin.bias.device))
