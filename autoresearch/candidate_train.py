"""
autoresearch/candidate_train.py
===============================
Unified Track 4 & Track 5 training harness for Option A (`CleanSignals`),
Option B (`HybridEntity`), and Option C (`EntityTransformer`).

Supports:
  - Sharp BC warmup (`ShadowPriceBidder` or Portfolio blend `ARM + ShadowPriceBidder`)
  - Parallel Pure-NumPy rollout workers (`ProcessPoolExecutor`) against procedural
    + standard + league self-play opponents
  - Configurable AutoResearch training levers (unspent-purse terminal penalty,
    procedural opponent fraction, surplus-conditioned pass-gate bias, tape temperature,
    KL anchor strength)
  - Exact PyTorch -> pure-NumPy `.npz` export (`< 2.0 ms/lot` runtime inference)

NEVER imports or references `benchmarks/ood_blackboxes.py` (strict train/eval firewall).
"""

from __future__ import annotations

import argparse
import copy
import math
import random
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Bernoulli, Normal

from engine.auction import MIN_BID, build_state, resolve_lot, run_auction
from engine.entity_agent import (
    AutoResearchChampionBidder,
    AutoResearchChampionBidderParams,
    CleanSignalsBidder,
    CleanSignalsBidderParams,
    EntityTransformerBidder,
    EntityTransformerBidderParams,
    HybridEntityBidder,
    EntityTransformerBidder as _ETB,
    HybridEntityBidderParams,
    register_entity_strategies,
)
from engine.export import load_pool
from engine.features import MAX_OPPONENTS, OPP_FEATURE_DIM, get_schedule_index
from engine.intel import load_intel
from engine.pool import order_pool
from engine.pta_strategies import PTAManager, register_pta_strategies
from engine.representations import (
    ENTITY_D_FF,
    ENTITY_D_MODEL,
    ENTITY_LOT_DIM,
    ENTITY_N_HEADS,
    ENTITY_N_LAYERS,
    ENTITY_OPP_DIM,
    ENTITY_POOL_DIM,
    ENTITY_ROSTER_DIM,
    ENTITY_TAPE_DIM,
    OPTION_A_GLOBAL_DIM,
    POOL_TOKEN_COUNT,
    POOL_TOKEN_DIM,
    ROSTER_TOKEN_COUNT,
    TAPE_TOKEN_COUNT,
    TAPE_TOKEN_DIM,
    extract_option_a_obs,
    extract_option_b_obs,
    extract_option_c_obs,
    forward_option_a_numpy,
    forward_option_b_numpy,
    forward_option_c_numpy,
)
from engine.rl_agent import action_to_wtp, wtp_to_action
from engine.rl_env import _ELITE_OPPONENTS, _RLPlaceholderAgent, _RLPlaceholderParams
from engine.simulation import _wrap_marquee_pressure
from engine.stochastic import (
    perturb_pool_for_opponent,
    stochastic_season_scores,
    wrap_agent_private_pool,
)
from engine.strategies import STRATEGY_REGISTRY, instantiate

_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_LEAGUE_DIR = _ROOT / "models" / "league_tr4"
_WORKER_INITIALIZED = False


def _sample_procedural_opps_safe(
    n_opps: int, seed: int, pool: list[dict] | None = None
) -> list[Any]:
    """Use `engine.procedural_opponents.sample_procedural_opponents` when available."""
    try:
        from engine.procedural_opponents import sample_procedural_opponents

        return sample_procedural_opponents(seed, n_opps, pool=pool, belief_sigma=0.0)
    except ImportError:
        rng = random.Random(seed)
        non_rl = [
            nm
            for nm in STRATEGY_REGISTRY
            if nm
            not in (
                "RLBidder",
                "RLAttentionBidder",
                "CleanSignalsBidder",
                "HybridEntityBidder",
                "EntityTransformerBidder",
                "AutoResearchChampionBidder",
            )
        ]
        opps = [instantiate(rng.choice(non_rl), evolved=True) for _ in range(n_opps)]
        for i, o in enumerate(opps):
            o.name = f"ProcFallback_{i}_{o.name}"
        return opps


# ═══════════════════════════════════════════════════════════════════════════════
# PyTorch Actor-Critic Architectures (Options A, B, C)
# ═══════════════════════════════════════════════════════════════════════════════
def _torch_cross_attend(
    gx: torch.Tensor,
    sx: torch.Tensor,
    mask: torch.Tensor,
    enc: nn.Linear,
    q_proj: nn.Linear,
    emb_dim: int,
    temp: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    e = torch.tanh(enc(sx))  # (B, N, D)
    q = q_proj(gx).unsqueeze(-1)  # (B, D, 1)
    scores = torch.bmm(e, q).squeeze(-1) / (math.sqrt(float(emb_dim)) * max(1e-3, float(temp)))
    has_tok = mask.sum(dim=-1, keepdim=True) > 0.5
    masked_scores = scores.masked_fill(mask < 0.5, -1e9)
    w = torch.softmax(masked_scores, dim=-1) * mask
    w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    attn_ctx = torch.bmm(w.unsqueeze(1), e).squeeze(1)
    e_masked = e.masked_fill(mask.unsqueeze(-1) < 0.5, -1e9)
    max_pool = e_masked.max(dim=1).values
    attn_ctx = torch.where(has_tok, attn_ctx, torch.zeros_like(attn_ctx))
    max_pool = torch.where(has_tok, max_pool, torch.zeros_like(max_pool))
    return attn_ctx, max_pool


class OptionAActorCritic(nn.Module):
    """Option A (`CleanSignals`): de-leaked 80-dim globals + opponent attention."""

    def __init__(
        self,
        global_dim: int = OPTION_A_GLOBAL_DIM,
        opp_dim: int = OPP_FEATURE_DIM,
        emb_dim: int = 32,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.opp_enc = nn.Linear(opp_dim, emb_dim)
        self.query_proj = nn.Linear(global_dim, emb_dim)
        self.actor_trunk = nn.Sequential(
            nn.Linear(global_dim + 2 * emb_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.wtp_head = nn.Linear(hidden_dim, 1)
        self.bid_head = nn.Linear(hidden_dim, 1)

        self.critic_opp_enc = nn.Linear(opp_dim, emb_dim)
        self.critic_query_proj = nn.Linear(global_dim, emb_dim)
        self.critic_mlp = nn.Sequential(
            nn.Linear(global_dim + 2 * emb_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.log_std = nn.Parameter(torch.full((1,), -1.9))
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in (self.opp_enc, self.query_proj, self.critic_opp_enc, self.critic_query_proj):
            nn.init.orthogonal_(mod.weight, gain=1.0)
            nn.init.zeros_(mod.bias)
        for net in (self.actor_trunk, self.critic_mlp):
            for m in net:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.wtp_head.weight, gain=0.01)
        nn.init.zeros_(self.wtp_head.bias)
        nn.init.orthogonal_(self.bid_head.weight, gain=0.01)
        nn.init.zeros_(self.bid_head.bias)
        nn.init.orthogonal_(self.critic_mlp[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic_mlp[-1].bias)

    def actor_heads(
        self, obs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gx = obs["global_vec"]
        opp_ctx, opp_max = _torch_cross_attend(
            gx, obs["opp_mat"], obs["opp_mask"], self.opp_enc, self.query_proj, self.emb_dim
        )
        fused = torch.cat([gx, opp_ctx, opp_max], dim=-1)
        h = self.actor_trunk(fused)
        return self.bid_head(h).squeeze(-1), torch.tanh(self.wtp_head(h))

    def get_value(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        gx = obs["global_vec"]
        opp_ctx, opp_max = _torch_cross_attend(
            gx,
            obs["opp_mat"],
            obs["opp_mask"],
            self.critic_opp_enc,
            self.critic_query_proj,
            self.emb_dim,
        )
        fused = torch.cat([gx, opp_ctx, opp_max], dim=-1)
        return self.critic_mlp(fused).squeeze(-1)

    def get_action_and_value(
        self,
        obs: dict[str, torch.Tensor],
        bid_action: torch.Tensor | None = None,
        wtp_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logit_bid, mu = self.actor_heads(obs)
        std = torch.exp(self.log_std).clamp(0.04, 0.25).expand_as(mu)
        bid_dist = Bernoulli(logits=logit_bid)
        wtp_dist = Normal(mu.squeeze(-1), std.squeeze(-1))
        if bid_action is None:
            bid_action = bid_dist.sample()
        if wtp_action is None:
            wtp_action = wtp_dist.sample()
        bid_mask = (bid_action > 0.5).float()
        log_prob = bid_dist.log_prob(bid_action) + bid_mask * wtp_dist.log_prob(wtp_action)
        entropy = bid_dist.entropy() + bid_mask * wtp_dist.entropy()
        value = self.get_value(obs)
        return bid_action, wtp_action, log_prob, entropy, value


class OptionBActorCritic(nn.Module):
    """Option B (`HybridEntity`): multi-set cross-attention over Pool, Opponents, SalesTape."""

    def __init__(
        self,
        global_dim: int = OPTION_A_GLOBAL_DIM,
        pool_dim: int = POOL_TOKEN_DIM,
        opp_dim: int = OPP_FEATURE_DIM,
        tape_dim: int = TAPE_TOKEN_DIM,
        emb_dim: int = 32,
        hidden_dim: int = 128,
        tape_temp: float = 1.0,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.tape_temp = float(tape_temp)

        # Actor multi-set cross-attention
        self.pool_enc = nn.Linear(pool_dim, emb_dim)
        self.pool_q = nn.Linear(global_dim, emb_dim)
        self.opp_enc = nn.Linear(opp_dim, emb_dim)
        self.opp_q = nn.Linear(global_dim, emb_dim)
        self.tape_enc = nn.Linear(tape_dim, emb_dim)
        self.tape_q = nn.Linear(global_dim, emb_dim)

        fused_dim = global_dim + 6 * emb_dim  # 80 + 192 = 272
        self.actor_trunk = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
        )
        self.wtp_head = nn.Linear(hidden_dim, 1)
        self.bid_head = nn.Linear(hidden_dim, 1)

        # Critic
        self.c_pool_enc = nn.Linear(pool_dim, emb_dim)
        self.c_pool_q = nn.Linear(global_dim, emb_dim)
        self.c_opp_enc = nn.Linear(opp_dim, emb_dim)
        self.c_opp_q = nn.Linear(global_dim, emb_dim)
        self.c_tape_enc = nn.Linear(tape_dim, emb_dim)
        self.c_tape_q = nn.Linear(global_dim, emb_dim)
        self.critic_mlp = nn.Sequential(
            nn.Linear(fused_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
        self.log_std = nn.Parameter(torch.full((1,), -1.9))
        self._init_weights()

    def _init_weights(self) -> None:
        for mod in (
            self.pool_enc,
            self.pool_q,
            self.opp_enc,
            self.opp_q,
            self.tape_enc,
            self.tape_q,
            self.c_pool_enc,
            self.c_pool_q,
            self.c_opp_enc,
            self.c_opp_q,
            self.c_tape_enc,
            self.c_tape_q,
        ):
            nn.init.orthogonal_(mod.weight, gain=1.0)
            nn.init.zeros_(mod.bias)
        for net in (self.actor_trunk, self.critic_mlp):
            for m in net:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.wtp_head.weight, gain=0.01)
        nn.init.zeros_(self.wtp_head.bias)
        nn.init.orthogonal_(self.bid_head.weight, gain=0.01)
        nn.init.zeros_(self.bid_head.bias)
        nn.init.orthogonal_(self.critic_mlp[-1].weight, gain=1.0)
        nn.init.zeros_(self.critic_mlp[-1].bias)

    def actor_heads(
        self, obs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gx = obs["global_vec"]
        p_ctx, p_max = _torch_cross_attend(
            gx, obs["pool_mat"], obs["pool_mask"], self.pool_enc, self.pool_q, self.emb_dim
        )
        o_ctx, o_max = _torch_cross_attend(
            gx, obs["opp_mat"], obs["opp_mask"], self.opp_enc, self.opp_q, self.emb_dim
        )
        t_ctx, t_max = _torch_cross_attend(
            gx,
            obs["tape_mat"],
            obs["tape_mask"],
            self.tape_enc,
            self.tape_q,
            self.emb_dim,
            temp=self.tape_temp,
        )
        fused = torch.cat([gx, p_ctx, p_max, o_ctx, o_max, t_ctx, t_max], dim=-1)
        h = self.actor_trunk(fused)
        return self.bid_head(h).squeeze(-1), torch.tanh(self.wtp_head(h))

    def get_value(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        gx = obs["global_vec"]
        p_ctx, p_max = _torch_cross_attend(
            gx, obs["pool_mat"], obs["pool_mask"], self.c_pool_enc, self.c_pool_q, self.emb_dim
        )
        o_ctx, o_max = _torch_cross_attend(
            gx, obs["opp_mat"], obs["opp_mask"], self.c_opp_enc, self.c_opp_q, self.emb_dim
        )
        t_ctx, t_max = _torch_cross_attend(
            gx,
            obs["tape_mat"],
            obs["tape_mask"],
            self.c_tape_enc,
            self.c_tape_q,
            self.emb_dim,
            temp=self.tape_temp,
        )
        fused = torch.cat([gx, p_ctx, p_max, o_ctx, o_max, t_ctx, t_max], dim=-1)
        return self.critic_mlp(fused).squeeze(-1)

    def get_action_and_value(
        self,
        obs: dict[str, torch.Tensor],
        bid_action: torch.Tensor | None = None,
        wtp_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logit_bid, mu = self.actor_heads(obs)
        std = torch.exp(self.log_std).clamp(0.04, 0.25).expand_as(mu)
        bid_dist = Bernoulli(logits=logit_bid)
        wtp_dist = Normal(mu.squeeze(-1), std.squeeze(-1))
        if bid_action is None:
            bid_action = bid_dist.sample()
        if wtp_action is None:
            wtp_action = wtp_dist.sample()
        bid_mask = (bid_action > 0.5).float()
        log_prob = bid_dist.log_prob(bid_action) + bid_mask * wtp_dist.log_prob(wtp_action)
        entropy = bid_dist.entropy() + bid_mask * wtp_dist.entropy()
        value = self.get_value(obs)
        return bid_action, wtp_action, log_prob, entropy, value


class _EntityTransformerBlock(nn.Module):
    """Pre-LN Multi-Head Self-Attention + Tanh FFN block matching `forward_option_c_numpy`."""

    def __init__(self, d_model: int = ENTITY_D_MODEL, n_heads: int = ENTITY_N_HEADS, d_ff: int = ENTITY_D_FF):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)

    def forward(self, h: torch.Tensor, joint_mask: torch.Tensor) -> torch.Tensor:
        bsz, n_tok, _ = h.shape
        ln1 = self.ln1(h)
        qkv = self.qkv(ln1).view(bsz, n_tok, 3, self.n_heads, self.d_head)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # (B, H, N, Dh)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.d_head))
        key_mask = (joint_mask > 0.5).unsqueeze(1).unsqueeze(2)  # (B, 1, 1, N)
        scores = scores.masked_fill(~key_mask, -1e9)
        w = torch.softmax(scores, dim=-1)
        attn_out = torch.matmul(w, v).permute(0, 2, 1, 3).contiguous().view(bsz, n_tok, self.d_model)
        h = h + self.out_proj(attn_out)

        ln2 = self.ln2(h)
        ff = self.ff2(torch.tanh(self.ff1(ln2)))
        return h + ff


class _EntityBackbone(nn.Module):
    def __init__(
        self,
        d_model: int = ENTITY_D_MODEL,
        n_heads: int = ENTITY_N_HEADS,
        d_ff: int = ENTITY_D_FF,
        n_layers: int = ENTITY_N_LAYERS,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.in_lot = nn.Linear(ENTITY_LOT_DIM, d_model)
        self.in_ros = nn.Linear(ENTITY_ROSTER_DIM, d_model)
        self.in_pool = nn.Linear(ENTITY_POOL_DIM, d_model)
        self.in_opp = nn.Linear(ENTITY_OPP_DIM, d_model)
        self.in_tape = nn.Linear(ENTITY_TAPE_DIM, d_model)
        self.type_emb = nn.Parameter(torch.randn(5, d_model) * 0.02)
        self.layers = nn.ModuleList(
            [_EntityTransformerBlock(d_model, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.head_fc = nn.Linear(5 * d_model, 64)

    def forward(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        lot_x = obs["lot_vec"]
        ros_x, ros_m = obs["roster_mat"], obs["roster_mask"]
        pool_x, pool_m = obs["pool_mat"], obs["pool_mask"]
        opp_x, opp_m = obs["opp_mat"], obs["opp_mask"]
        tape_x, tape_m = obs["tape_mat"], obs["tape_mask"]

        bsz = lot_x.shape[0]
        t_lot = (self.in_lot(lot_x) + self.type_emb[0]).unsqueeze(1)
        t_ros = self.in_ros(ros_x) + self.type_emb[1]
        t_pool = self.in_pool(pool_x) + self.type_emb[2]
        t_opp = self.in_opp(opp_x) + self.type_emb[3]
        t_tape = self.in_tape(tape_x) + self.type_emb[4]

        h = torch.cat([t_lot, t_ros, t_pool, t_opp, t_tape], dim=1)
        lot_m = torch.ones((bsz, 1), device=lot_x.device, dtype=lot_x.dtype)
        joint_m = torch.cat([lot_m, ros_m, pool_m, opp_m, tape_m], dim=1)

        for block in self.layers:
            h = block(h, joint_m)
        h = self.ln_f(h)

        # Slice lengths: 1, 16, 16, 9, 12
        i1 = 1 + ROSTER_TOKEN_COUNT
        i2 = i1 + POOL_TOKEN_COUNT
        i3 = i2 + MAX_OPPONENTS
        i4 = i3 + TAPE_TOKEN_COUNT

        def _masked_mean(seg: torch.Tensor, mk: torch.Tensor) -> torch.Tensor:
            denom = mk.sum(dim=1, keepdim=True).clamp(min=1.0)
            return (seg * mk.unsqueeze(-1)).sum(dim=1) / denom

        h_lot = h[:, 0, :]
        h_ros = _masked_mean(h[:, 1:i1], ros_m)
        h_pool = _masked_mean(h[:, i1:i2], pool_m)
        h_opp = _masked_mean(h[:, i2:i3], opp_m)
        h_tape = _masked_mean(h[:, i3:i4], tape_m)

        rep = torch.cat([h_lot, h_ros, h_pool, h_opp, h_tape], dim=-1)
        return torch.tanh(self.head_fc(rep))


class OptionCActorCritic(nn.Module):
    """Option C (`EntityTransformer`): 2-layer Pre-LN Set Transformer (`d_model=48`)."""

    def __init__(
        self,
        d_model: int = ENTITY_D_MODEL,
        n_heads: int = ENTITY_N_HEADS,
        d_ff: int = ENTITY_D_FF,
        n_layers: int = ENTITY_N_LAYERS,
    ):
        super().__init__()
        self.actor_bb = _EntityBackbone(d_model, n_heads, d_ff, n_layers)
        self.wtp_head = nn.Linear(64, 1)
        self.bid_head = nn.Linear(64, 1)

        self.critic_bb = _EntityBackbone(d_model, n_heads, d_ff, n_layers)
        self.val_head = nn.Linear(64, 1)
        self.log_std = nn.Parameter(torch.full((1,), -1.9))

        nn.init.orthogonal_(self.wtp_head.weight, gain=0.01)
        nn.init.zeros_(self.wtp_head.bias)
        nn.init.orthogonal_(self.bid_head.weight, gain=0.01)
        nn.init.zeros_(self.bid_head.bias)
        nn.init.orthogonal_(self.val_head.weight, gain=1.0)
        nn.init.zeros_(self.val_head.bias)

    def actor_heads(
        self, obs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hid = self.actor_bb(obs)
        return self.bid_head(hid).squeeze(-1), torch.tanh(self.wtp_head(hid))

    def get_value(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.val_head(self.critic_bb(obs)).squeeze(-1)

    def get_action_and_value(
        self,
        obs: dict[str, torch.Tensor],
        bid_action: torch.Tensor | None = None,
        wtp_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logit_bid, mu = self.actor_heads(obs)
        std = torch.exp(self.log_std).clamp(0.04, 0.25).expand_as(mu)
        bid_dist = Bernoulli(logits=logit_bid)
        wtp_dist = Normal(mu.squeeze(-1), std.squeeze(-1))
        if bid_action is None:
            bid_action = bid_dist.sample()
        if wtp_action is None:
            wtp_action = wtp_dist.sample()
        bid_mask = (bid_action > 0.5).float()
        log_prob = bid_dist.log_prob(bid_action) + bid_mask * wtp_dist.log_prob(wtp_action)
        entropy = bid_dist.entropy() + bid_mask * wtp_dist.entropy()
        value = self.get_value(obs)
        return bid_action, wtp_action, log_prob, entropy, value


# ═══════════════════════════════════════════════════════════════════════════════
# Pure-NumPy Weight Export Helpers
# ═══════════════════════════════════════════════════════════════════════════════
def _np32(t: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy().astype(np.float32)
    return np.asarray(t, dtype=np.float32)


def build_option_a_weights(
    model: OptionAActorCritic,
    stats: dict[str, np.ndarray],
    *,
    obs_clip: float = 10.0,
    ablate_est_wtp: bool = True,
    surplus_gate_bias: float = 0.0,
) -> dict[str, np.ndarray]:
    trunk_linears = [m for m in model.actor_trunk if isinstance(m, nn.Linear)]
    payload: dict[str, np.ndarray] = {
        "arch_id": np.asarray([0.0], dtype=np.float32),
        "g_mean": _np32(stats["g_mean"]),
        "g_std": _np32(stats["g_std"]),
        "o_mean": _np32(stats["o_mean"]),
        "o_std": _np32(stats["o_std"]),
        "obs_clip": np.asarray([obs_clip], dtype=np.float32),
        "ablate_est_wtp": np.asarray([1.0 if ablate_est_wtp else 0.0], dtype=np.float32),
        "surplus_gate_bias": np.asarray([surplus_gate_bias], dtype=np.float32),
        "W_opp": _np32(model.opp_enc.weight),
        "b_opp": _np32(model.opp_enc.bias),
        "W_q": _np32(model.query_proj.weight),
        "b_q": _np32(model.query_proj.bias),
    }
    for idx, layer in enumerate(trunk_linears):
        payload[f"W{idx}"] = _np32(layer.weight)
        payload[f"b{idx}"] = _np32(layer.bias)
    out_idx = len(trunk_linears)
    payload[f"W{out_idx}"] = _np32(model.wtp_head.weight)
    payload[f"b{out_idx}"] = _np32(model.wtp_head.bias)
    payload["bid_head_w"] = _np32(model.bid_head.weight)
    payload["bid_head_b"] = _np32(model.bid_head.bias)
    return payload


def build_option_b_weights(
    model: OptionBActorCritic,
    stats: dict[str, np.ndarray],
    *,
    obs_clip: float = 10.0,
    ablate_est_wtp: bool = True,
    surplus_gate_bias: float = 0.0,
) -> dict[str, np.ndarray]:
    trunk_linears = [m for m in model.actor_trunk if isinstance(m, nn.Linear)]
    payload: dict[str, np.ndarray] = {
        "arch_id": np.asarray([1.0], dtype=np.float32),
        "g_mean": _np32(stats["g_mean"]),
        "g_std": _np32(stats["g_std"]),
        "p_mean": _np32(stats["p_mean"]),
        "p_std": _np32(stats["p_std"]),
        "o_mean": _np32(stats["o_mean"]),
        "o_std": _np32(stats["o_std"]),
        "t_mean": _np32(stats["t_mean"]),
        "t_std": _np32(stats["t_std"]),
        "obs_clip": np.asarray([obs_clip], dtype=np.float32),
        "ablate_est_wtp": np.asarray([1.0 if ablate_est_wtp else 0.0], dtype=np.float32),
        "tape_temp": np.asarray([model.tape_temp], dtype=np.float32),
        "surplus_gate_bias": np.asarray([surplus_gate_bias], dtype=np.float32),
        "W_pool": _np32(model.pool_enc.weight),
        "b_pool": _np32(model.pool_enc.bias),
        "W_q_pool": _np32(model.pool_q.weight),
        "b_q_pool": _np32(model.pool_q.bias),
        "W_opp": _np32(model.opp_enc.weight),
        "b_opp": _np32(model.opp_enc.bias),
        "W_q_opp": _np32(model.opp_q.weight),
        "b_q_opp": _np32(model.opp_q.bias),
        "W_tape": _np32(model.tape_enc.weight),
        "b_tape": _np32(model.tape_enc.bias),
        "W_q_tape": _np32(model.tape_q.weight),
        "b_q_tape": _np32(model.tape_q.bias),
    }
    for idx, layer in enumerate(trunk_linears):
        payload[f"W{idx}"] = _np32(layer.weight)
        payload[f"b{idx}"] = _np32(layer.bias)
    out_idx = len(trunk_linears)
    payload[f"W{out_idx}"] = _np32(model.wtp_head.weight)
    payload[f"b{out_idx}"] = _np32(model.wtp_head.bias)
    payload["bid_head_w"] = _np32(model.bid_head.weight)
    payload["bid_head_b"] = _np32(model.bid_head.bias)
    return payload


def build_option_c_weights(
    model: OptionCActorCritic,
    stats: dict[str, np.ndarray],
    *,
    obs_clip: float = 10.0,
    surplus_gate_bias: float = 0.0,
) -> dict[str, np.ndarray]:
    bb = model.actor_bb
    payload: dict[str, np.ndarray] = {
        "arch_id": np.asarray([2.0], dtype=np.float32),
        "d_model": np.asarray([bb.d_model], dtype=np.float32),
        "n_heads": np.asarray([bb.n_heads], dtype=np.float32),
        "n_layers": np.asarray([bb.n_layers], dtype=np.float32),
        "obs_clip": np.asarray([obs_clip], dtype=np.float32),
        "surplus_gate_bias": np.asarray([surplus_gate_bias], dtype=np.float32),
        "lot_mean": _np32(stats["lot_mean"]),
        "lot_std": _np32(stats["lot_std"]),
        "r_mean": _np32(stats["r_mean"]),
        "r_std": _np32(stats["r_std"]),
        "p_mean": _np32(stats["p_mean"]),
        "p_std": _np32(stats["p_std"]),
        "o_mean": _np32(stats["o_mean"]),
        "o_std": _np32(stats["o_std"]),
        "t_mean": _np32(stats["t_mean"]),
        "t_std": _np32(stats["t_std"]),
        "W_in_lot": _np32(bb.in_lot.weight),
        "b_in_lot": _np32(bb.in_lot.bias),
        "W_in_ros": _np32(bb.in_ros.weight),
        "b_in_ros": _np32(bb.in_ros.bias),
        "W_in_pool": _np32(bb.in_pool.weight),
        "b_in_pool": _np32(bb.in_pool.bias),
        "W_in_opp": _np32(bb.in_opp.weight),
        "b_in_opp": _np32(bb.in_opp.bias),
        "W_in_tape": _np32(bb.in_tape.weight),
        "b_in_tape": _np32(bb.in_tape.bias),
        "type_emb": _np32(bb.type_emb),
        "ln_f_g": _np32(bb.ln_f.weight),
        "ln_f_b": _np32(bb.ln_f.bias),
        "W_head": _np32(bb.head_fc.weight),
        "b_head": _np32(bb.head_fc.bias),
        "wtp_head_w": _np32(model.wtp_head.weight),
        "wtp_head_b": _np32(model.wtp_head.bias),
        "bid_head_w": _np32(model.bid_head.weight),
        "bid_head_b": _np32(model.bid_head.bias),
    }
    for idx, blk in enumerate(bb.layers):
        p = f"L{idx}_"
        payload[p + "ln1_g"] = _np32(blk.ln1.weight)
        payload[p + "ln1_b"] = _np32(blk.ln1.bias)
        payload[p + "W_qkv"] = _np32(blk.qkv.weight)
        payload[p + "b_qkv"] = _np32(blk.qkv.bias)
        payload[p + "W_out"] = _np32(blk.out_proj.weight)
        payload[p + "b_out"] = _np32(blk.out_proj.bias)
        payload[p + "ln2_g"] = _np32(blk.ln2.weight)
        payload[p + "ln2_b"] = _np32(blk.ln2.bias)
        payload[p + "W_ff1"] = _np32(blk.ff1.weight)
        payload[p + "b_ff1"] = _np32(blk.ff1.bias)
        payload[p + "W_ff2"] = _np32(blk.ff2.weight)
        payload[p + "b_ff2"] = _np32(blk.ff2.bias)
    return payload


def export_policy_npz(
    arch: str,
    model: nn.Module,
    stats: dict[str, np.ndarray],
    path: str | Path,
    *,
    obs_clip: float = 10.0,
    ablate_est_wtp: bool = True,
    surplus_gate_bias: float = 0.0,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if arch == "option_a":
        payload = build_option_a_weights(
            model,  # type: ignore[arg-type]
            stats,
            obs_clip=obs_clip,
            ablate_est_wtp=ablate_est_wtp,
            surplus_gate_bias=surplus_gate_bias,
        )
    elif arch == "option_b":
        payload = build_option_b_weights(
            model,  # type: ignore[arg-type]
            stats,
            obs_clip=obs_clip,
            ablate_est_wtp=ablate_est_wtp,
            surplus_gate_bias=surplus_gate_bias,
        )
    elif arch == "option_c":
        payload = build_option_c_weights(
            model,  # type: ignore[arg-type]
            stats,
            obs_clip=obs_clip,
            surplus_gate_bias=surplus_gate_bias,
        )
    else:
        raise ValueError(f"Unknown arch: {arch}")
    np.savez(out_path, **payload)
    return out_path


# ═══════════════════════════════════════════════════════════════════════════════
# Observation Extraction & Normalization Utilities
# ═══════════════════════════════════════════════════════════════════════════════
def extract_obs_for_arch(
    arch: str,
    agent: Any,
    player: dict,
    state: dict,
    market: Any,
    *,
    ablate_est_wtp: bool = True,
) -> dict[str, np.ndarray]:
    sched_idx = get_schedule_index()
    if arch == "option_a":
        gv, om, mk = extract_option_a_obs(
            agent, player, state, market, schedule_idx=sched_idx, ablate_est_wtp=ablate_est_wtp
        )
        return {"global_vec": gv, "opp_mat": om, "opp_mask": mk}
    if arch == "option_b":
        return extract_option_b_obs(
            agent, player, state, market, schedule_idx=sched_idx, ablate_est_wtp=ablate_est_wtp
        )
    if arch == "option_c":
        return extract_option_c_obs(agent, player, state, market, schedule_idx=sched_idx)
    raise ValueError(f"Unknown arch: {arch}")


def empty_obs_for_arch(arch: str) -> dict[str, np.ndarray]:
    if arch == "option_a":
        return {
            "global_vec": np.zeros((OPTION_A_GLOBAL_DIM,), dtype=np.float32),
            "opp_mat": np.zeros((MAX_OPPONENTS, OPP_FEATURE_DIM), dtype=np.float32),
            "opp_mask": np.zeros((MAX_OPPONENTS,), dtype=np.float32),
        }
    if arch == "option_b":
        return {
            "global_vec": np.zeros((OPTION_A_GLOBAL_DIM,), dtype=np.float32),
            "pool_mat": np.zeros((POOL_TOKEN_COUNT, POOL_TOKEN_DIM), dtype=np.float32),
            "pool_mask": np.zeros((POOL_TOKEN_COUNT,), dtype=np.float32),
            "opp_mat": np.zeros((MAX_OPPONENTS, OPP_FEATURE_DIM), dtype=np.float32),
            "opp_mask": np.zeros((MAX_OPPONENTS,), dtype=np.float32),
            "tape_mat": np.zeros((TAPE_TOKEN_COUNT, TAPE_TOKEN_DIM), dtype=np.float32),
            "tape_mask": np.zeros((TAPE_TOKEN_COUNT,), dtype=np.float32),
        }
    if arch == "option_c":
        return {
            "lot_vec": np.zeros((ENTITY_LOT_DIM,), dtype=np.float32),
            "roster_mat": np.zeros((ROSTER_TOKEN_COUNT, ENTITY_ROSTER_DIM), dtype=np.float32),
            "roster_mask": np.zeros((ROSTER_TOKEN_COUNT,), dtype=np.float32),
            "pool_mat": np.zeros((POOL_TOKEN_COUNT, ENTITY_POOL_DIM), dtype=np.float32),
            "pool_mask": np.zeros((POOL_TOKEN_COUNT,), dtype=np.float32),
            "opp_mat": np.zeros((MAX_OPPONENTS, ENTITY_OPP_DIM), dtype=np.float32),
            "opp_mask": np.zeros((MAX_OPPONENTS,), dtype=np.float32),
            "tape_mat": np.zeros((TAPE_TOKEN_COUNT, ENTITY_TAPE_DIM), dtype=np.float32),
            "tape_mask": np.zeros((TAPE_TOKEN_COUNT,), dtype=np.float32),
        }
    raise ValueError(f"Unknown arch: {arch}")


def normalize_obs_batch(
    arch: str,
    raw_batch: dict[str, np.ndarray],
    stats: dict[str, np.ndarray],
    clip_v: float = 10.0,
) -> dict[str, np.ndarray]:
    def _n(arr: np.ndarray, m: np.ndarray, s: np.ndarray) -> np.ndarray:
        return np.clip((arr - m) / (s + 1e-8), -clip_v, clip_v).astype(np.float32)

    if arch == "option_a":
        return {
            "global_vec": _n(raw_batch["global_vec"], stats["g_mean"], stats["g_std"]),
            "opp_mat": _n(raw_batch["opp_mat"], stats["o_mean"], stats["o_std"]),
            "opp_mask": raw_batch["opp_mask"].astype(np.float32),
        }
    if arch == "option_b":
        return {
            "global_vec": _n(raw_batch["global_vec"], stats["g_mean"], stats["g_std"]),
            "pool_mat": _n(raw_batch["pool_mat"], stats["p_mean"], stats["p_std"]),
            "pool_mask": raw_batch["pool_mask"].astype(np.float32),
            "opp_mat": _n(raw_batch["opp_mat"], stats["o_mean"], stats["o_std"]),
            "opp_mask": raw_batch["opp_mask"].astype(np.float32),
            "tape_mat": _n(raw_batch["tape_mat"], stats["t_mean"], stats["t_std"]),
            "tape_mask": raw_batch["tape_mask"].astype(np.float32),
        }
    if arch == "option_c":
        return {
            "lot_vec": _n(raw_batch["lot_vec"], stats["lot_mean"], stats["lot_std"]),
            "roster_mat": _n(raw_batch["roster_mat"], stats["r_mean"], stats["r_std"]),
            "roster_mask": raw_batch["roster_mask"].astype(np.float32),
            "pool_mat": _n(raw_batch["pool_mat"], stats["p_mean"], stats["p_std"]),
            "pool_mask": raw_batch["pool_mask"].astype(np.float32),
            "opp_mat": _n(raw_batch["opp_mat"], stats["o_mean"], stats["o_std"]),
            "opp_mask": raw_batch["opp_mask"].astype(np.float32),
            "tape_mat": _n(raw_batch["tape_mat"], stats["t_mean"], stats["t_std"]),
            "tape_mask": raw_batch["tape_mask"].astype(np.float32),
        }
    raise ValueError(f"Unknown arch: {arch}")


def compute_obs_stats(arch: str, raw_batch: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    def _masked_stats(mat: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        active = mat[mask > 0.5]
        dim = mat.shape[-1]
        if len(active) > 4:
            return active.mean(axis=0).astype(np.float32), np.maximum(
                active.std(axis=0), 0.05
            ).astype(np.float32)
        return np.zeros((dim,), dtype=np.float32), np.ones((dim,), dtype=np.float32)

    if arch == "option_a":
        om, os = _masked_stats(raw_batch["opp_mat"], raw_batch["opp_mask"])
        return {
            "g_mean": raw_batch["global_vec"].mean(axis=0).astype(np.float32),
            "g_std": np.maximum(raw_batch["global_vec"].std(axis=0), 0.05).astype(np.float32),
            "o_mean": om,
            "o_std": os,
        }
    if arch == "option_b":
        pm, ps = _masked_stats(raw_batch["pool_mat"], raw_batch["pool_mask"])
        om, os = _masked_stats(raw_batch["opp_mat"], raw_batch["opp_mask"])
        tm, ts = _masked_stats(raw_batch["tape_mat"], raw_batch["tape_mask"])
        return {
            "g_mean": raw_batch["global_vec"].mean(axis=0).astype(np.float32),
            "g_std": np.maximum(raw_batch["global_vec"].std(axis=0), 0.05).astype(np.float32),
            "p_mean": pm,
            "p_std": ps,
            "o_mean": om,
            "o_std": os,
            "t_mean": tm,
            "t_std": ts,
        }
    if arch == "option_c":
        rm, rs = _masked_stats(raw_batch["roster_mat"], raw_batch["roster_mask"])
        pm, ps = _masked_stats(raw_batch["pool_mat"], raw_batch["pool_mask"])
        om, os = _masked_stats(raw_batch["opp_mat"], raw_batch["opp_mask"])
        tm, ts = _masked_stats(raw_batch["tape_mat"], raw_batch["tape_mask"])
        return {
            "lot_mean": raw_batch["lot_vec"].mean(axis=0).astype(np.float32),
            "lot_std": np.maximum(raw_batch["lot_vec"].std(axis=0), 0.05).astype(np.float32),
            "r_mean": rm,
            "r_std": rs,
            "p_mean": pm,
            "p_std": ps,
            "o_mean": om,
            "o_std": os,
            "t_mean": tm,
            "t_std": ts,
        }
    raise ValueError(f"Unknown arch: {arch}")


def _forward_numpy(
    arch: str, raw_obs: dict[str, np.ndarray], weights: dict[str, np.ndarray]
) -> tuple[float, float]:
    if arch == "option_a":
        return forward_option_a_numpy(
            raw_obs["global_vec"], raw_obs["opp_mat"], raw_obs["opp_mask"], weights
        )
    if arch == "option_b":
        return forward_option_b_numpy(raw_obs, weights)
    if arch == "option_c":
        return forward_option_c_numpy(raw_obs, weights)
    raise ValueError(f"Unknown arch: {arch}")


# ═══════════════════════════════════════════════════════════════════════════════
# Procedural + League Auction Environment
# ═══════════════════════════════════════════════════════════════════════════════
class EntityAuctionEnv:
    """Multi-representation auction environment with procedural opponent sampling."""

    def __init__(
        self,
        pool: list[dict],
        *,
        arch: str = "option_a",
        league_paths: list[str] | None = None,
        proj_noise_std: float = 0.03,
        fixed_opponents: list[str] | None = None,
        procedural_frac: float = 0.45,
        unspent_penalty: float = 0.0,
        ablate_est_wtp: bool = True,
        belief_sigma_range: tuple[float, float] = (0.0, 0.25),
        stochastic_seasons: int = 16,
    ):
        self.base_pool = [p.copy() for p in pool]
        self.arch = arch
        self.league_paths = list(league_paths or [])
        self.proj_noise_std = proj_noise_std
        self.fixed_opponents = fixed_opponents
        self.procedural_frac = float(procedural_frac)
        self.unspent_penalty = float(unspent_penalty)
        self.ablate_est_wtp = ablate_est_wtp
        self.belief_sigma_range = belief_sigma_range
        self.stochastic_seasons = stochastic_seasons
        self.non_rl_pool = [
            nm
            for nm in STRATEGY_REGISTRY
            if nm
            not in (
                "RLBidder",
                "RLAttentionBidder",
                "CleanSignalsBidder",
                "HybridEntityBidder",
                "EntityTransformerBidder",
                "AutoResearchChampionBidder",
            )
        ]

        self._rl_agent = _RLPlaceholderAgent(name="CandidateRL", params=_RLPlaceholderParams())
        self._opp_agents: list[Any] = []
        self._agents: list[Any] = []
        self._current_lots: list[dict] = []
        self._lot_pool: list[dict] = []
        self._unsold: list[dict] = []
        self._rnd: int = 1
        self._idx: int = 0
        self._bought: int = 0
        self._global_lot_idx: int = 0
        self._fire_sales: int = 0
        self._pending_player: Optional[dict] = None
        self._pending_state: Optional[dict] = None

    def _sample_opponents(self) -> list[Any]:
        if self.fixed_opponents is not None:
            return [instantiate(nm, evolved=True) for nm in self.fixed_opponents]

        fs = random.randint(6, 10)
        n_opps = fs - 1
        r = random.random()

        if r < self.procedural_frac:
            opps = _sample_procedural_opps_safe(n_opps=n_opps, seed=random.getrandbits(64))
            # Mix in 1 league snapshot or elite anchor 40% of the time so agent doesn't drift
            if self.league_paths and n_opps >= 2 and random.random() < 0.35:
                snap = random.choice(self.league_paths)
                opps[0] = AutoResearchChampionBidder(
                    name="League_0",
                    params=AutoResearchChampionBidderParams(),
                    policy_path=snap,
                )
            elif n_opps >= 3 and random.random() < 0.35:
                opps[0] = instantiate("AdaptiveRecoveryManager", evolved=True)
            return opps

        if r < self.procedural_frac + 0.30 * (1.0 - self.procedural_frac) + 0.15:
            # Elite / Tough table
            opps = [
                instantiate("AdaptiveRecoveryManager", evolved=True),
                instantiate("ShadowPriceBidder", evolved=True),
            ]
            cand_pool = [
                nm
                for nm in _ELITE_OPPONENTS
                if nm not in ("AdaptiveRecoveryManager", "ShadowPriceBidder")
            ]
            random.shuffle(cand_pool)
            for k in range(max(1, n_opps - 2)):
                if self.league_paths and k == 0 and random.random() < 0.45:
                    snap = random.choice(self.league_paths)
                    opps.append(
                        AutoResearchChampionBidder(
                            name=f"League_{k}",
                            params=AutoResearchChampionBidderParams(),
                            policy_path=snap,
                        )
                    )
                else:
                    opps.append(instantiate(cand_pool[k % len(cand_pool)], evolved=True))
            return opps[:n_opps]

        # Variable mixed standard table
        chosen = random.sample(self.non_rl_pool, min(n_opps, len(self.non_rl_pool)))
        opps = [instantiate(nm, evolved=True) for nm in chosen]
        if random.random() < 0.55:
            mp = random.uniform(1.05, 1.50)
            for opp in opps:
                if not isinstance(opp, PTAManager):
                    _wrap_marquee_pressure(opp, mp)
        return opps

    def _build_episode_pool(self) -> list[dict]:
        ep_pool = [p.copy() for p in self.base_pool]
        if self.proj_noise_std > 0.0:
            for p in ep_pool:
                mult = max(0.75, min(1.25, random.gauss(1.0, self.proj_noise_std)))
                p["projected_points"] = max(10.0, p["projected_points"] * mult)
                p["vorp"] = max(0.0, p.get("vorp", 0.0) * mult)
        return ep_pool

    def _advance_until_decision(self) -> Optional[dict[str, np.ndarray]]:
        while True:
            if self._idx >= len(self._current_lots):
                if (
                    self._bought > 0
                    and any(a.mandatory > 0 for a in self._agents)
                    and self._unsold
                ):
                    random.shuffle(self._unsold)
                    self._lot_pool.extend(self._unsold)
                    self._unsold = []
                    self._rnd += 1
                    self._current_lots = list(self._lot_pool)
                    self._lot_pool = []
                    self._idx = 0
                    self._bought = 0
                    if not self._current_lots:
                        return None
                    continue
                return None

            player = self._current_lots[self._idx]
            self._global_lot_idx += 1
            remaining = self._current_lots[self._idx :] + self._unsold + self._lot_pool
            state = build_state(
                self._agents, remaining, lot_idx=self._global_lot_idx, rnd=self._rnd
            )
            floor = player.get("base_price", MIN_BID)

            if self._rl_agent.slots > 0 and self._rl_agent.max_bid >= floor:
                self._pending_player = player
                self._pending_state = state
                return extract_obs_for_arch(
                    self.arch,
                    self._rl_agent,
                    player,
                    state,
                    self._rl_agent._market,
                    ablate_est_wtp=self.ablate_est_wtp,
                )

            sold, returned_players, _ = resolve_lot(
                player, self._agents, state, self._rnd, verbose=False
            )
            if sold:
                self._bought += 1
                self._lot_pool.extend(returned_players)
            else:
                self._unsold.append(player)
            self._idx += 1

    def reset(self, *, seed: Optional[int] = None) -> dict[str, np.ndarray]:
        if seed is not None:
            random.seed(seed)
        self._rl_agent = _RLPlaceholderAgent(name="CandidateRL", params=_RLPlaceholderParams())
        self._opp_agents = self._sample_opponents()
        self._agents = [self._rl_agent] + self._opp_agents
        for a in self._agents:
            a.reset()

        ep_pool = self._build_episode_pool()
        if self.fixed_opponents is None:
            b_lo, b_hi = self.belief_sigma_range
            b_sig = random.uniform(b_lo, b_hi) if random.random() < 0.85 else 0.0
            t_sig = random.uniform(0.0, 0.12)
            r_sig = random.uniform(0.0, 0.09)
            if b_sig > 0.0 or t_sig > 0.0 or r_sig > 0.0:
                for opp in self._opp_agents:
                    priv_pool = perturb_pool_for_opponent(
                        ep_pool,
                        rng=random.getrandbits(64),
                        belief_sigma=b_sig,
                        team_affinity_sigma=t_sig,
                        role_affinity_sigma=r_sig,
                    )
                    wrap_agent_private_pool(opp, priv_pool)

        self._current_lots = order_pool(ep_pool)
        self._lot_pool = []
        self._unsold = []
        self._rnd = 1
        self._idx = 0
        self._bought = 0
        self._global_lot_idx = 0
        self._fire_sales = 0
        self._pending_player = None
        self._pending_state = None

        obs = self._advance_until_decision()
        return obs if obs is not None else empty_obs_for_arch(self.arch)

    def step(
        self, action_val: float, bid_flag: int | None = None
    ) -> tuple[dict[str, np.ndarray], float, bool, dict[str, Any]]:
        assert self._pending_player is not None and self._pending_state is not None
        rl_wtp = action_to_wtp(
            action_val, self._rl_agent, self._pending_player, bid_flag=bid_flag
        )

        sold, returned_players, fire_sale_names = resolve_lot(
            self._pending_player,
            self._agents,
            self._pending_state,
            self._rnd,
            verbose=False,
            wtp_overrides={self._rl_agent.name: rl_wtp},
        )
        if sold:
            self._bought += 1
            self._lot_pool.extend(returned_players)
        else:
            self._unsold.append(self._pending_player)
        self._idx += 1
        self._pending_player = None
        self._pending_state = None

        reward = 0.0
        if self._rl_agent.name in fire_sale_names:
            reward -= 0.5
            self._fire_sales += 1

        next_obs = self._advance_until_decision()
        if next_obs is not None:
            return next_obs, float(reward), False, {}

        if self.stochastic_seasons > 0:
            st_res = stochastic_season_scores(
                self._agents,
                n_seasons=self.stochastic_seasons,
                seed=random.getrandbits(64),
            )
            my_score = st_res["expected_scores"][self._rl_agent.name]
            opp_scores = [st_res["expected_scores"][a.name] for a in self._opp_agents]
            won = float(st_res["win_shares"][self._rl_agent.name])
        else:
            my_score = self._rl_agent.season_score()
            opp_scores = [a.season_score() for a in self._opp_agents]
            best_opp_det = max(opp_scores) if opp_scores else my_score
            won = 1.0 if my_score >= best_opp_det else 0.0

        best_opp = max(opp_scores) if opp_scores else my_score
        mean_opp = sum(opp_scores) / len(opp_scores) if opp_scores else my_score
        rank_frac = (
            sum(1 for s in opp_scores if my_score > s) / len(opp_scores)
            if opp_scores
            else 1.0
        )
        margin_best = max(-2.0, min(2.0, (my_score - best_opp) / 3500.0))
        margin_mean = max(-2.0, min(2.0, (my_score - mean_opp) / 3500.0))
        roster_pen = 1.0 * max(0, self._rl_agent.min_roster - len(self._rl_agent.roster))
        unspent_pen = 0.0
        if self.unspent_penalty > 0.0:
            excess_cash = max(0.0, float(self._rl_agent.purse) - 3.5)
            unspent_pen = self.unspent_penalty * (excess_cash / 120.0)

        reward += (
            1.8 * won
            + 0.7 * rank_frac
            + 0.7 * margin_best
            + 0.3 * margin_mean
            - roster_pen
            - unspent_pen
        )
        info = {
            "won": bool(won >= 0.5),
            "win_share": float(won),
            "my_score": my_score,
            "best_opp_score": best_opp,
            "purse_remaining": self._rl_agent.purse,
            "roster_size": len(self._rl_agent.roster),
            "fire_sales": self._fire_sales,
        }
        return empty_obs_for_arch(self.arch), float(reward), True, info


# ═══════════════════════════════════════════════════════════════════════════════
# BC Data Collection & Parallel PPO Rollout Worker
# ═══════════════════════════════════════════════════════════════════════════════
def collect_bc_dataset(
    pool: list[dict],
    *,
    arch: str,
    episodes: int = 80,
    seed: int = 42,
    teacher_mode: str = "portfolio",
    procedural_frac: float = 0.45,
    ablate_est_wtp: bool = True,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """
    Collect BC `(obs_dict, bid_target, wtp_target)` from either `ShadowPriceBidder`
    or a Portfolio Teacher blending `AdaptiveRecoveryManager` + `ShadowPriceBidder`.
    """
    rng = random.Random(seed)
    opp_choices = [
        nm
        for nm in STRATEGY_REGISTRY
        if nm
        not in (
            "RLBidder",
            "RLAttentionBidder",
            "CleanSignalsBidder",
            "HybridEntityBidder",
            "EntityTransformerBidder",
            "AutoResearchChampionBidder",
        )
    ]

    obs_lists: dict[str, list[np.ndarray]] = {k: [] for k in empty_obs_for_arch(arch)}
    b_list: list[float] = []
    a_list: list[float] = []

    for ep in range(episodes):
        if teacher_mode == "portfolio":
            teacher_name = "AdaptiveRecoveryManager" if (ep % 2 == 0) else "ShadowPriceBidder"
        elif teacher_mode == "arm":
            teacher_name = "AdaptiveRecoveryManager"
        else:
            teacher_name = "ShadowPriceBidder"

        teacher = instantiate(teacher_name, evolved=True)
        orig_wtp = teacher.willingness_to_pay

        def _rec_wtp(self_agent, player: dict, state: dict, rnd: int) -> float:
            raw_wtp = orig_wtp(player, state, rnd)
            base_price = float(player.get("base_price", 0.5))
            if self_agent.slots > 0 and self_agent.max_bid >= base_price:
                obs = extract_obs_for_arch(
                    arch,
                    self_agent,
                    player,
                    state,
                    self_agent._market,
                    ablate_est_wtp=ablate_est_wtp,
                )
                eff_wtp = self_agent._apply_team_premium(raw_wtp, player)
                bid_target = 1.0 if eff_wtp >= base_price else 0.0
                for k, v in obs.items():
                    obs_lists[k].append(v)
                b_list.append(bid_target)
                a_list.append(wtp_to_action(eff_wtp, self_agent) if bid_target > 0.5 else 0.0)
            return raw_wtp

        teacher.willingness_to_pay = types.MethodType(_rec_wtp, teacher)

        fs = rng.randint(6, 10)
        n_opps = fs - 1
        if rng.random() < procedural_frac:
            opps = _sample_procedural_opps_safe(n_opps=n_opps, seed=rng.getrandbits(64))
        elif ep % 3 == 0:
            opps = [
                instantiate(nm, evolved=True)
                for nm in (
                    "AdaptiveRecoveryManager",
                    "DynamicMaximizer",
                    "PositionalArbitrageur",
                    "FieldAwareAdaptor",
                    "VampireMaximizer",
                )
            ]
            if teacher_name == "AdaptiveRecoveryManager":
                opps[0] = instantiate("ShadowPriceBidder", evolved=True)
        else:
            chosen = rng.sample([nm for nm in opp_choices if nm != teacher_name], min(n_opps, len(opp_choices) - 1))
            opps = [instantiate(nm, evolved=True) for nm in chosen]
            if rng.random() < 0.55:
                mp = rng.uniform(1.05, 1.50)
                for opp in opps:
                    if not isinstance(opp, PTAManager):
                        _wrap_marquee_pressure(opp, mp)

        ep_pool = [p.copy() for p in pool]
        if ep % 3 == 1:
            b_sig = rng.uniform(0.08, 0.25)
            for opp in opps:
                priv_pool = perturb_pool_for_opponent(
                    ep_pool,
                    rng=rng.getrandbits(64),
                    belief_sigma=b_sig,
                    team_affinity_sigma=0.08,
                    role_affinity_sigma=0.06,
                )
                wrap_agent_private_pool(opp, priv_pool)

        run_auction(ep_pool, [teacher] + opps, verbose=False)

    raw_batch = {k: np.asarray(v, dtype=np.float32) for k, v in obs_lists.items()}
    return (
        raw_batch,
        np.asarray(b_list, dtype=np.float32),
        np.asarray(a_list, dtype=np.float32).reshape(-1, 1),
    )


def _collect_entity_rollout(task_args: tuple) -> dict[str, Any]:
    """Pure-NumPy worker rollout collector (zero torch inside workers)."""
    global _WORKER_INITIALIZED
    if not _WORKER_INITIALIZED:
        register_pta_strategies()
        register_entity_strategies()
        load_intel()
        _WORKER_INITIALIZED = True

    (
        arch,
        pool,
        weights,
        stats,
        std_val,
        n_steps,
        league_paths,
        seed,
        procedural_frac,
        unspent_penalty,
        ablate_est_wtp,
    ) = task_args
    random.seed(seed)
    rng = np.random.default_rng(seed)
    clip_v = float(weights["obs_clip"].item()) if "obs_clip" in weights else 10.0

    env = EntityAuctionEnv(
        pool,
        arch=arch,
        league_paths=league_paths,
        proj_noise_std=0.02,
        procedural_frac=procedural_frac,
        unspent_penalty=unspent_penalty,
        ablate_est_wtp=ablate_est_wtp,
        belief_sigma_range=(0.0, 0.25),
        stochastic_seasons=16,
    )
    obs = env.reset()

    buf = {
        k: np.zeros((n_steps,) + v.shape, dtype=np.float32)
        for k, v in empty_obs_for_arch(arch).items()
    }
    b_bids = np.zeros((n_steps,), dtype=np.float32)
    b_acts = np.zeros((n_steps,), dtype=np.float32)
    b_rew = np.zeros((n_steps,), dtype=np.float32)
    b_done = np.zeros((n_steps,), dtype=np.float32)

    ep_wins: list[float] = []
    ep_rewards: list[float] = []
    ep_utils: list[float] = []
    cur_rew = 0.0

    for step in range(n_steps):
        normed = normalize_obs_batch(arch, obs, stats, clip_v=clip_v)
        for k, v in normed.items():
            buf[k][step] = v

        logit_bid, mu = _forward_numpy(arch, obs, weights)
        if "surplus_gate_bias" in weights:
            coef = float(weights["surplus_gate_bias"].item())
            if coef != 0.0:
                sp = env._rl_agent.total_purse / max(1, env._rl_agent.max_roster)
                logit_bid += coef * max(0.0, (env._rl_agent.cash_per_slot / max(0.5, sp)) - 1.0)
        clamped = max(-20.0, min(20.0, logit_bid))
        bid_prob = 1.0 / (1.0 + math.exp(-clamped))
        bid_act = 1 if rng.random() < bid_prob else 0
        act_raw = float(mu + rng.normal(0.0, std_val))
        act_clipped = max(-1.0, min(1.0, act_raw))

        next_obs, rew, done, info = env.step(act_clipped, bid_flag=bid_act)
        b_bids[step] = float(bid_act)
        b_acts[step] = act_raw
        b_rew[step] = rew
        b_done[step] = 1.0 if done else 0.0
        cur_rew += rew

        if done:
            ep_wins.append(float(info.get("win_share", 1.0 if info.get("won") else 0.0)))
            ep_rewards.append(cur_rew)
            ep_utils.append(1.0 - float(info.get("purse_remaining", 0.0)) / 120.0)
            cur_rew = 0.0
            obs = env.reset()
        else:
            obs = next_obs

    last_normed = normalize_obs_batch(arch, obs, stats, clip_v=clip_v)
    return {
        "obs": buf,
        "bids": b_bids,
        "acts": b_acts,
        "rew": b_rew,
        "done": b_done,
        "last_obs": last_normed,
        "ep_wins": ep_wins,
        "ep_rewards": ep_rewards,
        "ep_utils": ep_utils,
    }


def _to_torch_obs(obs_np: dict[str, np.ndarray], idx: np.ndarray | None = None, unsqueeze: bool = False) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in obs_np.items():
        arr = v[idx] if idx is not None else v
        t = torch.from_numpy(arr)
        if unsqueeze:
            t = t.unsqueeze(0)
        out[k] = t
    return out


def _build_model(arch: str, tape_temp: float = 1.0) -> nn.Module:
    if arch == "option_a":
        return OptionAActorCritic()
    if arch == "option_b":
        return OptionBActorCritic(tape_temp=tape_temp)
    if arch == "option_c":
        return OptionCActorCritic()
    raise ValueError(f"Unknown arch: {arch}")


def evaluate_candidate_quick(
    arch: str,
    model: nn.Module,
    pool: list[dict],
    stats: dict[str, np.ndarray],
    *,
    n_episodes: int = 24,
    seed: int = 2500,
    elite_only: bool = False,
    procedural_only: bool = False,
    ablate_est_wtp: bool = True,
) -> dict[str, float]:
    fixed_opps = (
        [
            "AdaptiveRecoveryManager",
            "ShadowPriceBidder",
            "DynamicMaximizer",
            "PositionalArbitrageur",
            "FieldAwareAdaptor",
        ]
        if elite_only
        else None
    )
    env = EntityAuctionEnv(
        pool,
        arch=arch,
        proj_noise_std=0.0,
        fixed_opponents=fixed_opps,
        procedural_frac=1.0 if procedural_only else 0.35,
        ablate_est_wtp=ablate_est_wtp,
        stochastic_seasons=0,
    )
    wins = 0
    scores: list[float] = []
    purses: list[float] = []

    model.eval()
    with torch.no_grad():
        for i in range(n_episodes):
            obs = env.reset(seed=seed + i)
            done = False
            info: dict = {}
            while not done:
                normed = normalize_obs_batch(arch, obs, stats)
                t_obs = _to_torch_obs(normed, unsqueeze=True)
                logit_bid, mu_wtp = model.actor_heads(t_obs)  # type: ignore[operator]
                bid_flag = 1 if float(logit_bid.item()) >= 0.0 else 0
                obs, _, done, info = env.step(float(mu_wtp.item()), bid_flag=bid_flag)
            wins += int(info.get("won", False))
            scores.append(float(info.get("my_score", 0.0)))
            purses.append(float(info.get("purse_remaining", 0.0)))
    model.train()

    return {
        "win_rate": wins / max(1, n_episodes),
        "avg_score": float(np.mean(scores)),
        "avg_budget_util": float(1.0 - np.mean(purses) / 120.0),
    }


def train_candidate(
    pool: list[dict],
    *,
    arch: str = "option_b",
    out_npz: str | Path = _ROOT / "models" / "option_b_hybrid.npz",
    bc_episodes: int = 80,
    bc_epochs: int = 18,
    ppo_updates: int = 40,
    steps_per_worker: int = 512,
    workers: int = 4,
    critic_warmup_updates: int = 4,
    kl_coef: float = 0.004,
    teacher_mode: str = "portfolio",
    procedural_frac: float = 0.45,
    unspent_penalty: float = 0.0,
    surplus_gate_bias: float = 0.0,
    tape_temp: float = 1.0,
    eval_every: int = 10,
    val_episodes: int = 24,
    seed: int = 42,
    ablate_est_wtp: bool = True,
    league_dir: str | Path = _DEFAULT_LEAGUE_DIR,
) -> dict[str, Any]:
    """Train one candidate architecture via BC + Parallel Procedural PPO and export `.npz`."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    t_start = time.perf_counter()
    print(
        f"[{arch}] Collecting BC ({bc_episodes} eps, teacher={teacher_mode}, proc={procedural_frac:.2f}) …",
        flush=True,
    )
    raw_bc, b_raw, a_raw = collect_bc_dataset(
        pool,
        arch=arch,
        episodes=bc_episodes,
        seed=seed,
        teacher_mode=teacher_mode,
        procedural_frac=procedural_frac,
        ablate_est_wtp=ablate_est_wtp,
    )
    stats = compute_obs_stats(arch, raw_bc)
    norm_bc = normalize_obs_batch(arch, raw_bc, stats)
    n_bc = len(b_raw)
    print(
        f"  Collected {n_bc} BC steps (bid_rate={float(b_raw.mean())*100:.1f}%) in {time.perf_counter()-t_start:.1f}s",
        flush=True,
    )

    model = _build_model(arch, tape_temp=tape_temp)
    if arch in ("option_a", "option_b"):
        actor_params = [
            p
            for n, p in model.named_parameters()
            if not n.startswith(("critic_", "c_", "log_std"))
        ]
        critic_params = [
            p for n, p in model.named_parameters() if n.startswith(("critic_", "c_"))
        ]
    else:
        actor_params = (
            list(model.actor_bb.parameters())
            + list(model.wtp_head.parameters())
            + list(model.bid_head.parameters())
        )
        critic_params = list(model.critic_bb.parameters()) + list(model.val_head.parameters())

    bc_opt = torch.optim.AdamW(actor_params, lr=1e-3, weight_decay=1e-4)
    bc_batch = 256
    for ep in range(bc_epochs):
        perm = np.random.permutation(n_bc)
        bce_l, wtp_l = [], []
        for start in range(0, n_bc, bc_batch):
            idx = perm[start : start + bc_batch]
            t_obs = _to_torch_obs(norm_bc, idx)
            logit_bid, pred_wtp = model.actor_heads(t_obs)  # type: ignore[operator]
            tb = torch.from_numpy(b_raw[idx])
            ta = torch.from_numpy(a_raw[idx])
            bce = nn.functional.binary_cross_entropy_with_logits(logit_bid, tb)
            pos = tb > 0.5
            wtp_loss = (
                nn.functional.smooth_l1_loss(pred_wtp[pos], ta[pos], beta=0.1)
                if pos.any()
                else torch.zeros((), dtype=torch.float32)
            )
            loss = bce + wtp_loss
            bc_opt.zero_grad()
            loss.backward()
            bc_opt.step()
            bce_l.append(float(bce.item()))
            wtp_l.append(float(wtp_loss.item()))
        if (ep + 1) % 6 == 0 or ep == bc_epochs - 1:
            print(
                f"  BC {ep+1:>2}/{bc_epochs}  bce={np.mean(bce_l):.4f}  huber={np.mean(wtp_l):.4f}",
                flush=True,
            )

    val_proc0 = evaluate_candidate_quick(
        arch, model, pool, stats, n_episodes=val_episodes, seed=2500, procedural_only=True, ablate_est_wtp=ablate_est_wtp
    )
    val_el0 = evaluate_candidate_quick(
        arch, model, pool, stats, n_episodes=val_episodes, seed=3500, elite_only=True, ablate_est_wtp=ablate_est_wtp
    )
    print(
        f"[BC Eval] proc_wr={val_proc0['win_rate']*100:.1f}% (util={val_proc0['avg_budget_util']*100:.1f}%) | "
        f"elite_wr={val_el0['win_rate']*100:.1f}% (util={val_el0['avg_budget_util']*100:.1f}%)",
        flush=True,
    )

    def _sel_metric(vp: dict[str, float], ve: dict[str, float]) -> float:
        return 0.55 * vp["win_rate"] + 0.45 * ve["win_rate"] + 0.05 * (vp["avg_budget_util"] + ve["avg_budget_util"])

    best_score = _sel_metric(val_proc0, val_el0)
    export_policy_npz(
        arch,
        model,
        stats,
        out_npz,
        ablate_est_wtp=ablate_est_wtp,
        surplus_gate_bias=surplus_gate_bias,
    )

    league_dir_p = Path(league_dir) / arch
    league_dir_p.mkdir(parents=True, exist_ok=True)
    snap0 = league_dir_p / "snap_0.npz"
    export_policy_npz(
        arch, model, stats, snap0, ablate_est_wtp=ablate_est_wtp, surplus_gate_bias=surplus_gate_bias
    )
    league_paths = [str(snap0)]

    # Frozen BC anchor for KL regularization
    bc_anchor = copy.deepcopy(model).eval()
    for p in bc_anchor.parameters():
        p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        [
            {"params": actor_params + [model.log_std], "lr": 1.1e-4},  # type: ignore[attr-defined]
            {"params": critic_params, "lr": 3.5e-4},
        ],
        eps=1e-5,
    )

    gamma = 0.995
    gae_lambda = 0.95
    clip_eps = 0.18
    vf_coef = 0.5
    ent_coef = 0.003
    ppo_epochs = 4
    minibatch_size = 256
    total_batch = workers * steps_per_worker

    if ppo_updates > 0:
        with ProcessPoolExecutor(max_workers=workers) as executor:
            for update in range(1, ppo_updates + 1):
                is_warmup = update <= critic_warmup_updates
                if is_warmup:
                    optimizer.param_groups[0]["lr"] = 0.0
                    optimizer.param_groups[1]["lr"] = 3.5e-4
                else:
                    post = max(1, ppo_updates - critic_warmup_updates)
                    frac = 1.0 - (update - critic_warmup_updates - 1) / post
                    optimizer.param_groups[0]["lr"] = 2e-5 + frac * (1.1e-4 - 2e-5)
                    optimizer.param_groups[1]["lr"] = 5e-5 + frac * (3.5e-4 - 5e-5)

                if arch == "option_a":
                    w_dict = build_option_a_weights(
                        model, stats, ablate_est_wtp=ablate_est_wtp, surplus_gate_bias=surplus_gate_bias  # type: ignore[arg-type]
                    )
                elif arch == "option_b":
                    w_dict = build_option_b_weights(
                        model, stats, ablate_est_wtp=ablate_est_wtp, surplus_gate_bias=surplus_gate_bias  # type: ignore[arg-type]
                    )
                else:
                    w_dict = build_option_c_weights(
                        model, stats, surplus_gate_bias=surplus_gate_bias  # type: ignore[arg-type]
                    )
                std_val = float(torch.exp(model.log_std).clamp(0.04, 0.25).item())  # type: ignore[arg-type]

                tasks = [
                    (
                        arch,
                        pool,
                        w_dict,
                        stats,
                        std_val,
                        steps_per_worker,
                        league_paths,
                        seed * 1000 + update * 13 + w,
                        procedural_frac,
                        unspent_penalty,
                        ablate_est_wtp,
                    )
                    for w in range(workers)
                ]
                worker_results = list(executor.map(_collect_entity_rollout, tasks))

                obs_keys = list(empty_obs_for_arch(arch).keys())
                all_obs: dict[str, list[np.ndarray]] = {k: [] for k in obs_keys}
                all_bids, all_acts, all_logp, all_adv, all_ret = [], [], [], [], []
                ep_wins, ep_utils = [], []

                with torch.no_grad():
                    for wr in worker_results:
                        ep_wins.extend(wr["ep_wins"])
                        ep_utils.extend(wr["ep_utils"])
                        t_obs = _to_torch_obs(wr["obs"])
                        tb = torch.from_numpy(wr["bids"])
                        ta = torch.from_numpy(wr["acts"])
                        _, _, logp, _, vals = model.get_action_and_value(t_obs, tb, ta)  # type: ignore[operator]
                        vals_np = vals.numpy()

                        next_val = float(
                            model.get_value(_to_torch_obs(wr["last_obs"], unsqueeze=True)).item()  # type: ignore[operator]
                        )
                        rews = wr["rew"]
                        dones = wr["done"]
                        adv = np.zeros_like(rews)
                        last_gae = 0.0
                        for t in reversed(range(len(rews))):
                            nnt = 1.0 - dones[t]
                            nv = next_val if t == len(rews) - 1 else vals_np[t + 1]
                            delta = rews[t] + gamma * nv * nnt - vals_np[t]
                            last_gae = delta + gamma * gae_lambda * nnt * last_gae
                            adv[t] = last_gae
                        ret = adv + vals_np

                        for k in obs_keys:
                            all_obs[k].append(wr["obs"][k])
                        all_bids.append(wr["bids"])
                        all_acts.append(wr["acts"])
                        all_logp.append(logp.numpy())
                        all_adv.append(adv)
                        all_ret.append(ret)

                cat_obs = {k: torch.from_numpy(np.concatenate(v, axis=0)) for k, v in all_obs.items()}
                t_bids = torch.from_numpy(np.concatenate(all_bids, axis=0))
                t_acts = torch.from_numpy(np.concatenate(all_acts, axis=0))
                t_logp = torch.from_numpy(np.concatenate(all_logp, axis=0))
                t_adv = torch.from_numpy(np.concatenate(all_adv, axis=0))
                t_ret = torch.from_numpy(np.concatenate(all_ret, axis=0))

                for _ in range(ppo_epochs):
                    inds = np.random.permutation(total_batch)
                    for start in range(0, total_batch, minibatch_size):
                        mb = inds[start : start + minibatch_size]
                        mb_obs = {k: v[mb] for k, v in cat_obs.items()}
                        if is_warmup:
                            new_val = model.get_value(mb_obs)  # type: ignore[operator]
                            loss = 0.5 * ((new_val - t_ret[mb]) ** 2).mean()
                            optimizer.zero_grad()
                            loss.backward()
                            nn.utils.clip_grad_norm_(critic_params, 0.5)
                            optimizer.step()
                        else:
                            _, _, new_logp, entropy, new_val = model.get_action_and_value(  # type: ignore[operator]
                                mb_obs, t_bids[mb], t_acts[mb]
                            )
                            ratio = torch.exp(new_logp - t_logp[mb])
                            mb_adv = t_adv[mb]
                            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                            pg_loss = torch.max(
                                -mb_adv * ratio,
                                -mb_adv * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps),
                            ).mean()
                            v_loss = 0.5 * ((new_val - t_ret[mb]) ** 2).mean()
                            ent_loss = entropy.mean()

                            with torch.no_grad():
                                bc_logit_bid, bc_mu = bc_anchor.actor_heads(mb_obs)  # type: ignore[operator]
                            cur_logit_bid, cur_mu = model.actor_heads(mb_obs)  # type: ignore[operator]
                            kl_loss = nn.functional.mse_loss(cur_mu, bc_mu) + 0.5 * nn.functional.mse_loss(
                                torch.sigmoid(cur_logit_bid), torch.sigmoid(bc_logit_bid)
                            )

                            loss = pg_loss - ent_coef * ent_loss + vf_coef * v_loss + kl_coef * kl_loss
                            optimizer.zero_grad()
                            loss.backward()
                            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                            optimizer.step()

                if update % eval_every == 0 or update == ppo_updates:
                    vp = evaluate_candidate_quick(
                        arch, model, pool, stats, n_episodes=val_episodes, seed=2500, procedural_only=True, ablate_est_wtp=ablate_est_wtp
                    )
                    ve = evaluate_candidate_quick(
                        arch, model, pool, stats, n_episodes=val_episodes, seed=3500, elite_only=True, ablate_est_wtp=ablate_est_wtp
                    )
                    m_score = _sel_metric(vp, ve)
                    saved = ""
                    if m_score >= best_score:
                        best_score = m_score
                        export_policy_npz(
                            arch, model, stats, out_npz, ablate_est_wtp=ablate_est_wtp, surplus_gate_bias=surplus_gate_bias
                        )
                        saved = " [BEST]"
                        if not is_warmup:
                            sp = league_dir_p / f"snap_{update}.npz"
                            export_policy_npz(
                                arch, model, stats, sp, ablate_est_wtp=ablate_est_wtp, surplus_gate_bias=surplus_gate_bias
                            )
                            league_paths = (league_paths + [str(sp)])[-4:]
                    wr_tr = float(np.mean(ep_wins)) * 100 if ep_wins else 0.0
                    ut_tr = float(np.mean(ep_utils)) * 100 if ep_utils else 0.0
                    print(
                        f"  PPO {update:>2}/{ppo_updates}  tr_wr={wr_tr:4.1f}% (util={ut_tr:4.1f}%) | "
                        f"proc={vp['win_rate']*100:4.1f}% elite={ve['win_rate']*100:4.1f}% "
                        f"t={time.perf_counter()-t_start:.0f}s{saved}",
                        flush=True,
                    )

    elapsed_s = time.perf_counter() - t_start
    print(f"[{arch}] Finished in {elapsed_s:.1f}s -> {out_npz}", flush=True)
    return {"arch": arch, "out_npz": str(out_npz), "elapsed_s": round(elapsed_s, 1)}


def main():
    parser = argparse.ArgumentParser(description="Train Track 4/5 Candidate Policy")
    parser.add_argument("--arch", choices=["option_a", "option_b", "option_c"], default="option_b")
    parser.add_argument("--out-npz", type=str, default=str(_ROOT / "models" / "option_b_hybrid.npz"))
    parser.add_argument("--bc-episodes", type=int, default=80)
    parser.add_argument("--bc-epochs", type=int, default=18)
    parser.add_argument("--ppo-updates", type=int, default=40)
    parser.add_argument("--steps-per-worker", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--kl-coef", type=float, default=0.004)
    parser.add_argument("--teacher-mode", choices=["spb", "portfolio", "arm"], default="portfolio")
    parser.add_argument("--procedural-frac", type=float, default=0.45)
    parser.add_argument("--unspent-penalty", type=float, default=0.0)
    parser.add_argument("--surplus-gate-bias", type=float, default=0.0)
    parser.add_argument("--tape-temp", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    register_pta_strategies()
    register_entity_strategies()
    load_intel()
    pool = load_pool()
    train_candidate(
        pool,
        arch=args.arch,
        out_npz=args.out_npz,
        bc_episodes=args.bc_episodes,
        bc_epochs=args.bc_epochs,
        ppo_updates=args.ppo_updates,
        steps_per_worker=args.steps_per_worker,
        workers=args.workers,
        kl_coef=args.kl_coef,
        teacher_mode=args.teacher_mode,
        procedural_frac=args.procedural_frac,
        unspent_penalty=args.unspent_penalty,
        surplus_gate_bias=args.surplus_gate_bias,
        tape_temp=args.tape_temp,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
