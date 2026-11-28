"""
engine/rl_league_train.py
=========================
Parallel League / Self-Play PPO trainer for `RLAttentionBidder`.

Architecture:
  - Set-attention opponent encoder (perm-invariant masked dot-product attention
    + max-pooling over active opponents) fused with extended global state.
  - Pure-NumPy workers in `ProcessPoolExecutor` collect rollouts across 3 table
    regimes (Elite 6-Way H2H, Variable 6-10 Mixed, High Marquee Pressure) plus
    historical frozen league snapshots (PSRO-style self-play).
  - Main process batches PyTorch GAE + PPO updates and exports pure-NumPy
    weights to `models/rl_attn_policy.npz`.

Usage:
    python -m engine.rl_league_train --bc-episodes 80 --ppo-updates 65 --steps-per-worker 512 --workers 4
"""

from __future__ import annotations

import argparse
import copy
import json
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

from .auction import MIN_BID, build_state, resolve_lot, run_auction
from .export import load_pool
from .features import (
    ATTN_GLOBAL_DIM,
    MAX_OPPONENTS,
    OPP_FEATURE_DIM,
    extract_attention_obs,
)
from .intel import load_intel
from .pool import order_pool
from .pta_strategies import PTAManager, register_pta_strategies
from .rl_agent import (
    DEFAULT_ATTN_POLICY_PATH,
    RLAttentionBidder,
    RLAttentionBidderParams,
    action_to_wtp,
    forward_attention_numpy,
    forward_attention_two_head_numpy,
    wtp_to_action,
)
from .rl_env import _ELITE_OPPONENTS, _RLPlaceholderAgent, _RLPlaceholderParams
from .simulation import _wrap_marquee_pressure
from .stochastic import (
    perturb_pool_for_opponent,
    stochastic_season_scores,
    wrap_agent_private_pool,
)
from .strategies import STRATEGY_REGISTRY, instantiate

DEFAULT_ATTN_CKPT_PATH = Path(__file__).resolve().parent.parent / "models" / "rl_attn_checkpoint.pt"
DEFAULT_ATTN_HISTORY_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "rl_attn_training_history.json"
DEFAULT_LEAGUE_DIR = Path(__file__).resolve().parent.parent / "models" / "league"

_WORKER_INITIALIZED = False


class AttentionActorCritic(nn.Module):
    """Two-Head Set-Attention Actor-Critic matching `forward_attention_two_head_numpy`."""

    def __init__(
        self,
        global_dim: int = ATTN_GLOBAL_DIM,
        opp_dim: int = OPP_FEATURE_DIM,
        emb_dim: int = 32,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        # Actor encoder + shared trunk + two heads (bid gate & continuous WTP)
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

        # Critic encoder + MLP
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

        for mod in (
            self.opp_enc,
            self.query_proj,
            self.critic_opp_enc,
            self.critic_query_proj,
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

    def _encode_set(
        self,
        gx: torch.Tensor,
        ox: torch.Tensor,
        mask: torch.Tensor,
        opp_enc: nn.Linear,
        query_proj: nn.Linear,
    ) -> torch.Tensor:
        e = torch.tanh(opp_enc(ox))                               # (B, N, D)
        q = query_proj(gx).unsqueeze(-1)                          # (B, D, 1)
        scores = torch.bmm(e, q).squeeze(-1) / math.sqrt(float(self.emb_dim))
        has_opp = mask.sum(dim=-1, keepdim=True) > 0.5            # (B, 1)
        masked_scores = scores.masked_fill(mask < 0.5, -1e9)
        w = torch.softmax(masked_scores, dim=-1) * mask
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        attn_ctx = torch.bmm(w.unsqueeze(1), e).squeeze(1)        # (B, D)
        e_masked = e.masked_fill(mask.unsqueeze(-1) < 0.5, -1e9)
        max_pool = e_masked.max(dim=1).values                     # (B, D)
        attn_ctx = torch.where(has_opp, attn_ctx, torch.zeros_like(attn_ctx))
        max_pool = torch.where(has_opp, max_pool, torch.zeros_like(max_pool))
        return torch.cat([gx, attn_ctx, max_pool], dim=-1)

    def actor_heads(
        self, gx: torch.Tensor, ox: torch.Tensor, mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(logit_bid [B], mu_wtp [B, 1])`."""
        fused = self._encode_set(gx, ox, mask, self.opp_enc, self.query_proj)
        h = self.actor_trunk(fused)
        logit_bid = self.bid_head(h).squeeze(-1)
        mu_wtp = torch.tanh(self.wtp_head(h))
        return logit_bid, mu_wtp

    def actor_mean(
        self, gx: torch.Tensor, ox: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        """Continuous WTP head mean in [-1, 1], shape `(B, 1)`."""
        _, mu_wtp = self.actor_heads(gx, ox, mask)
        return mu_wtp

    def get_value(
        self, gx: torch.Tensor, ox: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        fused = self._encode_set(gx, ox, mask, self.critic_opp_enc, self.critic_query_proj)
        return self.critic_mlp(fused).squeeze(-1)

    def get_action_and_value(
        self,
        gx: torch.Tensor,
        ox: torch.Tensor,
        mask: torch.Tensor,
        bid_action: torch.Tensor | None = None,
        wtp_action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logit_bid, mu = self.actor_heads(gx, ox, mask)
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
        value = self.get_value(gx, ox, mask)
        return bid_action, wtp_action, log_prob, entropy, value


def build_attn_weights_dict(
    model: AttentionActorCritic,
    g_mean: np.ndarray,
    g_std: np.ndarray,
    o_mean: np.ndarray,
    o_std: np.ndarray,
    obs_clip: float = 10.0,
    ablate_est_wtp: bool = True,
) -> dict[str, np.ndarray]:
    """Pack two-head actor attention weights + normalization stats into a float32 dict."""
    trunk_linears = [m for m in model.actor_trunk if isinstance(m, nn.Linear)]
    payload: dict[str, np.ndarray] = {
        "g_mean": np.asarray(g_mean, dtype=np.float32),
        "g_std": np.asarray(g_std, dtype=np.float32),
        "o_mean": np.asarray(o_mean, dtype=np.float32),
        "o_std": np.asarray(o_std, dtype=np.float32),
        "obs_clip": np.asarray([obs_clip], dtype=np.float32),
        "ablate_est_wtp": np.asarray([1.0 if ablate_est_wtp else 0.0], dtype=np.float32),
        "W_opp": model.opp_enc.weight.detach().cpu().numpy().astype(np.float32),
        "b_opp": model.opp_enc.bias.detach().cpu().numpy().astype(np.float32),
        "W_q": model.query_proj.weight.detach().cpu().numpy().astype(np.float32),
        "b_q": model.query_proj.bias.detach().cpu().numpy().astype(np.float32),
    }
    for idx, layer in enumerate(trunk_linears):
        payload[f"W{idx}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        payload[f"b{idx}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    out_idx = len(trunk_linears)
    payload[f"W{out_idx}"] = model.wtp_head.weight.detach().cpu().numpy().astype(np.float32)
    payload[f"b{out_idx}"] = model.wtp_head.bias.detach().cpu().numpy().astype(np.float32)
    payload["bid_head_w"] = model.bid_head.weight.detach().cpu().numpy().astype(np.float32)
    payload["bid_head_b"] = model.bid_head.bias.detach().cpu().numpy().astype(np.float32)
    return payload


def export_attn_policy_npz(
    model: AttentionActorCritic,
    g_mean: np.ndarray,
    g_std: np.ndarray,
    o_mean: np.ndarray,
    o_std: np.ndarray,
    path: str | Path = DEFAULT_ATTN_POLICY_PATH,
    obs_clip: float = 10.0,
    ablate_est_wtp: bool = True,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_attn_weights_dict(
        model,
        g_mean,
        g_std,
        o_mean,
        o_std,
        obs_clip=obs_clip,
        ablate_est_wtp=ablate_est_wtp,
    )
    np.savez(out_path, **payload)
    return out_path


def _norm_obs(
    g_vec: np.ndarray,
    o_mat: np.ndarray,
    g_mean: np.ndarray,
    g_std: np.ndarray,
    o_mean: np.ndarray,
    o_std: np.ndarray,
    obs_clip: float = 10.0,
) -> tuple[np.ndarray, np.ndarray]:
    gx = np.clip((g_vec - g_mean) / (g_std + 1e-8), -obs_clip, obs_clip).astype(np.float32)
    ox = np.clip((o_mat - o_mean) / (o_std + 1e-8), -obs_clip, obs_clip).astype(np.float32)
    return gx, ox


def _randomize_opponent_params(opp: Any, rng: random.Random, scale: float = 0.18) -> None:
    """Jitter scalar strategy parameters within bounds for procedural opponent diversity."""
    params = getattr(opp, "params", None)
    if params is None or not hasattr(params, "get_bounds") or not hasattr(params, "to_vector"):
        return
    try:
        bounds = params.get_bounds()
        vec = params.to_vector()
    except Exception:
        return
    if not bounds or len(bounds) != len(vec):
        return
    jittered: list[float] = []
    for val, (lo, hi) in zip(vec, bounds):
        span = max(0.0, float(hi) - float(lo))
        nv = max(float(lo), min(float(hi), float(val) + rng.gauss(0.0, scale * span)))
        if isinstance(val, int) and not isinstance(val, bool):
            nv = int(round(nv))
        jittered.append(nv)
    try:
        opp.params = type(params).from_vector(jittered)
    except Exception:
        pass


class AttentionAuctionEnv:
    """League-aware auction environment yielding `(global_vec, opp_mat, opp_mask)`."""

    def __init__(
        self,
        pool: list[dict],
        *,
        league_paths: list[str] | None = None,
        proj_noise_std: float = 0.03,
        fixed_opponents: list[str] | None = None,
        fixed_marquee_pressure: float | None = None,
        ablate_est_wtp: bool = True,
        procedural_opponents: bool = True,
        belief_sigma_range: tuple[float, float] = (0.0, 0.25),
        stochastic_seasons: int = 16,
    ):
        self.base_pool = [p.copy() for p in pool]
        self.league_paths = list(league_paths or [])
        self.proj_noise_std = proj_noise_std
        self.fixed_opponents = fixed_opponents
        self.fixed_marquee_pressure = fixed_marquee_pressure
        self.ablate_est_wtp = ablate_est_wtp
        self.procedural_opponents = procedural_opponents
        self.belief_sigma_range = belief_sigma_range
        self.stochastic_seasons = stochastic_seasons
        self.non_rl_pool = [
            nm for nm in STRATEGY_REGISTRY if nm not in ("RLBidder", "RLAttentionBidder")
        ]

        self._rl_agent = _RLPlaceholderAgent(name="RLAttentionBidder", params=_RLPlaceholderParams())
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
            opps = [instantiate(nm, evolved=True) for nm in self.fixed_opponents]
            mp = self.fixed_marquee_pressure if self.fixed_marquee_pressure is not None else 1.0
            if mp > 1.0:
                for opp in opps:
                    if not isinstance(opp, PTAManager):
                        _wrap_marquee_pressure(opp, mp)
            return opps

        mode_r = random.random()
        opps: list[Any] = []
        if mode_r < 0.35:
            # Mode 1 (35%): Elite 6-Way H2H / Tough Tables + League snapshots
            opps.append(instantiate("AdaptiveRecoveryManager", evolved=True))
            opps.append(instantiate("ShadowPriceBidder", evolved=True))
            remaining_slots = 3
            cand_pool = [nm for nm in _ELITE_OPPONENTS if nm not in ("AdaptiveRecoveryManager", "ShadowPriceBidder")]
            random.shuffle(cand_pool)
            for k in range(remaining_slots):
                if self.league_paths and k == 0 and random.random() < 0.50:
                    snap = random.choice(self.league_paths)
                    opps.append(
                        RLAttentionBidder(
                            name=f"League_{k}",
                            params=RLAttentionBidderParams(),
                            policy_path=snap,
                        )
                    )
                else:
                    nm = cand_pool[k % len(cand_pool)]
                    opps.append(instantiate(nm, evolved=True))
            mp = 1.0 if random.random() < 0.4 else random.uniform(1.1, 1.5)
        elif mode_r < 0.70:
            # Mode 2 (35%): Variable 6-10 Mixed Tables + occasional League snapshot
            fs = random.randint(6, 10)
            n_opps = fs - 1
            chosen = random.sample(self.non_rl_pool, min(n_opps, len(self.non_rl_pool)))
            for idx, nm in enumerate(chosen):
                if self.league_paths and idx == 0 and random.random() < 0.30:
                    snap = random.choice(self.league_paths)
                    opps.append(
                        RLAttentionBidder(
                            name="League_0",
                            params=RLAttentionBidderParams(),
                            policy_path=snap,
                        )
                    )
                else:
                    opps.append(instantiate(nm, evolved=True))
            mp = 1.0 if random.random() < 0.45 else random.uniform(1.0, 1.45)
        else:
            # Mode 3 (30%): Procedural High-Pressure / Heterogeneous Tables
            fs = random.randint(6, 10)
            n_opps = fs - 1
            chosen = [random.choice(self.non_rl_pool) for _ in range(n_opps)]
            opps = [
                instantiate(nm, evolved=(random.random() < 0.7))
                for nm in chosen
            ]
            for idx, opp in enumerate(opps):
                opp.name = f"{opp.name}_{idx}"
            mp = random.uniform(1.15, 1.65)

        if self.procedural_opponents:
            rng = random.Random(random.getrandbits(64))
            for opp in opps:
                if not isinstance(opp, RLAttentionBidder) and random.random() < 0.75:
                    _randomize_opponent_params(opp, rng, scale=0.18)

        if mp > 1.0:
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

    def _advance_until_decision(self) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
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
            remaining = self._current_lots[self._idx:] + self._unsold + self._lot_pool
            state = build_state(
                self._agents, remaining, lot_idx=self._global_lot_idx, rnd=self._rnd
            )
            floor = player.get("base_price", MIN_BID)

            if self._rl_agent.slots > 0 and self._rl_agent.max_bid >= floor:
                self._pending_player = player
                self._pending_state = state
                return extract_attention_obs(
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

    def reset(self, *, seed: Optional[int] = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if seed is not None:
            random.seed(seed)
        self._rl_agent = _RLPlaceholderAgent(name="RLAttentionBidder", params=_RLPlaceholderParams())
        self._opp_agents = self._sample_opponents()
        self._agents = [self._rl_agent] + self._opp_agents
        for a in self._agents:
            a.reset()

        ep_pool = self._build_episode_pool()
        if self.procedural_opponents and self.fixed_opponents is None:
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
        if obs is None:
            return (
                np.zeros((ATTN_GLOBAL_DIM,), dtype=np.float32),
                np.zeros((MAX_OPPONENTS, OPP_FEATURE_DIM), dtype=np.float32),
                np.zeros((MAX_OPPONENTS,), dtype=np.float32),
            )
        return obs

    def step(
        self, action_val: float, bid_flag: int | None = None
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], float, bool, dict[str, Any]]:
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

        reward += (
            1.8 * won
            + 0.7 * rank_frac
            + 0.7 * margin_best
            + 0.3 * margin_mean
            - roster_pen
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
        empty_obs = (
            np.zeros((ATTN_GLOBAL_DIM,), dtype=np.float32),
            np.zeros((MAX_OPPONENTS, OPP_FEATURE_DIM), dtype=np.float32),
            np.zeros((MAX_OPPONENTS,), dtype=np.float32),
        )
        return empty_obs, float(reward), True, info


def _collect_worker_rollout(task_args: tuple) -> dict[str, Any]:
    """
    Pure-NumPy worker rollout collector for `ProcessPoolExecutor`.
    Avoids importing PyTorch inside Windows spawned worker processes.
    """
    global _WORKER_INITIALIZED
    if not _WORKER_INITIALIZED:
        register_pta_strategies()
        load_intel()
        _WORKER_INITIALIZED = True

    pool, weights, std_val, n_steps, league_paths, seed, ablate_est_wtp = task_args
    random.seed(seed)
    rng = np.random.default_rng(seed)

    g_mean = weights["g_mean"]
    g_std = weights["g_std"]
    o_mean = weights["o_mean"]
    o_std = weights["o_std"]
    obs_clip = float(weights["obs_clip"].item())

    env = AttentionAuctionEnv(
        pool,
        league_paths=league_paths,
        proj_noise_std=0.02,
        ablate_est_wtp=ablate_est_wtp,
        procedural_opponents=True,
        belief_sigma_range=(0.0, 0.25),
        stochastic_seasons=16,
    )
    g_vec, o_mat, mask = env.reset()

    b_g = np.zeros((n_steps, ATTN_GLOBAL_DIM), dtype=np.float32)
    b_o = np.zeros((n_steps, MAX_OPPONENTS, OPP_FEATURE_DIM), dtype=np.float32)
    b_m = np.zeros((n_steps, MAX_OPPONENTS), dtype=np.float32)
    b_bids = np.zeros((n_steps,), dtype=np.float32)
    b_acts = np.zeros((n_steps,), dtype=np.float32)
    b_rew = np.zeros((n_steps,), dtype=np.float32)
    b_done = np.zeros((n_steps,), dtype=np.float32)

    ep_wins: list[float] = []
    ep_rewards: list[float] = []
    cur_rew = 0.0

    for step in range(n_steps):
        gx, ox = _norm_obs(g_vec, o_mat, g_mean, g_std, o_mean, o_std, obs_clip)
        b_g[step] = gx
        b_o[step] = ox
        b_m[step] = mask

        logit_bid, mu = forward_attention_two_head_numpy(g_vec, o_mat, mask, weights)
        clamped_logit = max(-20.0, min(20.0, logit_bid))
        bid_prob = 1.0 / (1.0 + math.exp(-clamped_logit))
        bid_act = 1 if rng.random() < bid_prob else 0
        act_raw = float(mu + rng.normal(0.0, std_val))
        act_clipped = max(-1.0, min(1.0, act_raw))

        (next_g, next_o, next_m), rew, done, info = env.step(act_clipped, bid_flag=bid_act)
        b_bids[step] = float(bid_act)
        b_acts[step] = act_raw
        b_rew[step] = rew
        b_done[step] = 1.0 if done else 0.0
        cur_rew += rew

        if done:
            ep_wins.append(float(info.get("win_share", 1.0 if info.get("won") else 0.0)))
            ep_rewards.append(cur_rew)
            cur_rew = 0.0
            g_vec, o_mat, mask = env.reset()
        else:
            g_vec, o_mat, mask = next_g, next_o, next_m

    last_gx, last_ox = _norm_obs(g_vec, o_mat, g_mean, g_std, o_mean, o_std, obs_clip)
    return {
        "g": b_g,
        "o": b_o,
        "m": b_m,
        "bids": b_bids,
        "acts": b_acts,
        "rew": b_rew,
        "done": b_done,
        "last_gx": last_gx,
        "last_ox": last_ox,
        "last_m": mask,
        "ep_wins": ep_wins,
        "ep_rewards": ep_rewards,
    }


def collect_sharp_bc_dataset(
    pool: list[dict],
    episodes: int = 80,
    seed: int = 42,
    ablate_est_wtp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect (global, opp, mask, bid_target, wtp_target) pairs from ShadowPriceBidder."""
    rng = random.Random(seed)
    opp_choices = [nm for nm in STRATEGY_REGISTRY if nm not in ("RLBidder", "RLAttentionBidder")]

    g_list: list[np.ndarray] = []
    o_list: list[np.ndarray] = []
    m_list: list[np.ndarray] = []
    b_list: list[float] = []
    a_list: list[float] = []

    for ep in range(episodes):
        teacher = instantiate("ShadowPriceBidder", evolved=True)
        orig_wtp = teacher.willingness_to_pay

        def _rec_wtp(self_agent, player: dict, state: dict, rnd: int) -> float:
            raw_wtp = orig_wtp(player, state, rnd)
            base_price = float(player.get("base_price", 0.5))
            if self_agent.slots > 0 and self_agent.max_bid >= base_price:
                gv, om, mk = extract_attention_obs(
                    self_agent,
                    player,
                    state,
                    self_agent._market,
                    ablate_est_wtp=ablate_est_wtp,
                )
                eff_wtp = self_agent._apply_team_premium(raw_wtp, player)
                bid_target = 1.0 if eff_wtp >= base_price else 0.0
                g_list.append(gv)
                o_list.append(om)
                m_list.append(mk)
                b_list.append(bid_target)
                a_list.append(wtp_to_action(eff_wtp, self_agent) if bid_target > 0.5 else 0.0)
            return raw_wtp

        teacher.willingness_to_pay = types.MethodType(_rec_wtp, teacher)

        if ep % 2 == 0:
            # Elite 6-Way table
            opps = [
                instantiate(nm, evolved=True)
                for nm in ("AdaptiveRecoveryManager", "DynamicMaximizer", "PositionalArbitrageur", "FieldAwareAdaptor", "VampireMaximizer")
            ]
        else:
            fs = rng.randint(6, 10)
            chosen = rng.sample([nm for nm in opp_choices if nm != "ShadowPriceBidder"], fs - 1)
            opps = [instantiate(nm, evolved=True) for nm in chosen]
            if rng.random() < 0.6:
                mp = rng.uniform(1.0, 1.55)
                for opp in opps:
                    if not isinstance(opp, PTAManager):
                        _wrap_marquee_pressure(opp, mp)

        ep_pool = [p.copy() for p in pool]
        if ep % 3 == 1:
            b_sig = rng.uniform(0.08, 0.25)
            for opp in opps:
                _randomize_opponent_params(opp, rng, scale=0.15)
                priv_pool = perturb_pool_for_opponent(
                    ep_pool,
                    rng=rng.getrandbits(64),
                    belief_sigma=b_sig,
                    team_affinity_sigma=0.08,
                    role_affinity_sigma=0.06,
                )
                wrap_agent_private_pool(opp, priv_pool)

        run_auction(ep_pool, [teacher] + opps, verbose=False)

    return (
        np.asarray(g_list, dtype=np.float32),
        np.asarray(o_list, dtype=np.float32),
        np.asarray(m_list, dtype=np.float32),
        np.asarray(b_list, dtype=np.float32),
        np.asarray(a_list, dtype=np.float32).reshape(-1, 1),
    )


def evaluate_attn_policy(
    model: AttentionActorCritic,
    pool: list[dict],
    g_mean: np.ndarray,
    g_std: np.ndarray,
    o_mean: np.ndarray,
    o_std: np.ndarray,
    *,
    n_episodes: int = 30,
    seed: int = 2000,
    elite_only: bool = False,
    ablate_est_wtp: bool = True,
) -> dict[str, float]:
    """Deterministic evaluation on fixed-seed variable-mixed or Elite 6-Way auctions."""
    fixed_opps = (
        ["AdaptiveRecoveryManager", "ShadowPriceBidder", "DynamicMaximizer", "PositionalArbitrageur", "FieldAwareAdaptor"]
        if elite_only
        else None
    )
    env = AttentionAuctionEnv(
        pool,
        proj_noise_std=0.0,
        fixed_opponents=fixed_opps,
        fixed_marquee_pressure=1.0 if elite_only else None,
        ablate_est_wtp=ablate_est_wtp,
        procedural_opponents=False,
        stochastic_seasons=0,
    )
    wins = 0
    scores: list[float] = []
    margins: list[float] = []
    purses: list[float] = []
    fire_sales = 0

    model.eval()
    with torch.no_grad():
        for i in range(n_episodes):
            gv, om, mk = env.reset(seed=seed + i)
            done = False
            info: dict = {}
            while not done:
                gx, ox = _norm_obs(gv, om, g_mean, g_std, o_mean, o_std)
                logit_bid, mu_wtp = model.actor_heads(
                    torch.from_numpy(gx).unsqueeze(0),
                    torch.from_numpy(ox).unsqueeze(0),
                    torch.from_numpy(mk).unsqueeze(0),
                )
                bid_flag = 1 if float(logit_bid.item()) >= 0.0 else 0
                act = float(mu_wtp.item())
                (gv, om, mk), _, done, info = env.step(act, bid_flag=bid_flag)
            wins += int(info.get("won", False))
            scores.append(float(info.get("my_score", 0.0)))
            margins.append(float(info.get("my_score", 0.0) - info.get("best_opp_score", 0.0)))
            purses.append(float(info.get("purse_remaining", 0.0)))
            fire_sales += int(info.get("fire_sales", 0))
    model.train()

    return {
        "win_rate": wins / max(1, n_episodes),
        "avg_score": float(np.mean(scores)),
        "avg_margin": float(np.mean(margins)),
        "avg_budget_util": float(1.0 - np.mean(purses) / 120.0),
        "fire_sales": fire_sales,
    }


def train_league_ppo(
    pool: list[dict],
    *,
    bc_episodes: int = 80,
    bc_epochs: int = 18,
    ppo_updates: int = 65,
    steps_per_worker: int = 512,
    workers: int = 4,
    critic_warmup_updates: int = 5,
    kl_coef: float = 0.004,
    eval_every: int = 10,
    val_episodes: int = 30,
    seed: int = 42,
    ablate_est_wtp: bool = True,
    policy_path: str | Path = DEFAULT_ATTN_POLICY_PATH,
    ckpt_path: str | Path = DEFAULT_ATTN_CKPT_PATH,
    history_path: str | Path = DEFAULT_ATTN_HISTORY_PATH,
    league_dir: str | Path = DEFAULT_LEAGUE_DIR,
) -> dict:
    """Train Two-Head De-Leaked RLAttentionBidder via Sharp BC + Procedural League PPO."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    t_start = time.perf_counter()
    print(
        f"[Stage A] Collecting sharp ShadowPriceBidder BC dataset "
        f"({bc_episodes} episodes, ablate_est_wtp={ablate_est_wtp}) …",
        flush=True,
    )
    g_raw, o_raw, m_raw, b_raw, a_raw = collect_sharp_bc_dataset(
        pool, episodes=bc_episodes, seed=seed, ablate_est_wtp=ablate_est_wtp
    )

    g_mean = g_raw.mean(axis=0).astype(np.float32)
    g_std = np.maximum(g_raw.std(axis=0), 0.05).astype(np.float32)

    active_rows = o_raw[m_raw > 0.5]
    if len(active_rows) > 0:
        o_mean = active_rows.mean(axis=0).astype(np.float32)
        o_std = np.maximum(active_rows.std(axis=0), 0.05).astype(np.float32)
    else:
        o_mean = np.zeros((OPP_FEATURE_DIM,), dtype=np.float32)
        o_std = np.ones((OPP_FEATURE_DIM,), dtype=np.float32)

    g_norm, o_norm = _norm_obs(g_raw, o_raw, g_mean, g_std, o_mean, o_std)
    bid_rate = float(np.mean(b_raw)) if len(b_raw) > 0 else 0.0
    print(
        f"  Collected {len(g_raw)} samples (teacher bid_rate={bid_rate*100:.1f}%) "
        f"in {time.perf_counter() - t_start:.1f}s",
        flush=True,
    )

    model = AttentionActorCritic()
    actor_params = (
        list(model.opp_enc.parameters())
        + list(model.query_proj.parameters())
        + list(model.actor_trunk.parameters())
        + list(model.wtp_head.parameters())
        + list(model.bid_head.parameters())
    )
    critic_params = (
        list(model.critic_opp_enc.parameters())
        + list(model.critic_query_proj.parameters())
        + list(model.critic_mlp.parameters())
    )

    bc_opt = torch.optim.AdamW(actor_params, lr=1e-3, weight_decay=1e-4)
    n_bc = len(g_norm)
    bc_batch = 256
    for ep in range(bc_epochs):
        perm = np.random.permutation(n_bc)
        bce_losses: list[float] = []
        wtp_losses: list[float] = []
        for start in range(0, n_bc, bc_batch):
            idx = perm[start: start + bc_batch]
            logit_bid, pred_wtp = model.actor_heads(
                torch.from_numpy(g_norm[idx]),
                torch.from_numpy(o_norm[idx]),
                torch.from_numpy(m_raw[idx]),
            )
            tb = torch.from_numpy(b_raw[idx])
            ta = torch.from_numpy(a_raw[idx])
            bce_loss = nn.functional.binary_cross_entropy_with_logits(logit_bid, tb)
            bid_pos = tb > 0.5
            if bid_pos.any():
                wtp_loss = nn.functional.smooth_l1_loss(pred_wtp[bid_pos], ta[bid_pos], beta=0.1)
            else:
                wtp_loss = torch.zeros((), dtype=torch.float32)
            loss = bce_loss + wtp_loss
            bc_opt.zero_grad()
            loss.backward()
            bc_opt.step()
            bce_losses.append(float(bce_loss.item()))
            wtp_losses.append(float(wtp_loss.item()))
        if (ep + 1) % 6 == 0 or ep == bc_epochs - 1:
            print(
                f"  BC epoch {ep+1:>2}/{bc_epochs}  bce={np.mean(bce_losses):.5f}  "
                f"huber={np.mean(wtp_losses):.5f}",
                flush=True,
            )

    val_mix0 = evaluate_attn_policy(
        model, pool, g_mean, g_std, o_mean, o_std,
        n_episodes=val_episodes, seed=2000, elite_only=False, ablate_est_wtp=ablate_est_wtp,
    )
    val_el0 = evaluate_attn_policy(
        model, pool, g_mean, g_std, o_mean, o_std,
        n_episodes=val_episodes, seed=3000, elite_only=True, ablate_est_wtp=ablate_est_wtp,
    )
    print(
        f"[Eval @ BC] mixed_wr={val_mix0['win_rate']*100:.1f}% ({val_mix0['avg_score']:.0f}) | "
        f"elite_h2h_wr={val_el0['win_rate']*100:.1f}% ({val_el0['avg_score']:.0f}, margin={val_el0['avg_margin']:+.0f})",
        flush=True,
    )

    def _sel_metric(vm: dict[str, float], ve: dict[str, float]) -> float:
        return 0.45 * vm["win_rate"] + 0.55 * ve["win_rate"] + 0.05 * (ve["avg_score"] / 40000.0)

    best_score = _sel_metric(val_mix0, val_el0)
    export_attn_policy_npz(
        model, g_mean, g_std, o_mean, o_std, policy_path, ablate_est_wtp=ablate_est_wtp
    )
    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "g_mean": g_mean,
            "g_std": g_std,
            "o_mean": o_mean,
            "o_std": o_std,
            "ablate_est_wtp": ablate_est_wtp,
        },
        ckpt_path,
    )

    league_dir_p = Path(league_dir)
    league_dir_p.mkdir(parents=True, exist_ok=True)
    init_snap = league_dir_p / "snap_0.npz"
    export_attn_policy_npz(
        model, g_mean, g_std, o_mean, o_std, init_snap, ablate_est_wtp=ablate_est_wtp
    )
    league_paths: list[str] = [str(init_snap)]

    # Frozen BC anchor
    bc_opp_enc = copy.deepcopy(model.opp_enc).eval()
    bc_query_proj = copy.deepcopy(model.query_proj).eval()
    bc_actor_trunk = copy.deepcopy(model.actor_trunk).eval()
    bc_wtp_head = copy.deepcopy(model.wtp_head).eval()
    bc_bid_head = copy.deepcopy(model.bid_head).eval()
    for mod in (bc_opp_enc, bc_query_proj, bc_actor_trunk, bc_wtp_head, bc_bid_head):
        for p in mod.parameters():
            p.requires_grad_(False)

    optimizer = torch.optim.AdamW(
        [
            {"params": actor_params + [model.log_std], "lr": 1.2e-4},
            {"params": critic_params, "lr": 4e-4},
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

    history: dict = {
        "ablate_est_wtp": ablate_est_wtp,
        "bc_eval": {"mixed": val_mix0, "elite": val_el0},
        "updates": [],
    }
    ep_wins: list[float] = []
    ep_rewards: list[float] = []

    print(
        f"\n[Stage B] Parallel Procedural League PPO ({ppo_updates} updates × {workers} workers × {steps_per_worker} steps) …",
        flush=True,
    )

    with ProcessPoolExecutor(max_workers=workers) as executor:
        for update in range(1, ppo_updates + 1):
            is_warmup = update <= critic_warmup_updates
            if is_warmup:
                optimizer.param_groups[0]["lr"] = 0.0
                optimizer.param_groups[1]["lr"] = 4e-4
            else:
                post_updates = max(1, ppo_updates - critic_warmup_updates)
                frac = 1.0 - (update - critic_warmup_updates - 1) / post_updates
                optimizer.param_groups[0]["lr"] = 2e-5 + frac * (1.2e-4 - 2e-5)
                optimizer.param_groups[1]["lr"] = 5e-5 + frac * (4e-4 - 5e-5)

            weights_dict = build_attn_weights_dict(
                model, g_mean, g_std, o_mean, o_std, ablate_est_wtp=ablate_est_wtp
            )
            std_val = float(torch.exp(model.log_std).clamp(0.04, 0.25).item())

            tasks = [
                (
                    pool,
                    weights_dict,
                    std_val,
                    steps_per_worker,
                    league_paths,
                    seed * 1000 + update * 10 + w,
                    ablate_est_wtp,
                )
                for w in range(workers)
            ]
            worker_results = list(executor.map(_collect_worker_rollout, tasks))

            # Compute exact log_probs, values, and GAE per worker trajectory
            all_g, all_o, all_m, all_bids, all_acts, all_logp, all_adv, all_ret = (
                [], [], [], [], [], [], [], []
            )
            with torch.no_grad():
                for wr in worker_results:
                    ep_wins.extend(wr["ep_wins"])
                    ep_rewards.extend(wr["ep_rewards"])

                    tg = torch.from_numpy(wr["g"])
                    to = torch.from_numpy(wr["o"])
                    tm = torch.from_numpy(wr["m"])
                    tb = torch.from_numpy(wr["bids"])
                    ta = torch.from_numpy(wr["acts"])
                    _, _, logp, _, vals = model.get_action_and_value(tg, to, tm, tb, ta)
                    vals_np = vals.numpy()

                    next_val = float(
                        model.get_value(
                            torch.from_numpy(wr["last_gx"]).unsqueeze(0),
                            torch.from_numpy(wr["last_ox"]).unsqueeze(0),
                            torch.from_numpy(wr["last_m"]).unsqueeze(0),
                        ).item()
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

                    all_g.append(wr["g"])
                    all_o.append(wr["o"])
                    all_m.append(wr["m"])
                    all_bids.append(wr["bids"])
                    all_acts.append(wr["acts"])
                    all_logp.append(logp.numpy())
                    all_adv.append(adv)
                    all_ret.append(ret)

            t_g = torch.from_numpy(np.concatenate(all_g, axis=0))
            t_o = torch.from_numpy(np.concatenate(all_o, axis=0))
            t_m = torch.from_numpy(np.concatenate(all_m, axis=0))
            t_bids = torch.from_numpy(np.concatenate(all_bids, axis=0))
            t_acts = torch.from_numpy(np.concatenate(all_acts, axis=0))
            t_logp = torch.from_numpy(np.concatenate(all_logp, axis=0))
            t_adv = torch.from_numpy(np.concatenate(all_adv, axis=0))
            t_ret = torch.from_numpy(np.concatenate(all_ret, axis=0))

            for _ in range(ppo_epochs):
                inds = np.random.permutation(total_batch)
                for start in range(0, total_batch, minibatch_size):
                    mb = inds[start: start + minibatch_size]
                    if is_warmup:
                        new_val = model.get_value(t_g[mb], t_o[mb], t_m[mb])
                        loss = 0.5 * ((new_val - t_ret[mb]) ** 2).mean()
                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(critic_params, 0.5)
                        optimizer.step()
                    else:
                        _, _, new_logp, entropy, new_val = model.get_action_and_value(
                            t_g[mb], t_o[mb], t_m[mb], t_bids[mb], t_acts[mb]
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
                            bc_fused = model._encode_set(
                                t_g[mb], t_o[mb], t_m[mb], bc_opp_enc, bc_query_proj
                            )
                            bc_h = bc_actor_trunk(bc_fused)
                            bc_mu = torch.tanh(bc_wtp_head(bc_h))
                            bc_logit_bid = bc_bid_head(bc_h).squeeze(-1)
                        cur_logit_bid, cur_mu = model.actor_heads(t_g[mb], t_o[mb], t_m[mb])
                        kl_loss = nn.functional.mse_loss(cur_mu, bc_mu) + 0.5 * nn.functional.mse_loss(
                            torch.sigmoid(cur_logit_bid), torch.sigmoid(bc_logit_bid)
                        )

                        loss = pg_loss - ent_coef * ent_loss + vf_coef * v_loss + kl_coef * kl_loss
                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                        optimizer.step()

            recent_wr = float(np.mean(ep_wins[-40:])) if ep_wins else 0.0
            recent_rew = float(np.mean(ep_rewards[-40:])) if ep_rewards else 0.0
            rec: dict[str, Any] = {
                "update": update,
                "warmup": is_warmup,
                "train_win_rate": round(recent_wr, 4),
                "train_ep_reward": round(recent_rew, 4),
                "std": round(float(torch.exp(model.log_std).clamp(0.04, 0.25).item()), 4),
                "elapsed_s": round(time.perf_counter() - t_start, 1),
            }

            if update % eval_every == 0 or update == ppo_updates:
                vm = evaluate_attn_policy(
                    model, pool, g_mean, g_std, o_mean, o_std,
                    n_episodes=val_episodes, seed=2000, elite_only=False, ablate_est_wtp=ablate_est_wtp,
                )
                ve = evaluate_attn_policy(
                    model, pool, g_mean, g_std, o_mean, o_std,
                    n_episodes=val_episodes, seed=3000, elite_only=True, ablate_est_wtp=ablate_est_wtp,
                )
                rec["val_mixed"] = vm
                rec["val_elite"] = ve
                metric = _sel_metric(vm, ve)
                marker = ""
                if metric >= best_score:
                    best_score = metric
                    export_attn_policy_npz(
                        model, g_mean, g_std, o_mean, o_std, policy_path, ablate_est_wtp=ablate_est_wtp
                    )
                    torch.save(
                        {
                            "model": model.state_dict(),
                            "g_mean": g_mean,
                            "g_std": g_std,
                            "o_mean": o_mean,
                            "o_std": o_std,
                            "ablate_est_wtp": ablate_est_wtp,
                        },
                        ckpt_path,
                    )
                    marker = " [SAVED BEST]"
                    if not is_warmup:
                        snap_p = league_dir_p / f"snap_{update}.npz"
                        export_attn_policy_npz(
                            model, g_mean, g_std, o_mean, o_std, snap_p, ablate_est_wtp=ablate_est_wtp
                        )
                        league_paths.append(str(snap_p))
                        if len(league_paths) > 4:
                            league_paths = league_paths[-4:]

                tag = " [Warmup]" if is_warmup else ""
                print(
                    f"  PPO {update:>2}/{ppo_updates}{tag}  train_wr={recent_wr*100:5.1f}%  "
                    f"mix_wr={vm['win_rate']*100:5.1f}% ({vm['avg_score']:.0f})  "
                    f"elite_wr={ve['win_rate']*100:5.1f}% ({ve['avg_score']:.0f}, {ve['avg_margin']:+.0f})  "
                    f"std={rec['std']:.3f}  t={rec['elapsed_s']:.0f}s{marker}",
                    flush=True,
                )
            else:
                tag = " [Warmup]" if is_warmup else ""
                print(
                    f"  PPO {update:>2}/{ppo_updates}{tag}  train_wr={recent_wr*100:5.1f}%  "
                    f"ep_rew={recent_rew:+5.3f}  std={rec['std']:.3f}  t={rec['elapsed_s']:.0f}s",
                    flush=True,
                )
            history["updates"].append(rec)

    Path(history_path).parent.mkdir(parents=True, exist_ok=True)
    Path(history_path).write_text(json.dumps(history, indent=2))
    print(f"\nDone in {time.perf_counter() - t_start:.1f}s -> exported {policy_path}", flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description="Train League Set-Attention PPO RLAttentionBidder")
    parser.add_argument("--bc-episodes", type=int, default=80)
    parser.add_argument("--bc-epochs", type=int, default=18)
    parser.add_argument("--ppo-updates", type=int, default=65)
    parser.add_argument("--steps-per-worker", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--critic-warmup-updates", type=int, default=5)
    parser.add_argument("--kl-coef", type=float, default=0.004)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--val-episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--policy-path", type=str, default=str(DEFAULT_ATTN_POLICY_PATH))
    parser.add_argument("--ckpt-path", type=str, default=str(DEFAULT_ATTN_CKPT_PATH))
    parser.add_argument("--history-path", type=str, default=str(DEFAULT_ATTN_HISTORY_PATH))
    parser.add_argument("--league-dir", type=str, default=str(DEFAULT_LEAGUE_DIR))
    args = parser.parse_args()

    register_pta_strategies()
    load_intel()
    pool = load_pool()
    train_league_ppo(
        pool,
        bc_episodes=args.bc_episodes,
        bc_epochs=args.bc_epochs,
        ppo_updates=args.ppo_updates,
        steps_per_worker=args.steps_per_worker,
        workers=args.workers,
        critic_warmup_updates=args.critic_warmup_updates,
        kl_coef=args.kl_coef,
        eval_every=args.eval_every,
        val_episodes=args.val_episodes,
        seed=args.seed,
        policy_path=args.policy_path,
        ckpt_path=args.ckpt_path,
        history_path=args.history_path,
        league_dir=args.league_dir,
    )


if __name__ == "__main__":
    main()
