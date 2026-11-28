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
from torch.distributions import Normal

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
    wtp_to_action,
)
from .rl_env import _ELITE_OPPONENTS, _RLPlaceholderAgent, _RLPlaceholderParams
from .simulation import _wrap_marquee_pressure
from .strategies import STRATEGY_REGISTRY, instantiate

DEFAULT_ATTN_CKPT_PATH = Path(__file__).resolve().parent.parent / "models" / "rl_attn_checkpoint.pt"
DEFAULT_ATTN_HISTORY_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "rl_attn_training_history.json"
DEFAULT_LEAGUE_DIR = Path(__file__).resolve().parent.parent / "models" / "league"

_WORKER_INITIALIZED = False


class AttentionActorCritic(nn.Module):
    """Set-Attention Actor-Critic matching `forward_attention_numpy`."""

    def __init__(
        self,
        global_dim: int = ATTN_GLOBAL_DIM,
        opp_dim: int = OPP_FEATURE_DIM,
        emb_dim: int = 32,
        hidden_dim: int = 128,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        # Actor encoder + MLP
        self.opp_enc = nn.Linear(opp_dim, emb_dim)
        self.query_proj = nn.Linear(global_dim, emb_dim)
        self.actor_mlp = nn.Sequential(
            nn.Linear(global_dim + 2 * emb_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )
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
        for net in (self.actor_mlp, self.critic_mlp):
            for m in net:
                if isinstance(m, nn.Linear):
                    nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                    nn.init.zeros_(m.bias)
        nn.init.orthogonal_(self.actor_mlp[-1].weight, gain=0.01)
        nn.init.orthogonal_(self.critic_mlp[-1].weight, gain=1.0)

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

    def actor_mean(
        self, gx: torch.Tensor, ox: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        fused = self._encode_set(gx, ox, mask, self.opp_enc, self.query_proj)
        return torch.tanh(self.actor_mlp(fused))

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
        action: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = self.actor_mean(gx, ox, mask)
        std = torch.exp(self.log_std).clamp(0.04, 0.25).expand_as(mu)
        dist = Normal(mu, std)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        value = self.get_value(gx, ox, mask)
        return action, log_prob, entropy, value


def build_attn_weights_dict(
    model: AttentionActorCritic,
    g_mean: np.ndarray,
    g_std: np.ndarray,
    o_mean: np.ndarray,
    o_std: np.ndarray,
    obs_clip: float = 10.0,
) -> dict[str, np.ndarray]:
    """Pack actor attention weights + normalization stats into a float32 dict."""
    linears = [m for m in model.actor_mlp if isinstance(m, nn.Linear)]
    payload: dict[str, np.ndarray] = {
        "g_mean": np.asarray(g_mean, dtype=np.float32),
        "g_std": np.asarray(g_std, dtype=np.float32),
        "o_mean": np.asarray(o_mean, dtype=np.float32),
        "o_std": np.asarray(o_std, dtype=np.float32),
        "obs_clip": np.asarray([obs_clip], dtype=np.float32),
        "W_opp": model.opp_enc.weight.detach().cpu().numpy().astype(np.float32),
        "b_opp": model.opp_enc.bias.detach().cpu().numpy().astype(np.float32),
        "W_q": model.query_proj.weight.detach().cpu().numpy().astype(np.float32),
        "b_q": model.query_proj.bias.detach().cpu().numpy().astype(np.float32),
    }
    for idx, layer in enumerate(linears):
        payload[f"W{idx}"] = layer.weight.detach().cpu().numpy().astype(np.float32)
        payload[f"b{idx}"] = layer.bias.detach().cpu().numpy().astype(np.float32)
    return payload


def export_attn_policy_npz(
    model: AttentionActorCritic,
    g_mean: np.ndarray,
    g_std: np.ndarray,
    o_mean: np.ndarray,
    o_std: np.ndarray,
    path: str | Path = DEFAULT_ATTN_POLICY_PATH,
    obs_clip: float = 10.0,
) -> Path:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_attn_weights_dict(model, g_mean, g_std, o_mean, o_std, obs_clip=obs_clip)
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
    ):
        self.base_pool = [p.copy() for p in pool]
        self.league_paths = list(league_paths or [])
        self.proj_noise_std = proj_noise_std
        self.fixed_opponents = fixed_opponents
        self.fixed_marquee_pressure = fixed_marquee_pressure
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
        if mode_r < 0.40:
            # Mode 1 (40%): Elite 6-Way H2H / Tough Tables + League snapshots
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
            mp = 1.0 if random.random() < 0.5 else random.uniform(1.1, 1.45)
        elif mode_r < 0.75:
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
            mp = 1.0 if random.random() < 0.5 else random.uniform(1.0, 1.4)
        else:
            # Mode 3 (25%): High-Marquee-Pressure Variable Tables
            fs = random.randint(6, 10)
            n_opps = fs - 1
            chosen = random.sample(self.non_rl_pool, min(n_opps, len(self.non_rl_pool)))
            opps = [instantiate(nm, evolved=True) for nm in chosen]
            mp = random.uniform(1.2, 1.6)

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
                    self._rl_agent, player, state, self._rl_agent._market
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

        self._current_lots = order_pool(self._build_episode_pool())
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
        self, action_val: float
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray], float, bool, dict[str, Any]]:
        assert self._pending_player is not None and self._pending_state is not None
        rl_wtp = action_to_wtp(action_val, self._rl_agent, self._pending_player)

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

        my_score = self._rl_agent.season_score()
        opp_scores = [a.season_score() for a in self._opp_agents]
        best_opp = max(opp_scores) if opp_scores else my_score
        mean_opp = sum(opp_scores) / len(opp_scores) if opp_scores else my_score
        won = 1.0 if my_score >= best_opp else 0.0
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
            "won": bool(won),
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

    pool, weights, std_val, n_steps, league_paths, seed = task_args
    random.seed(seed)
    rng = np.random.default_rng(seed)

    g_mean = weights["g_mean"]
    g_std = weights["g_std"]
    o_mean = weights["o_mean"]
    o_std = weights["o_std"]
    obs_clip = float(weights["obs_clip"].item())

    env = AttentionAuctionEnv(pool, league_paths=league_paths, proj_noise_std=0.03)
    g_vec, o_mat, mask = env.reset()

    b_g = np.zeros((n_steps, ATTN_GLOBAL_DIM), dtype=np.float32)
    b_o = np.zeros((n_steps, MAX_OPPONENTS, OPP_FEATURE_DIM), dtype=np.float32)
    b_m = np.zeros((n_steps, MAX_OPPONENTS), dtype=np.float32)
    b_acts = np.zeros((n_steps, 1), dtype=np.float32)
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

        mu = forward_attention_numpy(g_vec, o_mat, mask, weights)
        act_raw = float(mu + rng.normal(0.0, std_val))
        act_clipped = max(-1.0, min(1.0, act_raw))

        (next_g, next_o, next_m), rew, done, info = env.step(act_clipped)
        b_acts[step, 0] = act_raw
        b_rew[step] = rew
        b_done[step] = 1.0 if done else 0.0
        cur_rew += rew

        if done:
            ep_wins.append(1.0 if info.get("won") else 0.0)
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
    pool: list[dict], episodes: int = 80, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Collect (global, opp, mask, action) pairs from evolved ShadowPriceBidder."""
    rng = random.Random(seed)
    opp_choices = [nm for nm in STRATEGY_REGISTRY if nm not in ("RLBidder", "RLAttentionBidder")]

    g_list: list[np.ndarray] = []
    o_list: list[np.ndarray] = []
    m_list: list[np.ndarray] = []
    a_list: list[float] = []

    for ep in range(episodes):
        teacher = instantiate("ShadowPriceBidder", evolved=True)
        orig_wtp = teacher.willingness_to_pay

        def _rec_wtp(self_agent, player: dict, state: dict, rnd: int) -> float:
            raw_wtp = orig_wtp(player, state, rnd)
            if self_agent.slots > 0 and self_agent.max_bid >= player.get("base_price", 0.5):
                gv, om, mk = extract_attention_obs(
                    self_agent, player, state, self_agent._market
                )
                g_list.append(gv)
                o_list.append(om)
                m_list.append(mk)
                a_list.append(wtp_to_action(raw_wtp, self_agent))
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
            if rng.random() < 0.5:
                mp = rng.uniform(1.0, 1.5)
                for opp in opps:
                    if not isinstance(opp, PTAManager):
                        _wrap_marquee_pressure(opp, mp)

        run_auction([p.copy() for p in pool], [teacher] + opps, verbose=False)

    return (
        np.asarray(g_list, dtype=np.float32),
        np.asarray(o_list, dtype=np.float32),
        np.asarray(m_list, dtype=np.float32),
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
                act = float(
                    model.actor_mean(
                        torch.from_numpy(gx).unsqueeze(0),
                        torch.from_numpy(ox).unsqueeze(0),
                        torch.from_numpy(mk).unsqueeze(0),
                    ).item()
                )
                (gv, om, mk), _, done, info = env.step(act)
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
    policy_path: str | Path = DEFAULT_ATTN_POLICY_PATH,
    ckpt_path: str | Path = DEFAULT_ATTN_CKPT_PATH,
    history_path: str | Path = DEFAULT_ATTN_HISTORY_PATH,
    league_dir: str | Path = DEFAULT_LEAGUE_DIR,
) -> dict:
    """Train RLAttentionBidder via Sharp BC + Parallel League Self-Play PPO."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    t_start = time.perf_counter()
    print(f"[Stage A] Collecting sharp ShadowPriceBidder BC dataset ({bc_episodes} episodes) …", flush=True)
    g_raw, o_raw, m_raw, a_raw = collect_sharp_bc_dataset(pool, episodes=bc_episodes, seed=seed)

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
    print(f"  Collected {len(g_raw)} samples in {time.perf_counter() - t_start:.1f}s", flush=True)

    model = AttentionActorCritic()
    actor_params = (
        list(model.opp_enc.parameters())
        + list(model.query_proj.parameters())
        + list(model.actor_mlp.parameters())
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
        losses = []
        for start in range(0, n_bc, bc_batch):
            idx = perm[start: start + bc_batch]
            pred = model.actor_mean(
                torch.from_numpy(g_norm[idx]),
                torch.from_numpy(o_norm[idx]),
                torch.from_numpy(m_raw[idx]),
            )
            loss = nn.functional.smooth_l1_loss(pred, torch.from_numpy(a_raw[idx]), beta=0.1)
            bc_opt.zero_grad()
            loss.backward()
            bc_opt.step()
            losses.append(float(loss.item()))
        if (ep + 1) % 6 == 0 or ep == bc_epochs - 1:
            print(f"  BC epoch {ep+1:>2}/{bc_epochs}  huber={np.mean(losses):.5f}", flush=True)

    val_mix0 = evaluate_attn_policy(
        model, pool, g_mean, g_std, o_mean, o_std, n_episodes=val_episodes, seed=2000, elite_only=False
    )
    val_el0 = evaluate_attn_policy(
        model, pool, g_mean, g_std, o_mean, o_std, n_episodes=val_episodes, seed=3000, elite_only=True
    )
    print(
        f"[Eval @ BC] mixed_wr={val_mix0['win_rate']*100:.1f}% ({val_mix0['avg_score']:.0f}) | "
        f"elite_h2h_wr={val_el0['win_rate']*100:.1f}% ({val_el0['avg_score']:.0f}, margin={val_el0['avg_margin']:+.0f})",
        flush=True,
    )

    def _sel_metric(vm: dict[str, float], ve: dict[str, float]) -> float:
        return 0.45 * vm["win_rate"] + 0.55 * ve["win_rate"] + 0.05 * (ve["avg_score"] / 40000.0)

    best_score = _sel_metric(val_mix0, val_el0)
    export_attn_policy_npz(model, g_mean, g_std, o_mean, o_std, policy_path)
    Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"model": model.state_dict(), "g_mean": g_mean, "g_std": g_std, "o_mean": o_mean, "o_std": o_std},
        ckpt_path,
    )

    league_dir_p = Path(league_dir)
    league_dir_p.mkdir(parents=True, exist_ok=True)
    init_snap = league_dir_p / "snap_0.npz"
    export_attn_policy_npz(model, g_mean, g_std, o_mean, o_std, init_snap)
    league_paths: list[str] = [str(init_snap)]

    # Frozen BC anchor
    bc_opp_enc = copy.deepcopy(model.opp_enc).eval()
    bc_query_proj = copy.deepcopy(model.query_proj).eval()
    bc_actor_mlp = copy.deepcopy(model.actor_mlp).eval()
    for mod in (bc_opp_enc, bc_query_proj, bc_actor_mlp):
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

    history: dict = {"bc_eval": {"mixed": val_mix0, "elite": val_el0}, "updates": []}
    ep_wins: list[float] = []
    ep_rewards: list[float] = []

    print(
        f"\n[Stage B] Parallel League PPO ({ppo_updates} updates × {workers} workers × {steps_per_worker} steps) …",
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

            weights_dict = build_attn_weights_dict(model, g_mean, g_std, o_mean, o_std)
            std_val = float(torch.exp(model.log_std).clamp(0.04, 0.25).item())

            tasks = [
                (pool, weights_dict, std_val, steps_per_worker, league_paths, seed * 1000 + update * 10 + w)
                for w in range(workers)
            ]
            worker_results = list(executor.map(_collect_worker_rollout, tasks))

            # Compute exact log_probs, values, and GAE per worker trajectory
            all_g, all_o, all_m, all_acts, all_logp, all_adv, all_ret = [], [], [], [], [], [], []
            with torch.no_grad():
                for wr in worker_results:
                    ep_wins.extend(wr["ep_wins"])
                    ep_rewards.extend(wr["ep_rewards"])

                    tg = torch.from_numpy(wr["g"])
                    to = torch.from_numpy(wr["o"])
                    tm = torch.from_numpy(wr["m"])
                    ta = torch.from_numpy(wr["acts"])
                    _, logp, _, vals = model.get_action_and_value(tg, to, tm, ta)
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
                    all_acts.append(wr["acts"])
                    all_logp.append(logp.numpy())
                    all_adv.append(adv)
                    all_ret.append(ret)

            t_g = torch.from_numpy(np.concatenate(all_g, axis=0))
            t_o = torch.from_numpy(np.concatenate(all_o, axis=0))
            t_m = torch.from_numpy(np.concatenate(all_m, axis=0))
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
                        _, new_logp, entropy, new_val = model.get_action_and_value(
                            t_g[mb], t_o[mb], t_m[mb], t_acts[mb]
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
                            bc_mu = torch.tanh(bc_actor_mlp(bc_fused))
                        cur_mu = model.actor_mean(t_g[mb], t_o[mb], t_m[mb])
                        kl_loss = nn.functional.mse_loss(cur_mu, bc_mu)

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
                    n_episodes=val_episodes, seed=2000, elite_only=False,
                )
                ve = evaluate_attn_policy(
                    model, pool, g_mean, g_std, o_mean, o_std,
                    n_episodes=val_episodes, seed=3000, elite_only=True,
                )
                rec["val_mixed"] = vm
                rec["val_elite"] = ve
                metric = _sel_metric(vm, ve)
                marker = ""
                if metric >= best_score:
                    best_score = metric
                    export_attn_policy_npz(model, g_mean, g_std, o_mean, o_std, policy_path)
                    torch.save(
                        {"model": model.state_dict(), "g_mean": g_mean, "g_std": g_std, "o_mean": o_mean, "o_std": o_std},
                        ckpt_path,
                    )
                    marker = " [SAVED BEST]"
                    if not is_warmup:
                        snap_p = league_dir_p / f"snap_{update}.npz"
                        export_attn_policy_npz(model, g_mean, g_std, o_mean, o_std, snap_p)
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
    )


if __name__ == "__main__":
    main()
