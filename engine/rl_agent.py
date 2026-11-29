"""
engine/rl_agent.py
==================
Lightweight, pure-NumPy RL policy inference and `RLBidder` strategy class.

Zero `torch` or `gymnasium` dependency at runtime so `main.py` and `server.py`
(/api/advice) stay fast and lean.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .features import extract_attention_obs, extract_signals
from .intel import intel_mult
from .pta_strategies import PTAManager
from .strategies import Manager, StrategyParams

DEFAULT_POLICY_PATH = Path(__file__).resolve().parent.parent / "models" / "rl_ppo_policy.npz"
DEFAULT_ATTN_POLICY_PATH = Path(__file__).resolve().parent.parent / "models" / "rl_attn_policy.npz"

_WEIGHTS_CACHE: dict[tuple[str, float], dict[str, np.ndarray]] = {}


def action_to_wtp(
    action_val: float,
    agent: Manager,
    player: dict,
    *,
    bid_flag: int | None = None,
) -> float:
    """Convert normalized continuous RL action in [-1, 1] (and optional 2-head bid_flag) to WTP in ₹Cr."""
    if agent.slots <= 0:
        return 0.0
    if bid_flag is not None and bid_flag <= 0:
        return 0.0
    a = max(-1.0, min(1.0, float(action_val)))
    if bid_flag is None and a <= -0.92:
        return 0.0
    im = intel_mult(player["player_name"])
    if im == 0.0:
        if getattr(agent, "allow_zero_pass", False) or bid_flag is not None:
            return 0.0
        return float(player.get("base_price", 0.5))
    wtp = agent.cash_per_slot * math.exp(1.8 * a) * im
    if bid_flag is not None:
        floor = float(player.get("base_price", 0.5))
        wtp = max(floor, wtp)
    return min(wtp, agent.max_bid)


def wtp_to_action(wtp: float, agent: Manager) -> float:
    """Inverse mapping from ₹Cr WTP to normalized [-0.95, 0.95] action for BC."""
    if wtp <= 0.05 or agent.cash_per_slot <= 1e-6:
        return -0.95
    val = math.log(max(0.05, wtp) / max(0.5, agent.cash_per_slot)) / 1.8
    return max(-0.95, min(0.95, val))


def load_policy_weights(path: str | Path | None = None) -> Optional[dict[str, np.ndarray]]:
    """Load exported NumPy MLP policy weights, cached by (abspath, mtime)."""
    p_str = os.path.abspath(str(path)) if path is not None else str(DEFAULT_POLICY_PATH)
    try:
        mtime = os.stat(p_str).st_mtime
    except OSError:
        return None
    key = (p_str, mtime)
    cached = _WEIGHTS_CACHE.get(key)
    if cached is not None:
        return cached
    with np.load(p_str) as data:
        weights = {k: np.array(data[k], dtype=np.float32) for k in data.files}
    _WEIGHTS_CACHE[key] = weights
    return weights


def forward_numpy(obs: np.ndarray, weights: dict[str, np.ndarray]) -> float:
    """Pure-NumPy 2-hidden-layer Tanh MLP forward pass matching PyTorch ActorCritic."""
    obs_clip = float(weights["obs_clip"].item()) if "obs_clip" in weights else 10.0
    x = (obs - weights["obs_mean"]) / (weights["obs_std"] + 1e-8)
    x = np.clip(x, -obs_clip, obs_clip)
    h1 = np.tanh(x @ weights["W0"].T + weights["b0"])
    h2 = np.tanh(h1 @ weights["W1"].T + weights["b1"])
    out = np.tanh(h2 @ weights["W2"].T + weights["b2"])
    return float(out[0])


@dataclass
class RLBidderParams(StrategyParams):
    new_team_premium: float = 1.0  # franchise diversity modifier in Manager.bid()

    def get_bounds(self):
        return [(0.8, 1.5)]


@dataclass
class RLBidder(PTAManager):
    """PPO-trained reinforcement learning bidding strategy."""

    params: RLBidderParams
    policy_path: Optional[str | Path] = field(default=None, repr=False)
    allow_zero_pass: bool = True

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots == 0:
            return 0.0
        obs = extract_signals(
            self,
            player,
            state,
            self._market,
            compute_completion=True,
            compute_opp_standing=False,
        ).to_vector()
        weights = load_policy_weights(self.policy_path)
        a = forward_numpy(obs, weights) if weights is not None else 0.0
        return action_to_wtp(a, self, player)


def _encode_attention_numpy(
    global_vec: np.ndarray,
    opp_mat: np.ndarray,
    opp_mask: np.ndarray,
    weights: dict[str, np.ndarray],
) -> np.ndarray:
    """Pure-NumPy set-attention + 2-hidden-layer Tanh trunk returning final hidden state `h2`."""
    obs_clip = float(weights["obs_clip"].item()) if "obs_clip" in weights else 10.0
    gx = (global_vec - weights["g_mean"]) / (weights["g_std"] + 1e-8)
    gx = np.clip(gx, -obs_clip, obs_clip)

    ox = (opp_mat - weights["o_mean"]) / (weights["o_std"] + 1e-8)
    ox = np.clip(ox, -obs_clip, obs_clip)

    e = np.tanh(ox @ weights["W_opp"].T + weights["b_opp"])  # (MAX_OPPONENTS, 32)
    q = gx @ weights["W_q"].T + weights["b_q"]                # (32,)
    d_emb = e.shape[-1]

    if float(opp_mask.sum()) > 0.5:
        scores = (e @ q) / math.sqrt(float(d_emb))
        scores = np.where(opp_mask > 0.5, scores, -1e9)
        w = np.exp(scores - np.max(scores)) * opp_mask
        w_sum = float(w.sum())
        if w_sum > 1e-12:
            w = w / w_sum
        else:
            w = opp_mask / float(opp_mask.sum())
        attn_ctx = w @ e
        e_masked = np.where(opp_mask[:, None] > 0.5, e, -1e9)
        max_pool = np.max(e_masked, axis=0)
    else:
        attn_ctx = np.zeros((d_emb,), dtype=np.float32)
        max_pool = np.zeros((d_emb,), dtype=np.float32)

    fused = np.concatenate([gx, attn_ctx, max_pool]).astype(np.float32)
    h1 = np.tanh(fused @ weights["W0"].T + weights["b0"])
    h2 = np.tanh(h1 @ weights["W1"].T + weights["b1"])
    return h2


def forward_attention_numpy(
    global_vec: np.ndarray,
    opp_mat: np.ndarray,
    opp_mask: np.ndarray,
    weights: dict[str, np.ndarray],
) -> float:
    """Pure-NumPy set-attention + 2-layer Tanh MLP forward pass (continuous WTP head)."""
    h2 = _encode_attention_numpy(global_vec, opp_mat, opp_mask, weights)
    out = np.tanh(h2 @ weights["W2"].T + weights["b2"])
    return float(out[0])


def forward_attention_two_head_numpy(
    global_vec: np.ndarray,
    opp_mat: np.ndarray,
    opp_mask: np.ndarray,
    weights: dict[str, np.ndarray],
) -> tuple[float, float]:
    """Pure-NumPy two-head set-attention forward pass returning `(logit_bid, mu_wtp)`."""
    h2 = _encode_attention_numpy(global_vec, opp_mat, opp_mask, weights)
    mu_wtp = float(np.tanh(h2 @ weights["W2"].T + weights["b2"])[0])
    if "bid_head_w" in weights:
        logit_bid = float((h2 @ weights["bid_head_w"].T + weights["bid_head_b"])[0])
    else:
        logit_bid = 10.0 if mu_wtp > -0.92 else -10.0
    return logit_bid, mu_wtp


@dataclass
class RLAttentionBidderParams(StrategyParams):
    new_team_premium: float = 1.0  # franchise diversity modifier in Manager.bid()

    def get_bounds(self):
        return [(0.8, 1.5)]


@dataclass
class RLAttentionBidder(PTAManager):
    """Set-attention + League PPO reinforcement learning bidding strategy."""

    params: RLAttentionBidderParams
    policy_path: Optional[str | Path] = field(default=None, repr=False)
    allow_zero_pass: bool = True

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots == 0:
            return 0.0
        p = self.policy_path if self.policy_path is not None else DEFAULT_ATTN_POLICY_PATH
        weights = load_policy_weights(p)
        if weights is None:
            return action_to_wtp(0.0, self, player)
        if (
            "W_in_lot" in weights
            or "W_tape" in weights
            or ("g_mean" in weights and weights["g_mean"].shape[0] != 72)
        ):
            from .entity_agent import _evaluate_loaded_policy

            return _evaluate_loaded_policy(self, player, state, weights)
        ablate = bool("ablate_est_wtp" in weights and float(weights["ablate_est_wtp"].item()) > 0.5)
        g_vec, o_mat, o_mask = extract_attention_obs(
            self, player, state, self._market, ablate_est_wtp=ablate
        )
        if "bid_head_w" in weights:
            logit_bid, mu_wtp = forward_attention_two_head_numpy(g_vec, o_mat, o_mask, weights)
            if logit_bid < 0.0:
                return 0.0
            return action_to_wtp(mu_wtp, self, player, bid_flag=1)
        a = forward_attention_numpy(g_vec, o_mat, o_mask, weights)
        return action_to_wtp(a, self, player)
