"""
engine/entity_agent.py
======================
Pure-NumPy Track 4 & Track 5 bidding strategies (zero runtime `torch` import):
  - `CleanSignalsBidder`         (Option A: de-leaked globals + surplus signals + opp attention)
  - `HybridEntityBidder`         (Option B: ScheduleIndex + Pool/Opp/SalesTape cross-attention)
  - `EntityTransformerBidder`    (Option C: 2-layer Set Transformer over 5 raw entity sets)
  - `AutoResearchChampionBidder` (loads `models/autoresearch_best.npz`, dispatches by `arch_id`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from .features import get_schedule_index
from .intel import intel_mult
from .pta_strategies import PTAManager
from .representations import (
    extract_option_a_obs,
    extract_option_b_obs,
    extract_option_c_obs,
    forward_option_a_numpy,
    forward_option_b_numpy,
    forward_option_c_numpy,
)
from .rl_agent import action_to_wtp, load_policy_weights
from .strategies import STRATEGY_REGISTRY, StrategyParams

_MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
DEFAULT_OPTION_A_PATH = _MODELS_DIR / "option_a_clean.npz"
DEFAULT_OPTION_B_PATH = _MODELS_DIR / "option_b_hybrid.npz"
DEFAULT_OPTION_C_PATH = _MODELS_DIR / "option_c_entity.npz"
DEFAULT_AUTORESEARCH_BEST_PATH = _MODELS_DIR / "autoresearch_best.npz"


def _infer_arch_id(weights: dict[str, np.ndarray]) -> int:
    """Return 0 (Option A), 1 (Option B), or 2 (Option C) from exported float32 weights."""
    if "arch_id" in weights:
        return int(round(float(weights["arch_id"].item())))
    if "W_in_lot" in weights:
        return 2
    if "W_tape" in weights or "W_pool" in weights:
        return 1
    return 0


def _evaluate_loaded_policy(
    agent: PTAManager,
    player: dict,
    state: dict,
    weights: dict[str, np.ndarray],
    *,
    rnd: int = 1,
    force_arch: int | None = None,
) -> float:
    arch = _infer_arch_id(weights) if force_arch is None else force_arch
    ablate = (
        bool(float(weights["ablate_est_wtp"].item()) > 0.5)
        if "ablate_est_wtp" in weights
        else True
    )
    sched_idx = get_schedule_index()

    if arch == 2:
        obs_c = extract_option_c_obs(agent, player, state, agent._market, schedule_idx=sched_idx)
        logit_bid, mu_wtp = forward_option_c_numpy(obs_c, weights)
    elif arch == 1:
        obs_b = extract_option_b_obs(
            agent, player, state, agent._market, schedule_idx=sched_idx, ablate_est_wtp=ablate
        )
        logit_bid, mu_wtp = forward_option_b_numpy(obs_b, weights)
    else:
        gv, om, mk = extract_option_a_obs(
            agent, player, state, agent._market, schedule_idx=sched_idx, ablate_est_wtp=ablate
        )
        logit_bid, mu_wtp = forward_option_a_numpy(gv, om, mk, weights)

    if "surplus_gate_bias" in weights:
        coef = float(weights["surplus_gate_bias"].item())
        if coef != 0.0:
            starting_pace = agent.total_purse / max(1, agent.max_roster)
            cps_excess = max(0.0, (agent.cash_per_slot / max(0.5, starting_pace)) - 1.0)
            logit_bid += coef * cps_excess

    # Hard legality guard: never fail min_roster or mandatory role requirements
    base_price = float(player.get("base_price", 0.5))
    role = player.get("role", "BAT")
    missing_roles = [
        r for r in ("BAT", "BOWL", "AR", "WK") if agent.role_counts.get(r, 0) == 0
    ]
    if agent.slots <= len(missing_roles) and missing_roles and role not in missing_roles:
        return 0.0

    im = intel_mult(player["player_name"])
    must_fill = False
    if agent.mandatory > 0 and im > 0.0 and agent.max_bid >= base_price:
        role_pool = state.get("pool_by_role", {}).get(role, [])
        total_mand = sum(
            int(st.get("mandatory", 0)) for st in state.get("agent_states", {}).values()
        )
        rem_n = int(state.get("players_remaining", 0))
        if (
            rnd > 1
            or rem_n <= total_mand + 2
            or (role in missing_roles and len(role_pool) <= 3)
        ):
            must_fill = True

    if logit_bid < 0.0 and not must_fill:
        return 0.0

    wtp = action_to_wtp(mu_wtp, agent, player, bid_flag=1)
    if must_fill:
        wtp = max(wtp, min(agent.max_bid, max(base_price, agent.cash_per_slot * 0.85)))
    return wtp


@dataclass
class CleanSignalsBidderParams(StrategyParams):
    new_team_premium: float = 1.0

    def get_bounds(self):
        return [(0.8, 1.5)]


@dataclass
class CleanSignalsBidder(PTAManager):
    """Track 4 Option A: de-leaked global + surplus-regime signals + opponent set attention."""

    params: CleanSignalsBidderParams
    policy_path: Optional[str | Path] = field(default=None, repr=False)
    allow_zero_pass: bool = True

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots == 0:
            return 0.0
        p = self.policy_path if self.policy_path is not None else DEFAULT_OPTION_A_PATH
        weights = load_policy_weights(p)
        if weights is None:
            return action_to_wtp(0.0, self, player)
        return _evaluate_loaded_policy(self, player, state, weights, rnd=rnd, force_arch=0)


@dataclass
class HybridEntityBidderParams(StrategyParams):
    new_team_premium: float = 1.0

    def get_bounds(self):
        return [(0.8, 1.5)]


@dataclass
class HybridEntityBidder(PTAManager):
    """Track 4 Option B: ScheduleIndex + multi-set cross-attention (Pool, Opponents, SalesTape)."""

    params: HybridEntityBidderParams
    policy_path: Optional[str | Path] = field(default=None, repr=False)
    allow_zero_pass: bool = True

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots == 0:
            return 0.0
        p = self.policy_path if self.policy_path is not None else DEFAULT_OPTION_B_PATH
        weights = load_policy_weights(p)
        if weights is None:
            return action_to_wtp(0.0, self, player)
        return _evaluate_loaded_policy(self, player, state, weights, rnd=rnd, force_arch=1)


@dataclass
class EntityTransformerBidderParams(StrategyParams):
    new_team_premium: float = 1.0

    def get_bounds(self):
        return [(0.8, 1.5)]


@dataclass
class EntityTransformerBidder(PTAManager):
    """Track 4 Option C: lightweight 2-layer Set Transformer over 5 raw entity sets."""

    params: EntityTransformerBidderParams
    policy_path: Optional[str | Path] = field(default=None, repr=False)
    allow_zero_pass: bool = True

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots == 0:
            return 0.0
        p = self.policy_path if self.policy_path is not None else DEFAULT_OPTION_C_PATH
        weights = load_policy_weights(p)
        if weights is None:
            return action_to_wtp(0.0, self, player)
        return _evaluate_loaded_policy(self, player, state, weights, rnd=rnd, force_arch=2)


@dataclass
class AutoResearchChampionBidderParams(StrategyParams):
    new_team_premium: float = 1.0

    def get_bounds(self):
        return [(0.8, 1.5)]


@dataclass
class AutoResearchChampionBidder(PTAManager):
    """Track 5 winning AutoResearch champion policy (auto-dispatches Option A/B/C)."""

    params: AutoResearchChampionBidderParams
    policy_path: Optional[str | Path] = field(default=None, repr=False)
    allow_zero_pass: bool = True

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots == 0:
            return 0.0
        p = self.policy_path if self.policy_path is not None else DEFAULT_AUTORESEARCH_BEST_PATH
        weights = load_policy_weights(p)
        if weights is None:
            return action_to_wtp(0.0, self, player)
        return _evaluate_loaded_policy(self, player, state, weights, rnd=rnd, force_arch=None)


def register_entity_strategies() -> None:
    """Register Track 4 & Track 5 entity strategies in STRATEGY_REGISTRY."""
    STRATEGY_REGISTRY["CleanSignalsBidder"] = (
        CleanSignalsBidder,
        CleanSignalsBidderParams,
    )
    STRATEGY_REGISTRY["HybridEntityBidder"] = (
        HybridEntityBidder,
        HybridEntityBidderParams,
    )
    STRATEGY_REGISTRY["EntityTransformerBidder"] = (
        EntityTransformerBidder,
        EntityTransformerBidderParams,
    )
    STRATEGY_REGISTRY["AutoResearchChampionBidder"] = (
        AutoResearchChampionBidder,
        AutoResearchChampionBidderParams,
    )
