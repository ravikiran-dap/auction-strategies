"""
engine/rl_env.py
================
Gymnasium reinforcement learning environment wrapping `engine/auction.py`
lot-by-lot via `resolve_lot()`.

Zero duplicated auction logic: `AuctionEnv` shares `order_pool`, `build_state`,
and `resolve_lot` directly with `run_auction()`.
"""

from __future__ import annotations

import math
import random
from typing import Any, Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from .auction import MIN_BID, build_state, resolve_lot
from .features import FEATURE_NAMES, extract_signals
from .pool import order_pool
from .pta_strategies import PTAManager
from .simulation import _wrap_marquee_pressure
from .strategies import STRATEGY_REGISTRY, StrategyParams, instantiate

_ELITE_OPPONENTS = (
    "AdaptiveRecoveryManager",
    "ShadowPriceBidder",
    "DynamicMaximizer",
    "PositionalArbitrageur",
    "FieldAwareAdaptor",
)


class _RLPlaceholderParams(StrategyParams):
    def get_bounds(self):
        return []


class _RLPlaceholderAgent(PTAManager):
    """Holds purse, roster, MarketAnalyzer, and SquadBuilder state for the RL seat."""

    allow_zero_pass: bool = True

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        return 0.0


class AuctionEnv(gym.Env):
    """Single-agent Gymnasium environment for IPL fantasy auction bidding."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        pool: list[dict],
        *,
        field_size: int | tuple[int, int] = (6, 10),
        marquee_pressure: float | tuple[float, float] = (1.0, 1.5),
        tough_table_prob: float = 0.45,
        proj_noise_std: float = 0.04,
        evolved_opponents: bool = True,
        opponent_pool: list[str] | None = None,
    ):
        super().__init__()
        self.base_pool = [p.copy() for p in pool]
        self.field_size = field_size
        self.marquee_pressure = marquee_pressure
        self.tough_table_prob = tough_table_prob
        self.proj_noise_std = proj_noise_std
        self.evolved_opponents = evolved_opponents

        if opponent_pool is not None:
            self.opponent_pool = [nm for nm in opponent_pool if nm != "RLBidder"]
        else:
            self.opponent_pool = [nm for nm in STRATEGY_REGISTRY if nm != "RLBidder"]

        self.observation_space = spaces.Box(
            low=-5.0,
            high=5.0,
            shape=(len(FEATURE_NAMES),),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(1,),
            dtype=np.float32,
        )

        # Episode state
        self._rl_agent: _RLPlaceholderAgent = _RLPlaceholderAgent(
            name="RLBidder", params=_RLPlaceholderParams()
        )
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
        if isinstance(self.field_size, tuple):
            fs = random.randint(self.field_size[0], self.field_size[1])
        else:
            fs = int(self.field_size)
        n_opps = min(max(1, fs - 1), len(self.opponent_pool))

        if random.random() < self.tough_table_prob:
            elite_avail = [nm for nm in _ELITE_OPPONENTS if nm in self.opponent_pool]
            n_elite = min(n_opps, len(elite_avail), random.randint(2, 3))
            chosen = random.sample(elite_avail, n_elite) if n_elite > 0 else []
            rest_pool = [nm for nm in self.opponent_pool if nm not in chosen]
            chosen.extend(random.sample(rest_pool, min(n_opps - len(chosen), len(rest_pool))))
            random.shuffle(chosen)
        else:
            chosen = random.sample(self.opponent_pool, n_opps)

        opps = [
            instantiate(nm, evolved=self.evolved_opponents)
            for nm in chosen
        ]

        if isinstance(self.marquee_pressure, tuple):
            mp = 1.0 if random.random() < 0.5 else random.uniform(self.marquee_pressure[0], self.marquee_pressure[1])
        else:
            mp = float(self.marquee_pressure)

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

    def _advance_until_decision(self) -> Optional[np.ndarray]:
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
                sig = extract_signals(
                    self._rl_agent,
                    player,
                    state,
                    self._rl_agent._market,
                    compute_completion=True,
                    compute_opp_standing=False,
                )
                return sig.to_vector()

            # RL agent cannot bid on this lot — auto-resolve among active opponents
            sold, returned_players, _ = resolve_lot(
                player, self._agents, state, self._rnd, verbose=False
            )
            if sold:
                self._bought += 1
                self._lot_pool.extend(returned_players)
            else:
                self._unsold.append(player)
            self._idx += 1

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            random.seed(seed)

        self._rl_agent = _RLPlaceholderAgent(
            name="RLBidder", params=_RLPlaceholderParams()
        )
        self._opp_agents = self._sample_opponents()
        self._agents = [self._rl_agent] + self._opp_agents
        for a in self._agents:
            a.reset()

        ep_pool = self._build_episode_pool()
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
            obs = np.zeros(len(FEATURE_NAMES), dtype=np.float32)
        return obs, {"field_size": len(self._agents)}

    def step(
        self, action: np.ndarray | float
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        from .rl_agent import action_to_wtp

        if self._pending_player is None or self._pending_state is None:
            raise RuntimeError("step() called when no lot is pending (call reset() first).")

        act_arr = np.asarray(action, dtype=np.float32).reshape(-1)
        action_val = float(act_arr[0]) if act_arr.size > 0 else 0.0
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
            return next_obs, float(reward), False, False, {}

        # Episode terminated — compute terminal ranking and margin reward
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
        margin_best = max(-2.0, min(2.0, (my_score - best_opp) / 4000.0))
        margin_mean = max(-2.0, min(2.0, (my_score - mean_opp) / 4000.0))
        roster_pen = 1.0 * max(0, self._rl_agent.min_roster - len(self._rl_agent.roster))

        reward += (
            1.5 * won
            + 0.8 * rank_frac
            + 0.6 * margin_best
            + 0.4 * margin_mean
            - roster_pen
        )

        info = {
            "won": bool(won),
            "my_score": my_score,
            "best_opp_score": best_opp,
            "purse_remaining": self._rl_agent.purse,
            "roster_size": len(self._rl_agent.roster),
            "fire_sales": self._fire_sales,
            "field_size": len(self._agents),
        }
        return np.zeros(len(FEATURE_NAMES), dtype=np.float32), float(reward), True, False, info
