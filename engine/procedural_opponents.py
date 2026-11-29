"""
engine/procedural_opponents.py
==============================
Disjoint training-only procedural opponent generator (Track 4).

Provides ``ProceduralUtilityBidder`` and ``sample_procedural_opponents()``,
parameterized over a continuous 6D latent utility space plus random franchise
affinities and optional private pool belief perturbations.

STRICT FIREWALL: This module is strictly disjoint from all held-out benchmark
suites and must never import from ``benchmarks/``.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .stochastic import perturb_pool_for_opponent, wrap_agent_private_pool
from .strategies import Manager, StrategyParams

DEFAULT_IPL_FRANCHISES: tuple[str, ...] = (
    "CSK", "MI", "RCB", "KKR", "SRH", "RR", "DC", "PBKS", "GT", "LSG",
)


@dataclass
class ProceduralUtilityParams(StrategyParams):
    """Continuous latent parameters governing a procedural opponent's utility curve."""

    early_set_appetite: float = 1.0     # [0.25, 2.20]: passive early hoarder -> aggressive early buyer
    star_convexity: float = 1.4         # [0.80, 2.60]: linear depth builder -> steep star chaser
    team_stack_weight: float = 0.20     # [0.00, 0.45]: preference boost for 2-3 target franchises
    pace_aggressiveness: float = 1.0    # [0.65, 1.55]: target purse deployment pace across slots
    pass_hurdle_quantile: float = 0.25  # [0.00, 0.65]: willingness to pass below-hurdle lots when mandatory==0
    bid_jitter_sigma: float = 0.10      # [0.03, 0.28]: log-normal valuation jitter
    new_team_premium: float = 1.0       # kept at 1.0; franchise stacking handled explicitly
    preferred_teams: tuple[str, ...] = ()
    seed: int | None = None

    def get_bounds(self) -> list[tuple[float, float]]:
        return [
            (0.25, 2.20),   # early_set_appetite
            (0.80, 2.60),   # star_convexity
            (0.00, 0.45),   # team_stack_weight
            (0.65, 1.55),   # pace_aggressiveness
            (0.00, 0.65),   # pass_hurdle_quantile
            (0.03, 0.28),   # bid_jitter_sigma
            (0.80, 1.50),   # new_team_premium
        ]


@dataclass
class ProceduralUtilityBidder(Manager):
    """
    Training-only parametric opponent sampled from a continuous latent utility manifold.

    Uses ``allow_zero_pass = True`` so below-base-price valuations cleanly pass,
    while strictly respecting mandatory roster slots and purse constraints.
    """

    params: ProceduralUtilityParams = field(default_factory=ProceduralUtilityParams)
    allow_zero_pass: bool = True
    _rng: random.Random = field(init=False, repr=False)
    _preferred_teams: set[str] = field(init=False, default_factory=set, repr=False)

    def __post_init__(self) -> None:
        self.allow_zero_pass = True
        super().__post_init__()

    def reset(self) -> None:
        super().reset()
        self._rng = random.Random(self.params.seed)
        if self.params.preferred_teams:
            self._preferred_teams = set(self.params.preferred_teams)
        else:
            k = self._rng.choice((2, 3))
            self._preferred_teams = set(self._rng.sample(DEFAULT_IPL_FRANCHISES, k))

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots <= 0:
            return 0.0

        p = self.params
        base = float(player.get("base_price", 0.5))
        if self.max_bid < base:
            return 0.0

        pts = float(player.get("projected_points", 50.0))
        role = player.get("role", "BAT")
        team = player.get("ipl_team", "")
        aset = int(player.get("auction_set", 6) or 6)

        pool_by_role = state.get("pool_by_role", {})
        role_pool = pool_by_role.get(role, [])

        # Reference quality in this role (smooth median anchor across remaining supply)
        if role_pool:
            mid_idx = len(role_pool) // 2
            ref_pts = max(30.0, float(role_pool[mid_idx].get("projected_points", 65.0)))
        else:
            ref_pts = 65.0

        agent_states = state.get("agent_states", {})
        total_mand = sum(int(st.get("mandatory", 0)) for st in agent_states.values())
        players_rem = int(state.get("players_remaining", 0))
        in_mandatory_crunch = self.mandatory > 0 and (
            rnd > 1 or players_rem <= max(16, total_mand + 10)
        )

        # Optional-slot pass discipline (and mild early-round filtering when supply is deep)
        if not in_mandatory_crunch and p.pass_hurdle_quantile > 0.0 and role_pool:
            q = max(0.0, min(0.85, float(p.pass_hurdle_quantile)))
            # role_pool is sorted descending by projected_points
            hurdle_idx = min(len(role_pool) - 1, max(0, int(round((1.0 - q) * (len(role_pool) - 1)))))
            hurdle_pts = float(role_pool[hurdle_idx].get("projected_points", 0.0))
            if self.mandatory == 0 and pts < hurdle_pts:
                return 0.0

        # 1. Convex star vs depth quality curve
        qual_ratio = max(0.25, pts / ref_pts)
        qual_mult = qual_ratio ** float(p.star_convexity)

        # 2. Smooth early-set vs late-set appetite curve
        early_factor = max(0.0, min(1.0, (5.5 - aset) / 4.5))
        late_factor = max(0.0, min(1.0, (aset - 5.5) / 6.5))
        if rnd == 1:
            early_mult = max(0.15, 1.0 + (float(p.early_set_appetite) - 1.0) * early_factor)
            late_rebound = (2.25 - min(1.8, float(p.early_set_appetite))) ** (0.35 * late_factor)
            phase_mult = early_mult * late_rebound
        else:
            phase_mult = 1.05

        # 3. Pace aggressiveness & surplus budget deployment
        starting_pace = self.total_purse / max(1, self.max_roster)
        pace_ratio = self.cash_per_slot / max(1e-6, starting_pace)
        base_budget_val = self.cash_per_slot * float(p.pace_aggressiveness) * (max(0.25, pace_ratio) ** 0.30)
        if self.slots > 1 and pace_ratio > 1.25:
            base_budget_val *= min(1.85, pace_ratio ** 0.35)

        wtp = base_budget_val * qual_mult * phase_mult

        # 4. Franchise stacking / diversity preference
        w_stack = max(0.0, float(p.team_stack_weight))
        if team and self._preferred_teams and w_stack > 0.0:
            same_team_cnt = sum(1 for e in self.roster if e["player"].get("ipl_team") == team)
            if team in self._preferred_teams:
                if same_team_cnt == 0:
                    wtp *= 1.0 + w_stack
                elif same_team_cnt == 1:
                    wtp *= 1.0 + 1.5 * w_stack
                elif same_team_cnt >= 3:
                    wtp *= max(0.65, 1.0 - 0.5 * w_stack)
            else:
                wtp *= max(0.75, 1.0 - 0.25 * w_stack)

        # 5. Soft role balance nudge
        role_cnt = self.role_counts.get(role, 0)
        if role_cnt == 0:
            wtp *= 1.15
        elif role_cnt >= 5 and self.mandatory > 0:
            wtp *= 0.72

        # 6. Mean-preserving log-normal bid jitter
        sigma = max(0.0, float(p.bid_jitter_sigma))
        if sigma > 0.0:
            wtp *= math.exp(self._rng.gauss(0.0, sigma) - 0.5 * sigma * sigma)

        # 7. Guarantee mandatory slot completion when supply narrows or in re-entry rounds
        if in_mandatory_crunch:
            mandatory_floor = min(self.max_bid, max(base, self.cash_per_slot * 0.90))
            wtp = max(wtp, mandatory_floor)

        return max(0.0, min(self.max_bid, wtp))


def _coerce_py_rng(rng: random.Random | np.random.Generator | int | None) -> random.Random:
    if isinstance(rng, random.Random):
        return rng
    if isinstance(rng, np.random.Generator):
        return random.Random(int(rng.integers(0, 2**32)))
    if isinstance(rng, int):
        return random.Random(rng)
    return random.Random()


def sample_procedural_opponents(
    rng: random.Random | np.random.Generator | int | None,
    count: int,
    pool: list[dict] | None = None,
    *,
    belief_sigma: float = 0.15,
    team_affinity_sigma: float = 0.08,
    role_affinity_sigma: float = 0.06,
    name_prefix: str = "ProcOpp",
) -> list[ProceduralUtilityBidder]:
    """
    Sample ``count`` procedural opponents with continuous latent utility parameters.

    Args:
        rng: Random source (``random.Random``, ``np.random.Generator``, ``int`` seed, or ``None``).
        count: Number of opponents to generate.
        pool: Optional player pool; when provided and ``belief_sigma > 0``, wraps each
            opponent with an independent mean-preserving private pool view via
            ``perturb_pool_for_opponent`` + ``wrap_agent_private_pool``.
        belief_sigma: Per-player belief noise sigma when ``pool`` is provided.
        team_affinity_sigma: Per-franchise belief noise sigma when ``pool`` is provided.
        role_affinity_sigma: Per-role belief noise sigma when ``pool`` is provided.
        name_prefix: Prefix for unique opponent instance names.
    """
    py_rng = _coerce_py_rng(rng)
    n_opp = max(0, int(count))

    if pool:
        avail_teams = tuple(sorted({p.get("ipl_team", "") for p in pool if p.get("ipl_team")}))
        if len(avail_teams) < 3:
            avail_teams = DEFAULT_IPL_FRANCHISES
    else:
        avail_teams = DEFAULT_IPL_FRANCHISES

    opponents: list[ProceduralUtilityBidder] = []
    for idx in range(n_opp):
        k_teams = py_rng.choice((2, 3))
        pref_teams = tuple(py_rng.sample(avail_teams, min(k_teams, len(avail_teams))))
        params = ProceduralUtilityParams(
            early_set_appetite=py_rng.uniform(0.25, 2.20),
            star_convexity=py_rng.uniform(0.80, 2.60),
            team_stack_weight=py_rng.uniform(0.00, 0.45),
            pace_aggressiveness=py_rng.uniform(0.65, 1.55),
            pass_hurdle_quantile=py_rng.uniform(0.00, 0.65),
            bid_jitter_sigma=py_rng.uniform(0.03, 0.28),
            preferred_teams=pref_teams,
            seed=py_rng.randint(1, 2_000_000_000),
        )
        agent = ProceduralUtilityBidder(name=f"{name_prefix}_{idx}", params=params)
        if pool is not None and belief_sigma > 0.0:
            np_rng = np.random.default_rng(py_rng.randint(1, 2_000_000_000))
            priv_pool = perturb_pool_for_opponent(
                pool,
                np_rng,
                belief_sigma=belief_sigma,
                team_affinity_sigma=team_affinity_sigma,
                role_affinity_sigma=role_affinity_sigma,
            )
            wrap_agent_private_pool(agent, priv_pool)
        opponents.append(agent)

    return opponents
