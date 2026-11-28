"""
engine/stochastic.py
====================
Track 3 — Unbiased auction & season stochasticity (strictly ``p_play = 1.0``).

Provides:
  - ``perturb_pool_for_opponent``: mean-preserving log-normal private player
    beliefs + franchise/role affinities with recomputed per-role VORP.
  - ``stochastic_season_scores``: vectorized NumPy Gamma match-score sampler
    with exact unbiased expectation ``E[X] = mu_i`` and pre-match ``mu_i``-ordered
    C (2.0x) / VC (1.5x) multipliers.
  - ``wrap_agent_private_pool``: lightweight non-mutating bid/sale wrapper giving
    an agent its own private pool view without mutating shared ``pool`` dicts or
    corrupting true post-auction ``season_score()`` evaluation.
"""

from __future__ import annotations

import json
import math
import random
import types
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .strategies import Manager

_DEFAULT_SCHEDULE_PATH = Path(__file__).resolve().parent.parent / "ipl_2025_schedule.json"


def _as_numpy_rng(rng: np.random.Generator | random.Random | int | None) -> np.random.Generator:
    """Coerce a Generator, stdlib Random, integer seed, or None into a NumPy Generator."""
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, random.Random):
        return np.random.default_rng(rng.getrandbits(64))
    return np.random.default_rng(rng)


def perturb_pool_for_opponent(
    pool: list[dict],
    rng: np.random.Generator | random.Random | int | None = None,
    belief_sigma: float = 0.18,
    team_affinity_sigma: float = 0.10,
    role_affinity_sigma: float = 0.08,
) -> list[dict]:
    """
    Return a shallow-copied pool with mean-preserving private beliefs for one opponent.

    Each player's projected points become::

        mu_hat = mu * exp(eps_i - 0.5*s_b^2) * exp(eps_team - 0.5*s_t^2) * exp(eps_role - 0.5*s_r^2)

    so ``E[mu_hat] == mu`` identically while opponents hold distinct player sheets.
    Role ``vorp`` (25th-percentile replacement level per role) is recomputed on
    the perturbed view. Availability/matches (``p_play = 1.0``) are never altered.
    """
    np_rng = _as_numpy_rng(rng)
    s_b = max(0.0, float(belief_sigma))
    s_t = max(0.0, float(team_affinity_sigma))
    s_r = max(0.0, float(role_affinity_sigma))

    teams = sorted({p.get("ipl_team", "") for p in pool})
    roles = sorted({p.get("role", "BAT") for p in pool})

    if s_t > 0.0 and teams:
        z_t = np_rng.normal(0.0, s_t, size=len(teams))
        team_mult = {
            tm: math.exp(float(z) - 0.5 * s_t * s_t) for tm, z in zip(teams, z_t)
        }
    else:
        team_mult = {tm: 1.0 for tm in teams}

    if s_r > 0.0 and roles:
        z_r = np_rng.normal(0.0, s_r, size=len(roles))
        role_mult = {
            rl: math.exp(float(z) - 0.5 * s_r * s_r) for rl, z in zip(roles, z_r)
        }
    else:
        role_mult = {rl: 1.0 for rl in roles}

    n = len(pool)
    if s_b > 0.0 and n > 0:
        z_p = np_rng.normal(0.0, s_b, size=n)
        player_mults = np.exp(z_p - 0.5 * s_b * s_b)
    else:
        player_mults = np.ones(n, dtype=np.float64)

    perturbed: list[dict] = []
    pts_by_role: dict[str, list[float]] = {}
    for idx, orig in enumerate(pool):
        p = dict(orig)
        mu = float(orig["projected_points"])
        role = orig.get("role", "BAT")
        team = orig.get("ipl_team", "")
        mult = float(player_mults[idx]) * team_mult.get(team, 1.0) * role_mult.get(role, 1.0)
        mu_hat = mu * mult
        p["projected_points"] = mu_hat
        perturbed.append(p)
        pts_by_role.setdefault(role, []).append(mu_hat)

    # Recompute per-role Q25 replacement-level VORP on the opponent's private view.
    rep_level: dict[str, float] = {
        role: float(np.quantile(vals, 0.25)) if vals else 50.0
        for role, vals in pts_by_role.items()
    }
    for p in perturbed:
        role = p.get("role", "BAT")
        p["vorp"] = max(0.0, p["projected_points"] - rep_level.get(role, 50.0))

    return perturbed


def _load_schedule(schedule_path: str | Path | None = None) -> list[dict]:
    if schedule_path is not None:
        with open(schedule_path) as f:
            return json.load(f)
    from .strategies import SCHEDULE

    if SCHEDULE:
        return SCHEDULE
    if _DEFAULT_SCHEDULE_PATH.exists():
        with open(_DEFAULT_SCHEDULE_PATH) as f:
            return json.load(f)
    return []


def stochastic_season_scores(
    agents: list["Manager"],
    schedule_path: str | Path | None = None,
    n_seasons: int = 64,
    seed: int | np.random.Generator | None = None,
    *,
    prior_k: float = 6.0,
    prior_cv: float = 0.52,
) -> dict[str, Any]:
    """
    Vectorized NumPy match-by-match season evaluator (strictly ``p_play = 1.0``).

    For each match in ``ipl_2025_schedule.json``, orders each manager's eligible
    roster players (``ipl_team in {team1, team2}``) strictly by pre-match
    ``projected_points`` (``mu_i``) descending to assign ``2.0x`` (C), ``1.5x``
    (VC), and ``1.0x`` (others). Samples realized match points ``X_{k,i,m}``
    from a Gamma distribution with exact mean ``E[X] = mu_i`` and Bayesian-shrunk
    std ``shrunk_sigma_i`` pulling sparse ``std_dev`` toward ``prior_cv * mu_i``.

    Returns a dict with:
      - ``expected_scores``: ``dict[name, float]`` mean across ``K`` draws
      - ``deterministic_scores``: ``dict[name, float]`` exact ``E[score]``
      - ``score_stds``: ``dict[name, float]`` std dev across ``K`` draws
      - ``win_shares``: ``dict[name, float]`` empirical 1st-place shares (sum = 1.0)
      - ``season_matrix``: ``np.ndarray`` of shape ``(len(agents), n_seasons)``
      - ``agent_names``: ``list[str]``
      - ``n_seasons``: ``int``
    """
    k_draws = max(1, int(n_seasons))
    rng = _as_numpy_rng(seed)
    schedule = _load_schedule(schedule_path)
    n_agents = len(agents)
    agent_names = [a.name for a in agents]

    if n_agents == 0:
        return {
            "expected_scores": {},
            "deterministic_scores": {},
            "score_stds": {},
            "win_shares": {},
            "season_matrix": np.zeros((0, k_draws), dtype=np.float64),
            "agent_names": [],
            "n_seasons": k_draws,
        }

    # Build match lookup per team for fast O(matches) indexing.
    team_matches: dict[str, list[int]] = {}
    if schedule:
        for m_idx, match in enumerate(schedule):
            for key in ("team1", "team2"):
                tm = match.get(key)
                if tm:
                    team_matches.setdefault(tm, []).append(m_idx)
        n_matches = len(schedule)
    else:
        # Fallback if no schedule exists: single virtual match containing all players.
        n_matches = 1
        for a in agents:
            for e in a.roster:
                tm = e["player"].get("ipl_team", "__ALL__")
                if tm not in team_matches:
                    team_matches[tm] = [0]

    app_agent: list[int] = []
    app_mult: list[float] = []
    app_mu: list[float] = []
    app_sigma: list[float] = []
    det_scores = np.zeros(n_agents, dtype=np.float64)

    for a_idx, agent in enumerate(agents):
        # Group roster players by match, preserving pre-match projected_points order.
        per_match: dict[int, list[dict]] = {}
        for entry in agent.roster:
            p = entry["player"]
            if schedule:
                m_list = team_matches.get(p.get("ipl_team", ""), ())
            else:
                m_list = (0,)
            for m_idx in m_list:
                per_match.setdefault(m_idx, []).append(p)

        for m_idx in range(n_matches):
            elig = per_match.get(m_idx)
            if not elig:
                continue
            elig.sort(key=lambda x: float(x["projected_points"]), reverse=True)
            for rank, p in enumerate(elig):
                mu = float(p["projected_points"])
                mult = 2.0 if rank == 0 else (1.5 if rank == 1 else 1.0)
                det_scores[a_idx] += mult * mu
                if mu <= 0.0:
                    continue
                matches_played = max(0.0, float(p.get("matches", 0) or 0))
                raw_sigma = float(p.get("std_dev", prior_cv * mu) or (prior_cv * mu))
                if raw_sigma <= 0.0:
                    raw_sigma = prior_cv * mu
                w = matches_played / (matches_played + prior_k) if prior_k > 0.0 else 1.0
                shrunk_sigma = max(1e-4, w * raw_sigma + (1.0 - w) * (prior_cv * mu))

                app_agent.append(a_idx)
                app_mult.append(mult)
                app_mu.append(mu)
                app_sigma.append(shrunk_sigma)

    season_matrix = np.zeros((n_agents, k_draws), dtype=np.float64)
    if app_mu:
        mus = np.asarray(app_mu, dtype=np.float64)
        sigmas = np.asarray(app_sigma, dtype=np.float64)
        mults = np.asarray(app_mult, dtype=np.float64)
        a_idxs = np.asarray(app_agent, dtype=np.int64)

        shapes = (mus / sigmas) ** 2
        scales = (sigmas ** 2) / mus  # exact mean = shape * scale = mu
        draws = rng.gamma(shapes[:, None], scales[:, None], size=(len(mus), k_draws))
        weighted = draws * mults[:, None]
        np.add.at(season_matrix, a_idxs, weighted)

    # Empirical 1st-place win shares across K draws, splitting exact ties evenly.
    col_max = season_matrix.max(axis=0, keepdims=True)
    is_winner = season_matrix >= (col_max - 1e-12)
    tie_counts = is_winner.sum(axis=0, keepdims=True)
    win_matrix = is_winner / np.maximum(1, tie_counts)
    win_shares_arr = win_matrix.mean(axis=1)

    exp_scores_arr = season_matrix.mean(axis=1)
    std_scores_arr = season_matrix.std(axis=1)

    return {
        "expected_scores": {agent_names[i]: float(exp_scores_arr[i]) for i in range(n_agents)},
        "deterministic_scores": {agent_names[i]: float(det_scores[i]) for i in range(n_agents)},
        "score_stds": {agent_names[i]: float(std_scores_arr[i]) for i in range(n_agents)},
        "win_shares": {agent_names[i]: float(win_shares_arr[i]) for i in range(n_agents)},
        "season_matrix": season_matrix,
        "agent_names": agent_names,
        "n_seasons": k_draws,
    }


def wrap_agent_private_pool(agent: "Manager", private_pool: list[dict]) -> None:
    """
    Wrap ``agent.bid`` (and ``on_sale`` / ``on_unsold`` if present) so the agent
    observes only its own ``private_pool`` beliefs during the auction, without
    mutating the shared ``pool`` or distorting true ``agent.roster`` for
    post-auction ``season_score()`` / ``stochastic_season_scores()``.
    """
    from operator import itemgetter
    private_map: dict[str, dict] = {p["player_name"]: p for p in private_pool}
    original_bid = agent.bid.__func__  # type: ignore[attr-defined]
    _get_pts = itemgetter("projected_points")

    def _private_state(state: dict) -> dict:
        orig_pbr = state.get("pool_by_role", {})
        priv_pbr: dict[str, list[dict]] = {}
        rem_vorp = 0.0
        for role, plist in orig_pbr.items():
            mapped = [private_map.get(p["player_name"], p) for p in plist]
            mapped.sort(key=_get_pts, reverse=True)
            priv_pbr[role] = mapped
            for p in mapped:
                rem_vorp += p.get("vorp", 0.0)

        orig_agents = state.get("agent_states", {})
        avail = 0.0
        priv_agents: dict[str, dict] = {}
        for nm, st in orig_agents.items():
            mand = st.get("mandatory", 0)
            avail += max(0.0, st.get("purse", 0.0) - (mand - 1 if mand > 1 else 0))
            rps = st.get("roster_players")
            if rps:
                st_copy = dict(st)
                st_copy["roster_players"] = [private_map.get(rp["player_name"], rp) for rp in rps]
                priv_agents[nm] = st_copy
            else:
                priv_agents[nm] = st

        priv_state = dict(state)
        priv_state["pool_by_role"] = priv_pbr
        priv_state["agent_states"] = priv_agents
        priv_state["cr_per_vorp"] = avail / rem_vorp if rem_vorp > 0 else 0.0
        return priv_state

    def _wrapped_bid(self: "Manager", player: dict, state: dict, rnd: int) -> float:
        priv_player = private_map.get(player["player_name"], player)
        priv_state = _private_state(state)
        orig_roster = self.roster
        self.roster = [
            {
                "player": private_map.get(e["player"]["player_name"], e["player"]),
                "price": e["price"],
            }
            for e in orig_roster
        ]
        try:
            return original_bid(self, priv_player, priv_state, rnd)
        finally:
            self.roster = orig_roster

    agent.bid = types.MethodType(_wrapped_bid, agent)

    if hasattr(agent, "on_sale"):
        original_on_sale = agent.on_sale.__func__  # type: ignore[attr-defined]

        def _wrapped_on_sale(
            self: "Manager",
            player: dict,
            price: float,
            buyer: str,
            cr_per_vorp: float,
        ) -> None:
            priv_player = private_map.get(player["player_name"], player)
            return original_on_sale(self, priv_player, price, buyer, cr_per_vorp)

        agent.on_sale = types.MethodType(_wrapped_on_sale, agent)

    if hasattr(agent, "on_unsold"):
        original_on_unsold = agent.on_unsold.__func__  # type: ignore[attr-defined]

        def _wrapped_on_unsold(self: "Manager", player: dict) -> None:
            priv_player = private_map.get(player["player_name"], player)
            return original_on_unsold(self, priv_player)

        agent.on_unsold = types.MethodType(_wrapped_on_unsold, agent)
