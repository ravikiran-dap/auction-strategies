"""
engine/features.py
==================
Unified, fast state & signal extraction layer shared by PTA/heuristic
strategies and RL agents.

Guarantees sim-to-real parity: every signal depends solely on `(agent, player,
state, market, schedule)` which are identically populated by `engine/auction.py`
and `server.py` (`/api/advice`, `/api/advice/sold`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import numpy as np

from .market import _resolve_vorp

if TYPE_CHECKING:
    from .market import MarketAnalyzer
    from .strategies import Manager

_ROLE_MIN = {"BAT": 1, "BOWL": 1, "AR": 1, "WK": 1}

MAX_OPPONENTS = 9
OPP_FEATURE_DIM = 10


# ── ScheduleIndex ─────────────────────────────────────────────────────────────
class ScheduleIndex:
    """Precomputed match-level schedule index for fast exact C/VC scoring."""

    def __init__(self, schedule: list[dict]):
        self.num_matches: int = len(schedule)
        team_map: dict[str, list[int]] = {}
        for idx, match in enumerate(schedule):
            for key in ("team1", "team2"):
                tm = match.get(key)
                if tm:
                    team_map.setdefault(tm, []).append(idx)
        self.team_matches: dict[str, tuple[int, ...]] = {
            tm: tuple(idxs) for tm, idxs in team_map.items()
        }
        self.all_teams: tuple[str, ...] = tuple(sorted(self.team_matches.keys()))
        self.max_team_matches: int = max(
            (len(idxs) for idxs in self.team_matches.values()),
            default=1,
        )

    def match_top2(self, roster: list[dict]) -> tuple[list[float], list[float]]:
        """Return (top1, top2) projected_points per match for `roster`."""
        n = self.num_matches
        top1 = [0.0] * n
        top2 = [0.0] * n
        if n == 0 or not roster:
            return top1, top2

        tm_map = self.team_matches
        for p in roster:
            pts = float(p["projected_points"])
            for m in tm_map.get(p.get("ipl_team", ""), ()):
                if pts > top1[m]:
                    top2[m] = top1[m]
                    top1[m] = pts
                elif pts > top2[m]:
                    top2[m] = pts
        return top1, top2

    def season_score(
        self,
        roster: list[dict],
        *,
        top1: list[float] | None = None,
        top2: list[float] | None = None,
    ) -> float:
        """Exact match-by-match season_score identical to Manager.season_score()."""
        if not roster:
            return 0.0
        if self.num_matches == 0:
            return sum(float(p["projected_points"]) for p in roster)

        if top1 is None or top2 is None:
            top1, top2 = self.match_top2(roster)
        tm_map = self.team_matches
        base = 0.0
        for p in roster:
            m_count = len(tm_map.get(p.get("ipl_team", ""), ()))
            base += float(p["projected_points"]) * m_count
        bonus = sum(top1) + 0.5 * sum(top2)
        return base + bonus

    def marginal_season_score(
        self,
        roster: list[dict],
        player: dict,
        *,
        top1: list[float] | None = None,
        top2: list[float] | None = None,
    ) -> float:
        """Exact O(|team_matches|) delta in season_score from adding `player`."""
        pts = float(player["projected_points"])
        if self.num_matches == 0:
            return pts

        if top1 is None or top2 is None:
            top1, top2 = self.match_top2(roster)

        delta = 0.0
        for m in self.team_matches.get(player.get("ipl_team", ""), ()):
            t1 = top1[m]
            t2 = top2[m]
            delta += pts  # 1x base score for playing in match m
            if pts > t1:
                delta += pts - 0.5 * t1 - 0.5 * t2
            elif pts > t2:
                delta += 0.5 * (pts - t2)
        return delta

    def coverage_stats(
        self,
        roster: list[dict],
        player: dict,
        *,
        top1: list[float] | None = None,
        top2: list[float] | None = None,
    ) -> dict[str, float]:
        """Compute matchday C/VC coverage and how many uncovered slots `player` unlocks."""
        n = self.num_matches
        if n == 0:
            return {
                "frac_0_covered": 0.0,
                "frac_1_covered": 0.0,
                "frac_2_covered": 0.0,
                "player_team_matches_frac": 1.0,
                "uncovered_matches_unlocked_frac": 0.0,
            }
        if top1 is None or top2 is None:
            top1, top2 = self.match_top2(roster)

        c0 = c1 = c2 = 0
        for t1, t2 in zip(top1, top2):
            if t1 <= 0.0:
                c0 += 1
            elif t2 <= 0.0:
                c1 += 1
            else:
                c2 += 1

        p_matches = self.team_matches.get(player.get("ipl_team", ""), ())
        unlocked = sum(1 for m in p_matches if top1[m] <= 0.0 or top2[m] <= 0.0)
        return {
            "frac_0_covered": c0 / n,
            "frac_1_covered": c1 / n,
            "frac_2_covered": c2 / n,
            "player_team_matches_frac": len(p_matches) / max(1, self.max_team_matches),
            "uncovered_matches_unlocked_frac": unlocked / max(1, len(p_matches)),
        }


_SCHEDULE_CACHE: dict[int, tuple[int, ScheduleIndex]] = {}


def get_schedule_index(schedule: list[dict] | None = None) -> ScheduleIndex:
    """Return a cached ScheduleIndex for `schedule` (defaults to `engine.strategies.SCHEDULE`)."""
    if schedule is None:
        from .strategies import SCHEDULE
        schedule = SCHEDULE
    key = id(schedule)
    cached = _SCHEDULE_CACHE.get(key)
    if cached is not None and cached[0] == len(schedule):
        return cached[1]
    idx = ScheduleIndex(schedule)
    _SCHEDULE_CACHE[key] = (len(schedule), idx)
    return idx


# ── Empirical Bayes shrinkage & uncertainty ──────────────────────────────────
def shrunk_points(player: dict, prior_mean: float = 55.0, prior_k: float = 4.0) -> float:
    """Empirical Bayes shrinkage of projected_points toward prior_mean for small samples."""
    matches = float(player.get("matches", 0) or 0)
    pts = float(player["projected_points"])
    if matches <= 0.0:
        return pts
    return (matches * pts + prior_k * prior_mean) / (matches + prior_k)


def sample_confidence(player: dict, prior_k: float = 4.0) -> float:
    """0..1 confidence weight from match sample size."""
    matches = float(player.get("matches", 0) or 0)
    if matches <= 0.0:
        return 0.0
    return matches / (matches + prior_k)


# ── Lookahead & marginal cliffs ──────────────────────────────────────────────
def compute_lookahead_and_cliffs(
    player: dict,
    roster: list[dict],
    remaining: list[dict],
    schedule_idx: ScheduleIndex,
    top1: list[float],
    top2: list[float],
) -> dict[str, float]:
    """Compute auction-set lookahead supply and marginal season_score cliffs."""
    current_set = int(player.get("auction_set", 12) or 12)
    role = player["role"]
    team = player.get("ipl_team", "")
    p_name = player["player_name"]
    p_pts = float(player["projected_points"])

    role_alts_near = 0
    role_alts_later = 0
    team_alts = 0
    t1_rem = 0
    t2_rem = 0
    same_role_peers: list[dict] = []
    same_team_peers: list[dict] = []

    for p in remaining:
        tier = int(p.get("tier", 3))
        if tier == 1:
            t1_rem += 1
        elif tier == 2:
            t2_rem += 1

        if p["player_name"] == p_name:
            continue

        pts = float(p["projected_points"])
        if p["role"] == role:
            same_role_peers.append(p)
            if pts >= 0.85 * p_pts:
                aset = int(p.get("auction_set", 12) or 12)
                if aset <= current_set + 2:
                    role_alts_near += 1
                else:
                    role_alts_later += 1

        if team and p.get("ipl_team", "") == team:
            same_team_peers.append(p)
            if pts >= 0.80 * p_pts:
                team_alts += 1

    my_delta = schedule_idx.marginal_season_score(roster, player, top1=top1, top2=top2)

    same_role_peers.sort(key=lambda x: x["projected_points"], reverse=True)
    best_role_alt_delta = 0.0
    for peer in same_role_peers[:5]:
        d = schedule_idx.marginal_season_score(roster, peer, top1=top1, top2=top2)
        if d > best_role_alt_delta:
            best_role_alt_delta = d

    same_team_peers.sort(key=lambda x: x["projected_points"], reverse=True)
    best_team_alt_delta = 0.0
    for peer in same_team_peers[:5]:
        d = schedule_idx.marginal_season_score(roster, peer, top1=top1, top2=top2)
        if d > best_team_alt_delta:
            best_team_alt_delta = d

    marginal_role_cliff = max(0.0, my_delta - best_role_alt_delta)
    marginal_team_cliff = max(0.0, my_delta - best_team_alt_delta)

    return {
        "my_delta": my_delta,
        "role_alts_near": float(role_alts_near),
        "role_alts_later": float(role_alts_later),
        "team_alts": float(team_alts),
        "t1_rem_frac": min(1.0, t1_rem / 35.0),
        "t2_rem_frac": min(1.0, t2_rem / 60.0),
        "marginal_role_cliff": marginal_role_cliff,
        "marginal_role_cliff_frac": marginal_role_cliff / max(1.0, my_delta),
        "marginal_team_cliff_frac": marginal_team_cliff / max(1.0, my_delta),
    }


# ── Opponent contention & 2nd-price estimation ───────────────────────────────
def estimate_opponent_dynamics(
    player: dict,
    my_name: str,
    state: dict,
    market: Optional["MarketAnalyzer"],
    expected_price: float,
    role_alt_mean: float,
) -> dict[str, float]:
    """Estimate per-opponent WTP, 2nd-price contention, and table liquidity."""
    role = player["role"]
    team = player.get("ipl_team", "")
    tier = int(player.get("tier", 3))
    base_price = float(player.get("base_price", 1.0))
    pts = float(player["projected_points"])
    quality_ratio = max(0.0, pts / max(1.0, role_alt_mean))
    qual_factor = quality_ratio ** 1.35

    opp_wtps: list[float] = []
    opp_cpss: list[float] = []
    n_opps_active = 0
    n_contenders = 0
    n_strong_contenders = 0
    n_role_needy = 0
    n_cvc_synergy = 0
    n_fire_sale = 0
    total_mandatory = 0

    for name, st in state.get("agent_states", {}).items():
        total_mandatory += int(st.get("mandatory", 0))
        if name == my_name:
            continue
        slots = int(st.get("slots", 0))
        if slots <= 0:
            continue

        n_opps_active += 1
        purse = float(st.get("purse", 0.0))
        mand = int(st.get("mandatory", 0))
        opp_cps = purse / max(1, slots)
        opp_cpss.append(opp_cps)
        opp_max_bid = max(0.0, purse - 1.0 * max(0, mand - 1))

        if opp_max_bid <= 2.0 and mand > 0:
            n_fire_sale += 1

        opp_roster = st.get("roster_players", [])
        opp_role_count = sum(1 for p in opp_roster if p["role"] == role)
        opp_team_count = sum(1 for p in opp_roster if team and p.get("ipl_team") == team)

        if opp_role_count < 1:
            n_role_needy += 1
        if opp_team_count == 1:
            n_cvc_synergy += 1

        buyer_mult = market.buyer_pay_ratio(name, tier) if market is not None else 1.0
        role_mult = 1.2 if opp_role_count < 1 else 1.0
        cvc_mult = 1.15 if opp_team_count == 1 else (0.90 if opp_team_count >= 3 else 1.0)

        if opp_max_bid >= base_price:
            est_wtp = min(opp_max_bid, opp_cps * qual_factor * buyer_mult * role_mult * cvc_mult)
        else:
            est_wtp = 0.0

        opp_wtps.append(est_wtp)
        if est_wtp >= base_price:
            n_contenders += 1
        if est_wtp >= expected_price:
            n_strong_contenders += 1

    opp_wtps.sort(reverse=True)
    max_opp = opp_wtps[0] if opp_wtps else 0.0
    second_opp = opp_wtps[1] if len(opp_wtps) >= 2 else 0.0
    mean_opp = sum(opp_wtps) / len(opp_wtps) if opp_wtps else 0.0
    field_avg_cps = sum(opp_cpss) / len(opp_cpss) if opp_cpss else 0.0
    richest_opp_cps = max(opp_cpss) if opp_cpss else 0.0
    players_rem = max(1, int(state.get("players_remaining", 1)))

    return {
        "max_opp_wtp": max_opp,
        "second_opp_wtp": second_opp,
        "mean_opp_wtp": mean_opp,
        "n_opps_active": float(n_opps_active),
        "n_contenders": float(n_contenders),
        "n_strong_contenders": float(n_strong_contenders),
        "n_role_needy_opps": float(n_role_needy),
        "n_cvc_synergy_opps": float(n_cvc_synergy),
        "field_avg_cps": field_avg_cps,
        "richest_opp_cps": richest_opp_cps,
        "opp_fire_sale_frac": n_fire_sale / max(1, n_opps_active),
        "table_mandatory_demand_ratio": total_mandatory / players_rem,
    }


# ── Fast C/VC-aware greedy completion & Shadow Price of Cash ─────────────────
def _select_completion_candidates(
    remaining: list[dict],
    cr_per_vorp: float,
    market: Optional["MarketAnalyzer"],
    candidate_limit: int,
    state: dict | None = None,
    rem_sorted: list[dict] | None = None,
) -> list[tuple[dict, float]]:
    """Select top candidates (ensuring per-role coverage) paired with expected price."""
    if not remaining:
        return []

    picked_names: set[str] = set()
    selected: list[dict] = []

    pool_by_role = state.get("pool_by_role") if state is not None else None
    if pool_by_role:
        for plist in pool_by_role.values():
            for p in plist[:3]:
                nm = p["player_name"]
                if nm not in picked_names:
                    picked_names.add(nm)
                    selected.append(p)
    else:
        by_role: dict[str, list[dict]] = {"BAT": [], "BOWL": [], "AR": [], "WK": []}
        for p in remaining:
            r = p.get("role", "BAT")
            if r in by_role:
                by_role[r].append(p)
        for plist in by_role.values():
            plist.sort(key=lambda x: x["projected_points"], reverse=True)
            for p in plist[:3]:
                nm = p["player_name"]
                if nm not in picked_names:
                    picked_names.add(nm)
                    selected.append(p)

    if len(selected) < candidate_limit:
        overall = rem_sorted if rem_sorted is not None else sorted(
            remaining, key=lambda x: x["projected_points"], reverse=True
        )
        for p in overall:
            if len(selected) >= candidate_limit:
                break
            nm = p["player_name"]
            if nm not in picked_names:
                picked_names.add(nm)
                selected.append(p)

    cr_pos = max(0.0, cr_per_vorp)
    if market is not None:
        tier_prems = (
            market.premium_ratio_for_tier(1),
            market.premium_ratio_for_tier(2),
            market.premium_ratio_for_tier(3),
        )
        out: list[tuple[dict, float]] = []
        for p in selected:
            base = float(p.get("base_price", 1.0))
            vorp = _resolve_vorp(p, state=state)
            t_idx = min(3, max(1, int(p.get("tier", 3)))) - 1
            fair = max(0.5, 0.5 + vorp * cr_pos)
            out.append((p, max(base, fair * tier_prems[t_idx])))
        return out

    out = []
    for p in selected:
        base = float(p.get("base_price", 1.0))
        vorp = _resolve_vorp(p, state=state)
        est = max(base, 0.5 + vorp * cr_pos)
        out.append((p, est))
    return out


def _build_cand_info(
    candidates: list[tuple[dict, float]],
    schedule_idx: ScheduleIndex,
) -> tuple[list[tuple[float, tuple[int, ...], str, float, float]], list[list[int]]]:
    tm_map = schedule_idx.team_matches
    n_matches = schedule_idx.num_matches
    cand_tuples = [
        (
            float(cand["projected_points"]),
            tm_map.get(cand.get("ipl_team", ""), ()),
            cand["role"],
            est_p,
            1.0 / (est_p if est_p > 0.5 else 0.5),
        )
        for cand, est_p in candidates
    ]
    match_cands: list[list[int]] = [[] for _ in range(n_matches)] if n_matches > 0 else []
    if n_matches > 0:
        for idx, (_, c_matches, _, _, _) in enumerate(cand_tuples):
            for m in c_matches:
                match_cands[m].append(idx)
    return cand_tuples, match_cands


def _greedy_complete_score(
    roster: list[dict],
    budget: float,
    slots: int,
    mandatory: int,
    candidates: list[tuple[dict, float]],
    schedule_idx: ScheduleIndex,
    *,
    init_score: float,
    init_top1: list[float],
    init_top2: list[float],
    init_roles: dict[str, int],
    cand_info: tuple[list[tuple[float, tuple[int, ...], str, float, float]], list[list[int]]] | None = None,
) -> float:
    """Fast incremental greedy squad completion respecting mandatory reserves and ROLE_MIN."""
    if slots <= 0 or not candidates:
        return init_score

    top1 = list(init_top1)
    top2 = list(init_top2)
    cur_score = init_score
    need_bat = init_roles.get("BAT", 0) < 1
    need_bowl = init_roles.get("BOWL", 0) < 1
    need_ar = init_roles.get("AR", 0) < 1
    need_wk = init_roles.get("WK", 0) < 1
    purse = budget
    rem_mand = mandatory
    n_cands = len(candidates)
    used = [False] * n_cands
    has_sched = schedule_idx.num_matches > 0

    if cand_info is None:
        cand_tuples, match_cands = _build_cand_info(candidates, schedule_idx)
    else:
        cand_tuples, match_cands = cand_info

    if has_sched:
        deltas = [0.0] * n_cands
        dirty = [True] * n_cands
    else:
        deltas = [ct[0] for ct in cand_tuples]
        dirty = [False] * n_cands

    for _ in range(min(slots, n_cands)):
        avail_cash = max(0.0, purse - 1.0 * max(0, rem_mand - 1))
        if avail_cash <= 0.0:
            break

        has_needed = need_bat or need_bowl or need_ar or need_wk

        best_idx = -1
        best_ratio = -1.0
        best_delta = 0.0
        best_price = 0.0

        # Two-pass priority: satisfy needed_roles first if affordable
        passes = (True, False) if has_needed else (False,)
        for require_needed in passes:
            for idx, (pts, c_matches, c_role, est_p, inv_p) in enumerate(cand_tuples):
                if used[idx] or est_p > avail_cash:
                    continue
                if require_needed:
                    if c_role == "BAT" and not need_bat:
                        continue
                    if c_role == "BOWL" and not need_bowl:
                        continue
                    if c_role == "AR" and not need_ar:
                        continue
                    if c_role == "WK" and not need_wk:
                        continue
                if dirty[idx]:
                    d = 0.0
                    for m in c_matches:
                        t1 = top1[m]
                        t2 = top2[m]
                        d += pts
                        if pts > t1:
                            d += pts - 0.5 * t1 - 0.5 * t2
                        elif pts > t2:
                            d += 0.5 * (pts - t2)
                    deltas[idx] = d
                    dirty[idx] = False
                else:
                    d = deltas[idx]

                ratio = d * inv_p
                if ratio > best_ratio:
                    best_ratio = ratio
                    best_idx = idx
                    best_delta = d
                    best_price = est_p
            if best_idx >= 0:
                break

        if best_idx < 0:
            break

        used[best_idx] = True
        pts, c_matches, r, _, _ = cand_tuples[best_idx]
        cur_score += best_delta
        purse -= best_price
        rem_mand = max(0, rem_mand - 1)
        if r == "BAT":
            need_bat = False
        elif r == "BOWL":
            need_bowl = False
        elif r == "AR":
            need_ar = False
        elif r == "WK":
            need_wk = False

        if has_sched:
            for m in c_matches:
                if pts > top1[m]:
                    top2[m] = top1[m]
                    top1[m] = pts
                    for ci in match_cands[m]:
                        dirty[ci] = True
                elif pts > top2[m]:
                    top2[m] = pts
                    for ci in match_cands[m]:
                        dirty[ci] = True

    return cur_score


def estimate_completion_and_shadow_price(
    roster: list[dict],
    purse: float,
    slots: int,
    mandatory: int,
    remaining: list[dict],
    cr_per_vorp: float,
    market: Optional["MarketAnalyzer"],
    schedule_idx: ScheduleIndex,
    *,
    candidate_limit: int = 36,
    candidates: list[tuple[dict, float]] | None = None,
    cand_info: tuple[list[tuple[float, tuple[int, ...], str, float, float]], list[list[int]]] | None = None,
    init_top1: list[float] | None = None,
    init_top2: list[float] | None = None,
) -> tuple[float, float]:
    """
    Estimate C/VC-aware completed season_score and the marginal shadow price of ₹1 Cr (λ).
    Returns (projected_score, shadow_price_pts_per_cr).
    """
    if init_top1 is None or init_top2 is None:
        init_top1, init_top2 = schedule_idx.match_top2(roster)
    init_score = schedule_idx.season_score(roster, top1=init_top1, top2=init_top2)
    if slots <= 0 or not remaining:
        return init_score, 0.0

    if candidates is None:
        candidates = _select_completion_candidates(remaining, cr_per_vorp, market, candidate_limit)
    if not candidates:
        return init_score, 0.0

    init_roles = {"BAT": 0, "BOWL": 0, "AR": 0, "WK": 0}
    for p in roster:
        r = p.get("role", "BAT")
        init_roles[r] = init_roles.get(r, 0) + 1

    if cand_info is None:
        cand_info = _build_cand_info(candidates, schedule_idx)
    proj_score = _greedy_complete_score(
        roster, purse, slots, mandatory, candidates, schedule_idx,
        init_score=init_score, init_top1=init_top1, init_top2=init_top2,
        init_roles=init_roles, cand_info=cand_info,
    )

    if purse > 2.0:
        delta_cr = max(2.0, min(10.0, purse * 0.12))
        score_less = _greedy_complete_score(
            roster, max(0.0, purse - delta_cr), slots, mandatory, candidates, schedule_idx,
            init_score=init_score, init_top1=init_top1, init_top2=init_top2,
            init_roles=init_roles, cand_info=cand_info,
        )
        shadow_price = max(0.0, (proj_score - score_less) / delta_cr)
    else:
        shadow_price = 0.0

    return proj_score, shadow_price


# ── Unified AuctionSignals & FEATURE_NAMES ───────────────────────────────────
FEATURE_NAMES: tuple[str, ...] = (
    # Self state (10)
    "purse_frac",
    "slots_frac",
    "mandatory_frac",
    "cash_per_slot_norm",
    "max_bid_frac",
    "bat_frac",
    "bowl_frac",
    "ar_frac",
    "wk_frac",
    "fire_sale_proximity",
    # Lot valuation & uncertainty (15)
    "pts_norm",
    "shrunk_pts_norm",
    "std_dev_norm",
    "sample_confidence",
    "vorp_norm",
    "base_price_norm",
    "base_to_max_bid_ratio",
    "tier_1",
    "tier_2",
    "tier_3",
    "role_bat",
    "role_bowl",
    "role_ar",
    "role_wk",
    "quality_ratio_to_alt",
    # C/VC & schedule (10)
    "marginal_season_score_norm",
    "marginal_vs_max_team_norm",
    "team_count_on_roster_norm",
    "is_new_team",
    "is_cvc_pair_completion",
    "frac_0_covered",
    "frac_1_covered",
    "frac_2_covered",
    "uncovered_matches_unlocked_frac",
    "player_team_matches_frac",
    # Lookahead & cliffs (10)
    "auction_set_norm",
    "players_remaining_frac",
    "is_reentry_round",
    "role_alts_near_norm",
    "role_alts_later_norm",
    "team_alts_norm",
    "t1_rem_frac",
    "t2_rem_frac",
    "marginal_role_cliff_frac",
    "marginal_team_cliff_frac",
    # Market & liquidity (7)
    "cr_per_vorp_norm",
    "market_premium_ratio_norm",
    "tier_premium_ratio_norm",
    "role_premium_ratio_norm",
    "unsold_rate",
    "expected_price_norm",
    "expected_price_vs_cps",
    # Opponent contention & dynamics (10)
    "n_opps_norm",
    "max_opp_wtp_norm",
    "second_opp_wtp_norm",
    "max_opp_vs_my_cps",
    "contender_frac",
    "strong_contender_frac",
    "role_needy_opp_frac",
    "cvc_synergy_opp_frac",
    "my_cps_vs_field_avg",
    "table_mandatory_demand_ratio",
    # Shadow price & standing (6)
    "my_projected_score_norm",
    "shadow_price_norm",
    "break_even_price_norm",
    "value_surplus_ratio",
    "relative_standing_cvc",
    "projected_rank_norm",
)


@dataclass
class AuctionSignals:
    """Rich interpretable + normalized signal bundle for one auction lot."""

    # Raw interpretable quantities
    marginal_season_score: float
    marginal_alt_mean: float
    slot_reservation_delta: float
    expected_price: float
    shadow_price: float
    break_even_price: float
    max_opp_wtp: float
    second_opp_wtp: float
    my_projected_score: float
    opp_mean_projected_score: float
    gap_to_leader_norm: float

    # Normalized vector features (exact 1:1 with FEATURE_NAMES)
    purse_frac: float
    slots_frac: float
    mandatory_frac: float
    cash_per_slot_norm: float
    max_bid_frac: float
    bat_frac: float
    bowl_frac: float
    ar_frac: float
    wk_frac: float
    fire_sale_proximity: float

    pts_norm: float
    shrunk_pts_norm: float
    std_dev_norm: float
    sample_confidence: float
    vorp_norm: float
    base_price_norm: float
    base_to_max_bid_ratio: float
    tier_1: float
    tier_2: float
    tier_3: float
    role_bat: float
    role_bowl: float
    role_ar: float
    role_wk: float
    quality_ratio_to_alt: float

    marginal_season_score_norm: float
    marginal_vs_max_team_norm: float
    team_count_on_roster_norm: float
    is_new_team: float
    is_cvc_pair_completion: float
    frac_0_covered: float
    frac_1_covered: float
    frac_2_covered: float
    uncovered_matches_unlocked_frac: float
    player_team_matches_frac: float

    auction_set_norm: float
    players_remaining_frac: float
    is_reentry_round: float
    role_alts_near_norm: float
    role_alts_later_norm: float
    team_alts_norm: float
    t1_rem_frac: float
    t2_rem_frac: float
    marginal_role_cliff_frac: float
    marginal_team_cliff_frac: float

    cr_per_vorp_norm: float
    market_premium_ratio_norm: float
    tier_premium_ratio_norm: float
    role_premium_ratio_norm: float
    unsold_rate: float
    expected_price_norm: float
    expected_price_vs_cps: float

    n_opps_norm: float
    max_opp_wtp_norm: float
    second_opp_wtp_norm: float
    max_opp_vs_my_cps: float
    contender_frac: float
    strong_contender_frac: float
    role_needy_opp_frac: float
    cvc_synergy_opp_frac: float
    my_cps_vs_field_avg: float
    table_mandatory_demand_ratio: float

    my_projected_score_norm: float
    shadow_price_norm: float
    break_even_price_norm: float
    value_surplus_ratio: float
    relative_standing_cvc: float
    projected_rank_norm: float

    def to_vector(self) -> np.ndarray:
        """Convert normalized signals to a finite float32 vector in [-5.0, 5.0]."""
        arr = np.asarray([getattr(self, name) for name in FEATURE_NAMES], dtype=np.float32)
        arr = np.nan_to_num(arr, nan=0.0, posinf=5.0, neginf=-5.0)
        return np.clip(arr, -5.0, 5.0)


def extract_signals(
    agent: "Manager",
    player: dict,
    state: dict,
    market: Optional["MarketAnalyzer"] = None,
    *,
    schedule_idx: ScheduleIndex | None = None,
    compute_completion: bool = True,
    compute_opp_standing: bool = True,
    ablate_est_wtp: bool = False,
) -> AuctionSignals:
    """
    Extract unified auction signals from `(agent, player, state, market)`.
    Works identically inside `run_auction()` and `server.py` `/api/advice`.
    """
    if schedule_idx is None:
        schedule_idx = get_schedule_index()

    pool_by_role = state.get("pool_by_role", {})
    remaining = [p for plist in pool_by_role.values() for p in plist]
    roster_players = [e["player"] for e in agent.roster]

    role = player.get("role", "BAT")
    team = player.get("ipl_team", "")
    tier = int(player.get("tier", 3))
    pts = float(player.get("projected_points", 0.0))
    vorp = _resolve_vorp(player, state=state)
    base_price = float(player.get("base_price", 1.0))
    cr_per_vorp = max(0.0, float(state.get("cr_per_vorp", 0.0)))

    # 1. Self state
    starting_pace = agent.total_purse / max(1, agent.max_roster)
    cps = agent.cash_per_slot
    fire_prox = (
        max(0.0, min(1.0, 1.0 - max(0.0, agent.max_bid - 0.5) / 10.0))
        if agent.mandatory > 0
        else 0.0
    )

    # 2. Lot valuation & uncertainty
    role_pool = pool_by_role.get(role, [])
    alts = role_pool[: max(1, 4 - agent.role_counts.get(role, 0))]
    role_alt_mean = sum(p["projected_points"] for p in alts) / len(alts) if alts else 75.0
    base_to_max = base_price / max(0.5, agent.max_bid) if agent.max_bid >= base_price else 5.0

    # 3. C/VC & schedule
    top1, top2 = schedule_idx.match_top2(roster_players)
    cov = schedule_idx.coverage_stats(roster_players, player, top1=top1, top2=top2)
    team_count = sum(1 for p in roster_players if team and p.get("ipl_team") == team)

    # 4. Lookahead & cliffs
    lk = compute_lookahead_and_cliffs(player, roster_players, remaining, schedule_idx, top1, top2)
    marginal_score = lk["my_delta"]
    if alts:
        marginal_alt_mean = sum(
            schedule_idx.marginal_season_score(roster_players, p, top1=top1, top2=top2)
            for p in alts
        ) / len(alts)
    else:
        marginal_alt_mean = max(1.0, marginal_score)

    total_open_slots = sum(
        int(st.get("slots", 0)) for st in state.get("agent_states", {}).values()
    )
    if total_open_slots <= 0:
        total_open_slots = max(0, agent.slots)
    if total_open_slots > 0 and remaining:
        rem_sorted = sorted(remaining, key=lambda p: p["projected_points"], reverse=True)
        s_idx = min(len(rem_sorted), total_open_slots) - 1
        slot_reservation_delta = schedule_idx.marginal_season_score(
            roster_players, rem_sorted[s_idx], top1=top1, top2=top2
        )
    else:
        rem_sorted = None
        slot_reservation_delta = 0.0

    # 5. Market & liquidity
    if market is not None:
        m_prem = market.market_premium_ratio
        t_prem = market.premium_ratio_for_tier(tier)
        r_prem = market.premium_ratio_for_role(role)
        unsold_r = market.unsold_rate
        exp_price = market.expected_clearing_price(player, cr_per_vorp, state=state)
    else:
        m_prem = t_prem = r_prem = 1.0
        unsold_r = 0.0
        exp_price = max(base_price, 0.5 + vorp * cr_per_vorp)

    # 6. Opponent contention
    opp_dyn = estimate_opponent_dynamics(
        player, agent.name, state, market, exp_price, role_alt_mean
    )
    if ablate_est_wtp:
        opp_dyn["max_opp_wtp"] = 0.0
        opp_dyn["second_opp_wtp"] = 0.0
        opp_dyn["mean_opp_wtp"] = 0.0
        opp_dyn["n_contenders"] = 0.0
        opp_dyn["n_strong_contenders"] = 0.0

    # 7. Shadow price & C/VC-aware standing
    if compute_completion:
        cands = _select_completion_candidates(
            remaining, cr_per_vorp, market, candidate_limit=18, state=state, rem_sorted=rem_sorted
        )
        cand_info = _build_cand_info(cands, schedule_idx) if cands else None
        my_proj, shadow_price = estimate_completion_and_shadow_price(
            roster_players,
            agent.purse,
            agent.slots,
            agent.mandatory,
            remaining,
            cr_per_vorp,
            market,
            schedule_idx,
            candidates=cands,
            cand_info=cand_info,
            init_top1=top1,
            init_top2=top2,
        )
    else:
        cands = []
        cand_info = None
        my_proj = schedule_idx.season_score(roster_players, top1=top1, top2=top2)
        shadow_price = 0.0

    if compute_completion and compute_opp_standing:
        opp_projs: list[float] = []
        opp_cands = cands[:6]
        opp_cand_info = _build_cand_info(opp_cands, schedule_idx) if opp_cands else None
        for nm, st in state.get("agent_states", {}).items():
            if nm == agent.name:
                continue
            opp_roster = st.get("roster_players", [])
            opp_slots = int(st.get("slots", 0))
            if opp_slots <= 0 or not opp_cands:
                opp_projs.append(schedule_idx.season_score(opp_roster))
            else:
                ot1, ot2 = schedule_idx.match_top2(opp_roster)
                opp_init = schedule_idx.season_score(opp_roster, top1=ot1, top2=ot2)
                oroles = {"BAT": 0, "BOWL": 0, "AR": 0, "WK": 0}
                for op in opp_roster:
                    or_r = op.get("role", "BAT")
                    oroles[or_r] = oroles.get(or_r, 0) + 1
                opp_projs.append(
                    _greedy_complete_score(
                        opp_roster,
                        float(st.get("purse", 0.0)),
                        opp_slots,
                        int(st.get("mandatory", 0)),
                        opp_cands,
                        schedule_idx,
                        init_score=opp_init,
                        init_top1=ot1,
                        init_top2=ot2,
                        init_roles=oroles,
                        cand_info=opp_cand_info,
                    )
                )
    else:
        opp_projs = []

    if opp_projs:
        opp_mean_proj = sum(opp_projs) / len(opp_projs)
        best_score = max(my_proj, max(opp_projs))
        n_better = sum(1 for sc in opp_projs if sc > my_proj)
        rank_norm = 1.0 - (n_better / len(opp_projs))
        gap_leader_norm = (my_proj - best_score) / max(1.0, best_score)
    else:
        opp_mean_proj = my_proj
        rank_norm = 0.5
        gap_leader_norm = 0.0

    p_name = player.get("player_name", "")
    best_alt = next((p for p in role_pool if p.get("player_name") != p_name), None)
    if best_alt is None and remaining:
        best_alt = max(
            (p for p in remaining if p.get("player_name") != p_name),
            key=lambda x: x["projected_points"],
            default=None,
        )
    if shadow_price > 1.0 and best_alt is not None:
        alt_delta = schedule_idx.marginal_season_score(roster_players, best_alt, top1=top1, top2=top2)
        if market is not None:
            alt_exp_price = market.expected_clearing_price(best_alt, cr_per_vorp, state=state)
        else:
            alt_base = float(best_alt.get("base_price", 1.0))
            alt_vorp = _resolve_vorp(best_alt, state=state)
            alt_exp_price = max(alt_base, 0.5 + alt_vorp * cr_per_vorp)
        break_even = max(0.0, min(agent.max_bid * 1.5, alt_exp_price + (marginal_score - alt_delta) / shadow_price))
    else:
        break_even = exp_price

    surplus_ratio = (break_even - exp_price) / max(1.0, exp_price)
    rel_standing = my_proj / max(1.0, opp_mean_proj) if opp_mean_proj > 0 else 1.0

    n_opps = max(1.0, opp_dyn["n_opps_active"])

    return AuctionSignals(
        marginal_season_score=marginal_score,
        marginal_alt_mean=marginal_alt_mean,
        slot_reservation_delta=slot_reservation_delta,
        expected_price=exp_price,
        shadow_price=shadow_price,
        break_even_price=break_even,
        max_opp_wtp=opp_dyn["max_opp_wtp"],
        second_opp_wtp=opp_dyn["second_opp_wtp"],
        my_projected_score=my_proj,
        opp_mean_projected_score=opp_mean_proj,
        gap_to_leader_norm=gap_leader_norm,
        # Self state
        purse_frac=agent.purse / max(1.0, agent.total_purse),
        slots_frac=agent.slots / max(1.0, agent.max_roster),
        mandatory_frac=agent.mandatory / max(1.0, agent.min_roster),
        cash_per_slot_norm=min(5.0, cps / max(0.5, starting_pace)),
        max_bid_frac=agent.max_bid / max(1.0, agent.total_purse),
        bat_frac=agent.role_counts.get("BAT", 0) / 6.0,
        bowl_frac=agent.role_counts.get("BOWL", 0) / 6.0,
        ar_frac=agent.role_counts.get("AR", 0) / 6.0,
        wk_frac=agent.role_counts.get("WK", 0) / 6.0,
        fire_sale_proximity=fire_prox,
        # Lot valuation
        pts_norm=pts / 150.0,
        shrunk_pts_norm=shrunk_points(player) / 150.0,
        std_dev_norm=float(player.get("std_dev", 30.0)) / 80.0,
        sample_confidence=sample_confidence(player),
        vorp_norm=vorp / 120.0,
        base_price_norm=base_price / 10.0,
        base_to_max_bid_ratio=min(5.0, base_to_max),
        tier_1=1.0 if tier == 1 else 0.0,
        tier_2=1.0 if tier == 2 else 0.0,
        tier_3=1.0 if tier >= 3 else 0.0,
        role_bat=1.0 if role == "BAT" else 0.0,
        role_bowl=1.0 if role == "BOWL" else 0.0,
        role_ar=1.0 if role == "AR" else 0.0,
        role_wk=1.0 if role == "WK" else 0.0,
        quality_ratio_to_alt=max(-1.0, min(3.0, pts / max(1.0, role_alt_mean) - 1.0)),
        # C/VC & schedule
        marginal_season_score_norm=marginal_score / 2000.0,
        marginal_vs_max_team_norm=marginal_score / max(1.0, schedule_idx.max_team_matches * 150.0),
        team_count_on_roster_norm=min(4, team_count) / 4.0,
        is_new_team=1.0 if team_count == 0 else 0.0,
        is_cvc_pair_completion=1.0 if team_count == 1 else 0.0,
        frac_0_covered=cov["frac_0_covered"],
        frac_1_covered=cov["frac_1_covered"],
        frac_2_covered=cov["frac_2_covered"],
        uncovered_matches_unlocked_frac=cov["uncovered_matches_unlocked_frac"],
        player_team_matches_frac=cov["player_team_matches_frac"],
        # Lookahead & cliffs
        auction_set_norm=float(player.get("auction_set", 12) or 12) / 12.0,
        players_remaining_frac=min(1.0, float(state.get("players_remaining", len(remaining))) / 160.0),
        is_reentry_round=1.0 if int(state.get("round", 1)) > 1 else 0.0,
        role_alts_near_norm=min(1.0, lk["role_alts_near"] / 6.0),
        role_alts_later_norm=min(1.0, lk["role_alts_later"] / 10.0),
        team_alts_norm=min(1.0, lk["team_alts"] / 5.0),
        t1_rem_frac=lk["t1_rem_frac"],
        t2_rem_frac=lk["t2_rem_frac"],
        marginal_role_cliff_frac=min(2.0, lk["marginal_role_cliff_frac"]),
        marginal_team_cliff_frac=min(2.0, lk["marginal_team_cliff_frac"]),
        # Market & liquidity
        cr_per_vorp_norm=min(3.0, cr_per_vorp),
        market_premium_ratio_norm=min(3.0, m_prem) / 3.0,
        tier_premium_ratio_norm=min(3.0, t_prem) / 3.0,
        role_premium_ratio_norm=min(3.0, r_prem) / 3.0,
        unsold_rate=unsold_r,
        expected_price_norm=min(3.0, exp_price / 30.0),
        expected_price_vs_cps=min(5.0, exp_price / max(0.5, cps)),
        # Opponent contention
        n_opps_norm=min(1.0, opp_dyn["n_opps_active"] / 10.0),
        max_opp_wtp_norm=min(3.0, opp_dyn["max_opp_wtp"] / 30.0),
        second_opp_wtp_norm=min(3.0, opp_dyn["second_opp_wtp"] / 30.0),
        max_opp_vs_my_cps=min(5.0, opp_dyn["max_opp_wtp"] / max(0.5, cps)),
        contender_frac=opp_dyn["n_contenders"] / n_opps,
        strong_contender_frac=opp_dyn["n_strong_contenders"] / n_opps,
        role_needy_opp_frac=opp_dyn["n_role_needy_opps"] / n_opps,
        cvc_synergy_opp_frac=opp_dyn["n_cvc_synergy_opps"] / n_opps,
        my_cps_vs_field_avg=min(5.0, cps / max(0.5, opp_dyn["field_avg_cps"])),
        table_mandatory_demand_ratio=min(3.0, opp_dyn["table_mandatory_demand_ratio"]) / 3.0,
        # Shadow price & standing
        my_projected_score_norm=my_proj / 40000.0,
        shadow_price_norm=min(2000.0, shadow_price) / 500.0,
        break_even_price_norm=min(60.0, break_even) / 30.0,
        value_surplus_ratio=max(-1.0, min(3.0, surplus_ratio)),
        relative_standing_cvc=max(0.0, min(2.0, rel_standing)),
        projected_rank_norm=rank_norm,
    )


ATTN_GLOBAL_DIM = len(FEATURE_NAMES) + 4


def extract_attention_obs(
    agent: "Manager",
    player: dict,
    state: dict,
    market: Optional["MarketAnalyzer"] = None,
    *,
    schedule_idx: ScheduleIndex | None = None,
    ablate_est_wtp: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract set-attention observation tuple `(global_vec, opp_mat, opp_mask)`:
      - `global_vec`: shape `(ATTN_GLOBAL_DIM,)` = 68 base features + 4 marginal/score features
      - `opp_mat`:    shape `(MAX_OPPONENTS, OPP_FEATURE_DIM)` zero-padded per-opponent features
      - `opp_mask`:   shape `(MAX_OPPONENTS,)` with 1.0 for active opponents, 0.0 for padding
    """
    if schedule_idx is None:
        schedule_idx = get_schedule_index()

    sig = extract_signals(
        agent,
        player,
        state,
        market,
        schedule_idx=schedule_idx,
        compute_completion=True,
        compute_opp_standing=False,
        ablate_est_wtp=ablate_est_wtp,
    )

    my_roster = [e["player"] for e in agent.roster]
    my_cur_score = schedule_idx.season_score(my_roster)
    my_cps = max(0.5, agent.cash_per_slot)

    role = player.get("role", "BAT")
    team = player.get("ipl_team", "")
    tier = int(player.get("tier", 3))
    pts = float(player.get("projected_points", 0.0))
    base_price = float(player.get("base_price", 1.0))

    role_pool = state.get("pool_by_role", {}).get(role, [])
    if not ablate_est_wtp:
        alts = role_pool[: max(1, 4 - agent.role_counts.get(role, 0))]
        role_alt_mean = sum(p["projected_points"] for p in alts) / len(alts) if alts else 75.0
        qual_factor = max(0.0, pts / max(1.0, role_alt_mean)) ** 1.35
    else:
        qual_factor = 1.0

    active_opps = [
        (nm, st)
        for nm, st in state.get("agent_states", {}).items()
        if nm != agent.name and int(st.get("slots", 0)) > 0
    ]
    active_opps.sort(key=lambda item: float(item[1].get("purse", 0.0)), reverse=True)
    active_opps = active_opps[:MAX_OPPONENTS]

    opp_mat = np.zeros((MAX_OPPONENTS, OPP_FEATURE_DIM), dtype=np.float32)
    opp_mask = np.zeros((MAX_OPPONENTS,), dtype=np.float32)
    opp_cur_scores: list[float] = []

    for i, (opp_name, st) in enumerate(active_opps):
        purse = float(st.get("purse", 0.0))
        slots = int(st.get("slots", 0))
        mand = int(st.get("mandatory", 0))
        opp_roster = st.get("roster_players", [])
        opp_cur_score = schedule_idx.season_score(opp_roster)
        opp_cur_scores.append(opp_cur_score)

        opp_cps = purse / max(1, slots)
        opp_max_bid = max(0.0, purse - 1.0 * max(0, mand - 1))
        buyer_mult = market.buyer_pay_ratio(opp_name, tier) if market is not None else 1.0

        opp_role_count = sum(1 for p in opp_roster if p["role"] == role)
        opp_team_count = sum(1 for p in opp_roster if team and p.get("ipl_team") == team)
        if ablate_est_wtp:
            est_wtp = 0.0
        elif opp_max_bid >= base_price:
            role_mult = 1.2 if opp_role_count < 1 else 1.0
            cvc_mult = 1.15 if opp_team_count == 1 else (0.90 if opp_team_count >= 3 else 1.0)
            est_wtp = min(opp_max_bid, opp_cps * qual_factor * buyer_mult * role_mult * cvc_mult)
        else:
            est_wtp = 0.0

        role_need_feat = 1.0 if opp_role_count < 1 else (0.5 if opp_role_count == 1 else 0.0)
        if opp_team_count == 1:
            team_syn_feat = 1.0
        elif opp_team_count == 0:
            team_syn_feat = 0.5
        elif opp_team_count >= 3:
            team_syn_feat = -0.5
        else:
            team_syn_feat = 0.0

        opp_mat[i, 0] = purse / 120.0
        opp_mat[i, 1] = slots / 16.0
        opp_mat[i, 2] = mand / 13.0
        opp_mat[i, 3] = min(4.0, opp_cps / my_cps)
        opp_mat[i, 4] = min(4.0, opp_max_bid / max(1.0, sig.expected_price))
        opp_mat[i, 5] = buyer_mult
        opp_mat[i, 6] = role_need_feat
        opp_mat[i, 7] = team_syn_feat
        opp_mat[i, 8] = min(4.0, est_wtp / my_cps)
        opp_mat[i, 9] = max(-3.0, min(3.0, (opp_cur_score - my_cur_score) / 10000.0))
        opp_mask[i] = 1.0

    if active_opps:
        opp_mat[:len(active_opps)] = np.clip(
            np.nan_to_num(opp_mat[:len(active_opps)], nan=0.0, posinf=5.0, neginf=-5.0),
            -5.0,
            5.0,
        )

    m_ratio = sig.marginal_season_score / max(1.0, sig.marginal_alt_mean)
    marginal_ratio_log = max(-2.0, min(2.0, math.log(max(0.1, m_ratio))))
    marginal_ratio_raw = min(3.0, m_ratio)
    best_opp_cur = max(opp_cur_scores) if opp_cur_scores else my_cur_score
    mean_opp_cur = sum(opp_cur_scores) / len(opp_cur_scores) if opp_cur_scores else my_cur_score
    my_vs_best = max(-3.0, min(3.0, (my_cur_score - best_opp_cur) / 10000.0))
    my_vs_mean = max(-3.0, min(3.0, (my_cur_score - mean_opp_cur) / 10000.0))

    extra = np.asarray(
        [marginal_ratio_log, marginal_ratio_raw, my_vs_best, my_vs_mean],
        dtype=np.float32,
    )
    global_vec = np.concatenate([sig.to_vector(), extra]).astype(np.float32)
    global_vec = np.clip(np.nan_to_num(global_vec, nan=0.0, posinf=5.0, neginf=-5.0), -5.0, 5.0)
    return global_vec, opp_mat, opp_mask
