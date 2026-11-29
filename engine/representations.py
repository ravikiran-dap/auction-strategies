"""
engine/representations.py
=========================
Track 4 multi-option state representations & zero-torch pure-NumPy inference.

Three representations for systematic bake-off:
  - Option A (CleanSignals): de-leaked global signals + explicit surplus-deployment
    & regime features + observable opponent set `[9, 10]`.
  - Option B (HybridEntity): Option A global/ScheduleIndex signals + multi-set
    cross-attention over Top-16 Remaining Pool `[16, 8]`, Active Opponents `[9, 10]`,
    and Last-12 Sales Tape `[12, 6]`.
  - Option C (EntityTransformer): lightweight Set Transformer (`d_model=48`, 2 layers)
    over raw entity sets (`CurrentLot [1, 16]`, `MyRoster [16, 10]`,
    `RemainingPool [16, 10]`, `Opponents [9, 9]`, `SalesTape [12, 6]`) with
    near-zero hand-crafted summary heuristics.
"""

from __future__ import annotations

import heapq
import math
from typing import TYPE_CHECKING, Optional

import numpy as np

from .features import (
    ATTN_GLOBAL_DIM,
    MAX_OPPONENTS,
    OPP_FEATURE_DIM,
    ScheduleIndex,
    extract_attention_obs,
    get_schedule_index,
    shrunk_points,
)
from .market import _resolve_vorp

if TYPE_CHECKING:
    from .market import MarketAnalyzer
    from .strategies import Manager

SURPLUS_SIGNAL_DIM = 8
OPTION_A_GLOBAL_DIM = ATTN_GLOBAL_DIM + SURPLUS_SIGNAL_DIM  # 72 + 8 = 80

POOL_TOKEN_COUNT = 16
POOL_TOKEN_DIM = 8
TAPE_TOKEN_COUNT = 12
TAPE_TOKEN_DIM = 6

ROSTER_TOKEN_COUNT = 16
ROSTER_TOKEN_DIM = 10
ENTITY_LOT_DIM = 16
ENTITY_ROSTER_DIM = 10
ENTITY_POOL_DIM = 10
ENTITY_OPP_DIM = 9
ENTITY_TAPE_DIM = 6

ENTITY_D_MODEL = 48
ENTITY_N_HEADS = 4
ENTITY_D_FF = 96
ENTITY_N_LAYERS = 2

_ROLE_TO_IDX = {"BAT": 0, "BOWL": 1, "AR": 2, "WK": 3}
_ROLE_TO_NORM = {"BAT": 0.0, "BOWL": 1.0 / 3.0, "AR": 2.0 / 3.0, "WK": 1.0}


def _safe_clip(arr: np.ndarray, lo: float = -5.0, hi: float = 5.0) -> np.ndarray:
    return np.clip(np.nan_to_num(arr, nan=0.0, posinf=hi, neginf=lo), lo, hi).astype(np.float32)


def _compute_surplus_regime_signals(
    agent: "Manager",
    state: dict,
    market: Optional["MarketAnalyzer"],
    remaining: list[dict],
) -> np.ndarray:
    """Compute 8 observable surplus-deployment & room-regime features."""
    t1_rem = 0
    t2_rem = 0
    quality_lots = 0
    for p in remaining:
        t = int(p.get("tier", 3))
        if t == 1:
            t1_rem += 1
        elif t == 2:
            t2_rem += 1
        if float(p.get("projected_points", 0.0)) >= 65.0:
            quality_lots += 1

    t12_rem = t1_rem + t2_rem
    deployable_cash = max(0.0, agent.purse - 1.0 * max(0, agent.slots))
    surplus_vs_t12 = min(3.0, deployable_cash / max(1.0, t12_rem * 4.0))
    slots_vs_quality = min(2.0, float(agent.slots) / max(1.0, float(quality_lots)))

    slots_done = max(0, agent.max_roster - agent.slots)
    spent = max(0.0, agent.total_purse - agent.purse)
    spend_pace_lag = max(
        -1.0,
        min(
            1.0,
            (slots_done / max(1, agent.max_roster)) - (spent / max(1.0, agent.total_purse)),
        ),
    )

    starting_pace = agent.total_purse / max(1, agent.max_roster)
    cps_excess = max(-1.0, min(3.0, (agent.cash_per_slot / max(0.5, starting_pace)) - 1.0))
    rem_frac = min(1.0, float(state.get("players_remaining", len(remaining))) / 160.0)
    late_surplus_pressure = min(3.0, (1.0 - rem_frac) * max(0.0, cps_excess))

    agent_states = state.get("agent_states", {})
    total_open_slots = sum(int(st.get("slots", 0)) for st in agent_states.values())
    t12_vs_table_slots = min(2.0, float(t12_rem) / max(1.0, float(total_open_slots)))

    recent_t1_ratio = (
        min(3.0, float(market.t1_premium_ratio)) / 3.0 if market is not None else (1.0 / 3.0)
    )

    opp_cps_ratios: list[float] = []
    for nm, st in agent_states.items():
        if nm == agent.name:
            continue
        sl = int(st.get("slots", 0))
        if sl > 0:
            opp_cps_ratios.append((float(st.get("purse", 0.0)) / sl) / max(0.5, starting_pace))
    if len(opp_cps_ratios) >= 2:
        mean_c = sum(opp_cps_ratios) / len(opp_cps_ratios)
        var_c = sum((c - mean_c) ** 2 for c in opp_cps_ratios) / len(opp_cps_ratios)
        field_cps_disp = min(2.0, math.sqrt(var_c))
    else:
        field_cps_disp = 0.0

    return _safe_clip(
        np.asarray(
            [
                surplus_vs_t12,
                slots_vs_quality,
                spend_pace_lag,
                cps_excess,
                late_surplus_pressure,
                t12_vs_table_slots,
                recent_t1_ratio,
                field_cps_disp,
            ],
            dtype=np.float32,
        )
    )


def extract_sales_tape(
    market: Optional["MarketAnalyzer"],
    state: dict | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract Last-12 Sales Tape tokens `[12, 6]` + `tape_mask [12]`.

    Columns:
      0: sold_flag (1.0 sold, 0.0 unsold)
      1: tier / 3.0
      2: min(5.0, hammer_to_base_ratio) / 5.0
      3: min(4.0, hammer_to_dyn_vorp_ratio) / 4.0
      4: min(3.0, buyer_remaining_cps_ratio) / 3.0
      5: lot_progress in [0, 1]
    """
    tape_mat = np.zeros((TAPE_TOKEN_COUNT, TAPE_TOKEN_DIM), dtype=np.float32)
    tape_mask = np.zeros((TAPE_TOKEN_COUNT,), dtype=np.float32)
    if market is None:
        return tape_mat, tape_mask

    events = getattr(market, "recent_events", None)
    if events:
        tail = events[-TAPE_TOKEN_COUNT:]
        for i, ev in enumerate(reversed(tail)):
            tape_mat[i, 0] = float(ev.get("sold", 0.0))
            tape_mat[i, 1] = float(ev.get("tier", 3)) / 3.0
            tape_mat[i, 2] = min(5.0, float(ev.get("hammer_to_base", 0.0))) / 5.0
            tape_mat[i, 3] = min(4.0, float(ev.get("hammer_to_dyn_vorp", 0.0))) / 4.0
            tape_mat[i, 4] = min(3.0, float(ev.get("buyer_rem_cps_ratio", 0.0))) / 3.0
            tape_mat[i, 5] = min(1.0, max(0.0, float(ev.get("lot_progress", 0.0))))
            tape_mask[i] = 1.0
        return _safe_clip(tape_mat, 0.0, 1.0), tape_mask

    sales = getattr(market, "_sales", None)
    if sales:
        tail_sales = sales[-TAPE_TOKEN_COUNT:]
        agent_states = state.get("agent_states", {}) if state is not None else {}
        total_sales = len(sales)
        for i, rec in enumerate(reversed(tail_sales)):
            b_ratio = 1.0
            if rec.buyer in agent_states:
                st = agent_states[rec.buyer]
                sl = max(1, int(st.get("slots", 1)))
                b_ratio = (float(st.get("purse", 0.0)) / sl) / 7.5
            fair = rec.vorp_fair_price if rec.vorp_fair_price > 0 else 1.0
            tape_mat[i, 0] = 1.0
            tape_mat[i, 1] = float(rec.tier) / 3.0
            tape_mat[i, 2] = min(5.0, float(rec.price) / 1.0) / 5.0
            tape_mat[i, 3] = min(4.0, float(rec.price) / fair) / 4.0
            tape_mat[i, 4] = min(3.0, b_ratio) / 3.0
            tape_mat[i, 5] = min(1.0, max(0.0, float(total_sales - i) / 160.0))
            tape_mask[i] = 1.0
        return _safe_clip(tape_mat, 0.0, 1.0), tape_mask

    return tape_mat, tape_mask


def extract_pool_tokens(
    agent: "Manager",
    player: dict,
    state: dict,
    remaining: list[dict],
    *,
    schedule_idx: ScheduleIndex | None = None,
    top1: list[float] | None = None,
    top2: list[float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract Top-16 Remaining Pool tokens `[16, 8]` + `pool_mask [16]`.

    Columns:
      0: role_norm (0, 0.33, 0.67, 1.0)
      1: is_same_role (1.0 if same role as current lot)
      2: tier / 3.0
      3: set_delta = (p_set - lot_set) / 12.0
      4: shrunk_pts_norm = shrunk_points(p) / 150.0
      5: marginal_score_norm = marginal_season_score / 2000.0
      6: dynamic_vorp_norm = _resolve_vorp / 120.0
      7: base_price_norm = base_price / 10.0
    """
    if schedule_idx is None:
        schedule_idx = get_schedule_index()
    my_roster = [e["player"] for e in agent.roster]
    if top1 is None or top2 is None:
        top1, top2 = schedule_idx.match_top2(my_roster)

    p_name = player.get("player_name", "")
    cur_role = player.get("role", "BAT")
    cur_set = float(player.get("auction_set", 12) or 12)

    candidates = [p for p in remaining if p.get("player_name") != p_name]
    top_cands = heapq.nlargest(
        POOL_TOKEN_COUNT,
        candidates,
        key=lambda x: float(x.get("projected_points", 0.0)),
    )

    pool_mat = np.zeros((POOL_TOKEN_COUNT, POOL_TOKEN_DIM), dtype=np.float32)
    pool_mask = np.zeros((POOL_TOKEN_COUNT,), dtype=np.float32)

    for i, p in enumerate(top_cands):
        r = p.get("role", "BAT")
        aset = float(p.get("auction_set", 12) or 12)
        m_score = schedule_idx.marginal_season_score(my_roster, p, top1=top1, top2=top2)
        dv = _resolve_vorp(p, state=state)
        pool_mat[i, 0] = _ROLE_TO_NORM.get(r, 0.0)
        pool_mat[i, 1] = 1.0 if r == cur_role else 0.0
        pool_mat[i, 2] = float(p.get("tier", 3)) / 3.0
        pool_mat[i, 3] = (aset - cur_set) / 12.0
        pool_mat[i, 4] = shrunk_points(p) / 150.0
        pool_mat[i, 5] = m_score / 2000.0
        pool_mat[i, 6] = dv / 120.0
        pool_mat[i, 7] = float(p.get("base_price", 1.0)) / 10.0
        pool_mask[i] = 1.0

    if top_cands:
        pool_mat[: len(top_cands)] = _safe_clip(pool_mat[: len(top_cands)], -3.0, 5.0)
    return pool_mat, pool_mask


# ── Option A: CleanSignals ────────────────────────────────────────────────────
def extract_option_a_obs(
    agent: "Manager",
    player: dict,
    state: dict,
    market: Optional["MarketAnalyzer"] = None,
    *,
    schedule_idx: ScheduleIndex | None = None,
    ablate_est_wtp: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Option A observation: `(global_vec [80], opp_mat [9, 10], opp_mask [9])`."""
    if schedule_idx is None:
        schedule_idx = get_schedule_index()
    g_base, opp_mat, opp_mask = extract_attention_obs(
        agent,
        player,
        state,
        market,
        schedule_idx=schedule_idx,
        ablate_est_wtp=ablate_est_wtp,
    )
    pool_by_role = state.get("pool_by_role", {})
    remaining = [p for plist in pool_by_role.values() for p in plist]
    surplus = _compute_surplus_regime_signals(agent, state, market, remaining)
    global_vec = _safe_clip(np.concatenate([g_base, surplus]).astype(np.float32))
    return global_vec, opp_mat, opp_mask


# ── Option B: HybridEntity ────────────────────────────────────────────────────
def extract_option_b_obs(
    agent: "Manager",
    player: dict,
    state: dict,
    market: Optional["MarketAnalyzer"] = None,
    *,
    schedule_idx: ScheduleIndex | None = None,
    ablate_est_wtp: bool = True,
) -> dict[str, np.ndarray]:
    """
    Option B observation dict:
      - global_vec: (80,)
      - pool_mat:   (16, 8),  pool_mask: (16,)
      - opp_mat:    (9, 10),  opp_mask:  (9,)
      - tape_mat:   (12, 6),  tape_mask: (12,)
    """
    if schedule_idx is None:
        schedule_idx = get_schedule_index()
    g_base, opp_mat, opp_mask = extract_attention_obs(
        agent,
        player,
        state,
        market,
        schedule_idx=schedule_idx,
        ablate_est_wtp=ablate_est_wtp,
    )
    pool_by_role = state.get("pool_by_role", {})
    remaining = [p for plist in pool_by_role.values() for p in plist]
    surplus = _compute_surplus_regime_signals(agent, state, market, remaining)
    global_vec = _safe_clip(np.concatenate([g_base, surplus]).astype(np.float32))

    my_roster = [e["player"] for e in agent.roster]
    top1, top2 = schedule_idx.match_top2(my_roster)
    pool_mat, pool_mask = extract_pool_tokens(
        agent, player, state, remaining, schedule_idx=schedule_idx, top1=top1, top2=top2
    )
    tape_mat, tape_mask = extract_sales_tape(market, state=state)

    return {
        "global_vec": global_vec,
        "pool_mat": pool_mat,
        "pool_mask": pool_mask,
        "opp_mat": opp_mat,
        "opp_mask": opp_mask,
        "tape_mat": tape_mat,
        "tape_mask": tape_mask,
    }


# ── Option C: EntityTransformer ───────────────────────────────────────────────
def extract_option_c_obs(
    agent: "Manager",
    player: dict,
    state: dict,
    market: Optional["MarketAnalyzer"] = None,
    *,
    schedule_idx: ScheduleIndex | None = None,
) -> dict[str, np.ndarray]:
    """
    Option C observation dict over 5 raw entity sets (near-zero summary heuristics):
      - lot_vec:     (16,)
      - roster_mat:  (16, 10), roster_mask: (16,)
      - pool_mat:    (16, 10), pool_mask:   (16,)
      - opp_mat:     (9, 9),   opp_mask:    (9,)
      - tape_mat:    (12, 6),  tape_mask:   (12,)
    """
    if schedule_idx is None:
        schedule_idx = get_schedule_index()

    lot_role = player.get("role", "BAT")
    lot_team = player.get("ipl_team", "")
    lot_set = float(player.get("auction_set", 12) or 12)
    lot_name = player.get("player_name", "")
    max_tm = max(1, schedule_idx.max_team_matches)
    tm_matches = schedule_idx.team_matches

    # 1. CurrentLot + raw self scalars (16,)
    lot_vec = np.zeros((ENTITY_LOT_DIM,), dtype=np.float32)
    r_idx = _ROLE_TO_IDX.get(lot_role, -1)
    if 0 <= r_idx < 4:
        lot_vec[r_idx] = 1.0
    lot_vec[4] = float(player.get("tier", 3)) / 3.0
    lot_vec[5] = float(player.get("projected_points", 0.0)) / 150.0
    lot_vec[6] = shrunk_points(player) / 150.0
    lot_vec[7] = float(player.get("std_dev", 30.0)) / 80.0
    lot_vec[8] = float(player.get("base_price", 1.0)) / 10.0
    lot_vec[9] = lot_set / 12.0
    lot_vec[10] = len(tm_matches.get(lot_team, ())) / max_tm
    lot_vec[11] = agent.purse / 120.0
    lot_vec[12] = agent.slots / 16.0
    lot_vec[13] = agent.mandatory / 13.0
    lot_vec[14] = agent.cash_per_slot / 15.0
    lot_vec[15] = float(state.get("players_remaining", 0)) / 160.0
    lot_vec = _safe_clip(lot_vec)

    # 2. MyRoster (16, 10)
    roster_mat = np.zeros((ROSTER_TOKEN_COUNT, ROSTER_TOKEN_DIM), dtype=np.float32)
    roster_mask = np.zeros((ROSTER_TOKEN_COUNT,), dtype=np.float32)
    for i, entry in enumerate(agent.roster[:ROSTER_TOKEN_COUNT]):
        rp = entry["player"]
        rr = rp.get("role", "BAT")
        ri = _ROLE_TO_IDX.get(rr, -1)
        if 0 <= ri < 4:
            roster_mat[i, ri] = 1.0
        roster_mat[i, 4] = float(rp.get("tier", 3)) / 3.0
        roster_mat[i, 5] = float(rp.get("projected_points", 0.0)) / 150.0
        roster_mat[i, 6] = float(entry.get("price", 0.0)) / 30.0
        roster_mat[i, 7] = 1.0 if (lot_team and rp.get("ipl_team") == lot_team) else 0.0
        roster_mat[i, 8] = 1.0 if rr == lot_role else 0.0
        roster_mat[i, 9] = len(tm_matches.get(rp.get("ipl_team", ""), ())) / max_tm
        roster_mask[i] = 1.0
    if agent.roster:
        n_r = min(len(agent.roster), ROSTER_TOKEN_COUNT)
        roster_mat[:n_r] = _safe_clip(roster_mat[:n_r])

    # 3. RemainingPool (16, 10)
    pool_by_role = state.get("pool_by_role", {})
    remaining = [p for plist in pool_by_role.values() for p in plist if p.get("player_name") != lot_name]
    top_rem = heapq.nlargest(
        POOL_TOKEN_COUNT,
        remaining,
        key=lambda x: float(x.get("projected_points", 0.0)),
    )

    pool_mat = np.zeros((POOL_TOKEN_COUNT, ENTITY_POOL_DIM), dtype=np.float32)
    pool_mask = np.zeros((POOL_TOKEN_COUNT,), dtype=np.float32)
    for i, p in enumerate(top_rem):
        pr = p.get("role", "BAT")
        pi = _ROLE_TO_IDX.get(pr, -1)
        if 0 <= pi < 4:
            pool_mat[i, pi] = 1.0
        pool_mat[i, 4] = float(p.get("tier", 3)) / 3.0
        pool_mat[i, 5] = float(p.get("projected_points", 0.0)) / 150.0
        pool_mat[i, 6] = float(p.get("base_price", 1.0)) / 10.0
        pool_mat[i, 7] = 1.0 if (lot_team and p.get("ipl_team") == lot_team) else 0.0
        pool_mat[i, 8] = 1.0 if pr == lot_role else 0.0
        pool_mat[i, 9] = (float(p.get("auction_set", 12) or 12) - lot_set) / 12.0
        pool_mask[i] = 1.0
    if top_rem:
        pool_mat[: len(top_rem)] = _safe_clip(pool_mat[: len(top_rem)])

    # 4. Active Opponents (9, 9) — observable state only
    active_opps = [
        (nm, st)
        for nm, st in state.get("agent_states", {}).items()
        if nm != agent.name and int(st.get("slots", 0)) > 0
    ]
    active_opps.sort(key=lambda item: float(item[1].get("purse", 0.0)), reverse=True)
    active_opps = active_opps[:MAX_OPPONENTS]

    opp_mat = np.zeros((MAX_OPPONENTS, ENTITY_OPP_DIM), dtype=np.float32)
    opp_mask = np.zeros((MAX_OPPONENTS,), dtype=np.float32)
    lot_tier = int(player.get("tier", 3))
    for i, (opp_name, st) in enumerate(active_opps):
        purse = float(st.get("purse", 0.0))
        slots = max(1, int(st.get("slots", 0)))
        mand = int(st.get("mandatory", 0))
        opp_roster = st.get("roster_players", [])
        opp_max_bid = max(0.0, purse - 1.0 * max(0, mand - 1))
        opp_role_cnt = sum(1 for op in opp_roster if op.get("role") == lot_role)
        opp_team_cnt = sum(1 for op in opp_roster if lot_team and op.get("ipl_team") == lot_team)
        opp_pts_sum = sum(float(op.get("projected_points", 0.0)) for op in opp_roster)
        buyer_mult = market.buyer_pay_ratio(opp_name, lot_tier) if market is not None else 1.0

        opp_mat[i, 0] = purse / 120.0
        opp_mat[i, 1] = slots / 16.0
        opp_mat[i, 2] = mand / 13.0
        opp_mat[i, 3] = (purse / slots) / 15.0
        opp_mat[i, 4] = opp_max_bid / 120.0
        opp_mat[i, 5] = opp_role_cnt / 6.0
        opp_mat[i, 6] = opp_team_cnt / 4.0
        opp_mat[i, 7] = buyer_mult
        opp_mat[i, 8] = opp_pts_sum / 1500.0
        opp_mask[i] = 1.0
    if active_opps:
        opp_mat[: len(active_opps)] = _safe_clip(opp_mat[: len(active_opps)])

    # 5. SalesTape (12, 6)
    tape_mat, tape_mask = extract_sales_tape(market, state=state)

    return {
        "lot_vec": lot_vec,
        "roster_mat": roster_mat,
        "roster_mask": roster_mask,
        "pool_mat": pool_mat,
        "pool_mask": pool_mask,
        "opp_mat": opp_mat,
        "opp_mask": opp_mask,
        "tape_mat": tape_mat,
        "tape_mask": tape_mask,
    }


# ── Pure-NumPy Forward Passes (exact PyTorch parity) ──────────────────────────
def _norm_vec(x: np.ndarray, mean: np.ndarray, std: np.ndarray, clip_v: float) -> np.ndarray:
    return np.clip((x - mean) / (std + 1e-8), -clip_v, clip_v).astype(np.float32)


def _cross_attend_set(
    gx: np.ndarray,
    set_mat: np.ndarray,
    set_mask: np.ndarray,
    s_mean: np.ndarray,
    s_std: np.ndarray,
    W_enc: np.ndarray,
    b_enc: np.ndarray,
    W_q: np.ndarray,
    b_q: np.ndarray,
    clip_v: float,
    temp: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Masked dot-product cross-attention + max-pool over one entity set."""
    d_emb = W_enc.shape[0]
    n_active = float(set_mask.sum())
    if n_active <= 0.5:
        z = np.zeros((d_emb,), dtype=np.float32)
        return z, z

    sx = _norm_vec(set_mat, s_mean, s_std, clip_v)
    e = np.tanh(sx @ W_enc.T + b_enc)
    q = gx @ W_q.T + b_q
    scores = (e @ q) / (math.sqrt(float(d_emb)) * max(1e-3, float(temp)))
    scores = np.where(set_mask > 0.5, scores, -1e9)
    w = np.exp(scores - np.max(scores)) * set_mask
    w_sum = float(w.sum())
    if w_sum > 1e-12:
        w = w / w_sum
    else:
        w = set_mask / n_active
    attn_ctx = (w @ e).astype(np.float32)
    e_masked = np.where(set_mask[:, None] > 0.5, e, -1e9)
    max_pool = np.max(e_masked, axis=0).astype(np.float32)
    return attn_ctx, max_pool


def forward_option_a_numpy(
    global_vec: np.ndarray,
    opp_mat: np.ndarray,
    opp_mask: np.ndarray,
    weights: dict[str, np.ndarray],
) -> tuple[float, float]:
    """Pure-NumPy forward pass for Option A (`CleanSignals`), returning `(logit_bid, mu_wtp)`."""
    clip_v = float(weights["obs_clip"].item()) if "obs_clip" in weights else 10.0
    gx = _norm_vec(global_vec, weights["g_mean"], weights["g_std"], clip_v)
    opp_ctx, opp_max = _cross_attend_set(
        gx,
        opp_mat,
        opp_mask,
        weights["o_mean"],
        weights["o_std"],
        weights["W_opp"],
        weights["b_opp"],
        weights["W_q"],
        weights["b_q"],
        clip_v,
    )
    fused = np.concatenate([gx, opp_ctx, opp_max]).astype(np.float32)
    h1 = np.tanh(fused @ weights["W0"].T + weights["b0"])
    h2 = np.tanh(h1 @ weights["W1"].T + weights["b1"])
    mu_wtp = float(np.tanh(h2 @ weights["W2"].T + weights["b2"])[0])
    logit_bid = float((h2 @ weights["bid_head_w"].T + weights["bid_head_b"])[0])
    return logit_bid, mu_wtp


def forward_option_b_numpy(
    obs: dict[str, np.ndarray],
    weights: dict[str, np.ndarray],
) -> tuple[float, float]:
    """Pure-NumPy forward pass for Option B (`HybridEntity`), returning `(logit_bid, mu_wtp)`."""
    clip_v = float(weights["obs_clip"].item()) if "obs_clip" in weights else 10.0
    gx = _norm_vec(obs["global_vec"], weights["g_mean"], weights["g_std"], clip_v)

    pool_ctx, pool_max = _cross_attend_set(
        gx,
        obs["pool_mat"],
        obs["pool_mask"],
        weights["p_mean"],
        weights["p_std"],
        weights["W_pool"],
        weights["b_pool"],
        weights["W_q_pool"],
        weights["b_q_pool"],
        clip_v,
    )
    opp_ctx, opp_max = _cross_attend_set(
        gx,
        obs["opp_mat"],
        obs["opp_mask"],
        weights["o_mean"],
        weights["o_std"],
        weights["W_opp"],
        weights["b_opp"],
        weights["W_q_opp"],
        weights["b_q_opp"],
        clip_v,
    )
    tape_temp = float(weights["tape_temp"].item()) if "tape_temp" in weights else 1.0
    tape_ctx, tape_max = _cross_attend_set(
        gx,
        obs["tape_mat"],
        obs["tape_mask"],
        weights["t_mean"],
        weights["t_std"],
        weights["W_tape"],
        weights["b_tape"],
        weights["W_q_tape"],
        weights["b_q_tape"],
        clip_v,
        temp=tape_temp,
    )

    fused = np.concatenate(
        [gx, pool_ctx, pool_max, opp_ctx, opp_max, tape_ctx, tape_max]
    ).astype(np.float32)
    h1 = np.tanh(fused @ weights["W0"].T + weights["b0"])
    h2 = np.tanh(h1 @ weights["W1"].T + weights["b1"])
    mu_wtp = float(np.tanh(h2 @ weights["W2"].T + weights["b2"])[0])
    logit_bid = float((h2 @ weights["bid_head_w"].T + weights["bid_head_b"])[0])
    return logit_bid, mu_wtp


def _layer_norm_np(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return ((x - mean) / np.sqrt(var + eps)) * gamma + beta


def forward_option_c_numpy(
    obs: dict[str, np.ndarray],
    weights: dict[str, np.ndarray],
) -> tuple[float, float]:
    """
    Pure-NumPy forward pass for Option C (`EntityTransformer`, d_model=48, 2 layers).
    Runs self-attention strictly over active (unmasked) entity tokens for speed.
    """
    clip_v = float(weights["obs_clip"].item()) if "obs_clip" in weights else 10.0
    d_model = int(weights["d_model"].item()) if "d_model" in weights else ENTITY_D_MODEL
    n_heads = int(weights["n_heads"].item()) if "n_heads" in weights else ENTITY_N_HEADS
    n_layers = int(weights["n_layers"].item()) if "n_layers" in weights else ENTITY_N_LAYERS
    d_head = d_model // n_heads
    inv_sqrt_dh = 1.0 / math.sqrt(float(d_head))
    type_emb = weights["type_emb"]  # (5, d_model)

    # 1. Embed active tokens per entity type
    lot_x = _norm_vec(obs["lot_vec"], weights["lot_mean"], weights["lot_std"], clip_v)
    t_lot = (lot_x @ weights["W_in_lot"].T + weights["b_in_lot"] + type_emb[0])[None, :]

    tokens = [t_lot]
    counts = [1]
    set_specs = (
        ("roster_mat", "roster_mask", "r_mean", "r_std", "W_in_ros", "b_in_ros", 1),
        ("pool_mat", "pool_mask", "p_mean", "p_std", "W_in_pool", "b_in_pool", 2),
        ("opp_mat", "opp_mask", "o_mean", "o_std", "W_in_opp", "b_in_opp", 3),
        ("tape_mat", "tape_mask", "t_mean", "t_std", "W_in_tape", "b_in_tape", 4),
    )
    for m_key, mk_key, mean_k, std_k, w_k, b_k, tid in set_specs:
        active = obs[mk_key] > 0.5
        cnt = int(active.sum())
        counts.append(cnt)
        if cnt > 0:
            sx = _norm_vec(obs[m_key][active], weights[mean_k], weights[std_k], clip_v)
            emb = sx @ weights[w_k].T + weights[b_k] + type_emb[tid]
            tokens.append(emb.astype(np.float32))

    h = np.concatenate(tokens, axis=0).astype(np.float32)  # (N_act, d_model)
    n_tok = h.shape[0]

    # 2. Pre-LN Transformer Encoder layers
    for layer_idx in range(n_layers):
        p = f"L{layer_idx}_"
        ln1 = _layer_norm_np(h, weights[p + "ln1_g"], weights[p + "ln1_b"])
        qkv = ln1 @ weights[p + "W_qkv"].T + weights[p + "b_qkv"]  # (N, 3*D)
        qkv = qkv.reshape(n_tok, 3, n_heads, d_head)
        q = np.transpose(qkv[:, 0], (1, 0, 2))  # (H, N, Dh)
        k = np.transpose(qkv[:, 1], (1, 0, 2))
        v = np.transpose(qkv[:, 2], (1, 0, 2))

        scores = (q @ np.transpose(k, (0, 2, 1))) * inv_sqrt_dh  # (H, N, N)
        scores -= np.max(scores, axis=-1, keepdims=True)
        w = np.exp(scores)
        w /= np.sum(w, axis=-1, keepdims=True)
        attn_out = np.transpose(w @ v, (1, 0, 2)).reshape(n_tok, d_model)
        h = h + (attn_out @ weights[p + "W_out"].T + weights[p + "b_out"])

        ln2 = _layer_norm_np(h, weights[p + "ln2_g"], weights[p + "ln2_b"])
        ff = np.tanh(ln2 @ weights[p + "W_ff1"].T + weights[p + "b_ff1"])
        h = h + (ff @ weights[p + "W_ff2"].T + weights[p + "b_ff2"])

    h = _layer_norm_np(h, weights["ln_f_g"], weights["ln_f_b"])

    # 3. Pool per entity set and readout
    pools = [h[0]]
    offset = 1
    for cnt in counts[1:]:
        if cnt > 0:
            pools.append(h[offset : offset + cnt].mean(axis=0))
            offset += cnt
        else:
            pools.append(np.zeros((d_model,), dtype=np.float32))

    rep = np.concatenate(pools, axis=0).astype(np.float32)  # (5 * d_model,)
    hid = np.tanh(rep @ weights["W_head"].T + weights["b_head"])
    mu_wtp = float(np.tanh(hid @ weights["wtp_head_w"].T + weights["wtp_head_b"])[0])
    logit_bid = float((hid @ weights["bid_head_w"].T + weights["bid_head_b"])[0])
    return logit_bid, mu_wtp
