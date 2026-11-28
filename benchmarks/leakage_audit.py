"""
benchmarks/leakage_audit.py
===========================
Track 0 — Overfitting & Feature-Leakage Quantification Suite.

Computes:
  - ``NAR = (win_rate - 1/N) / (1 - 1/N)``
  - ``NAR_ID`` (vs 22 standard built-in strategies, variable 6-10 teams)
  - ``NAR_OOD`` (vs held-out ``ood_blackboxes`` + mixed configs, 6-10 teams)
  - ``GR_OOD = NAR_OOD / max(1e-6, NAR_ID)`` and ``delta_OOD = NAR_ID - NAR_OOD``
  - ``delta_Belief`` across ``belief_sigma in [0.0, 0.15, 0.25, 0.30]`` with
    ``K=64`` stochastic seasons
  - Feature-Group ``LeakageIndex`` audit for ``RLAttentionBidder``
    (``opp_wtp_heuristics``, ``market_tape``, ``lookahead_cliffs``, ``shadow_price``)
  - Pass-rate & suboptimal T3 filler acquisition rate
  - Lightweight CEM adversarial counter-bidder exploitability probe
  - ``RobustScore = 0.30 * NAR_ID + 0.45 * NAR_OOD + 0.25 * min(NAR_ID, NAR_OOD, NAR_Belief0.25)``

CLI usage:
    python -m benchmarks.leakage_audit --out benchmarks/v2_leakage_baseline.json
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.ood_blackboxes import sample_ood_opponents
from engine.auction import MIN_BID, run_auction
from engine.features import FEATURE_NAMES, extract_attention_obs
from engine.pta_strategies import register_pta_strategies
from engine.rl_agent import (
    DEFAULT_ATTN_POLICY_PATH,
    RLAttentionBidder,
    RLAttentionBidderParams,
    action_to_wtp,
    load_policy_weights,
)
from engine.stochastic import (
    perturb_pool_for_opponent,
    stochastic_season_scores,
    wrap_agent_private_pool,
)
from engine.strategies import STRATEGY_REGISTRY, Manager, StrategyParams, instantiate

register_pta_strategies()

# ── Standard 22 non-RL built-in strategies for ID baseline ───────────────────
ID_OPPONENT_POOL: tuple[str, ...] = tuple(
    nm for nm in STRATEGY_REGISTRY if nm not in ("RLBidder", "RLAttentionBidder")
)

# ── Feature-group index definitions derived dynamically from FEATURE_NAMES ───
def _idx(names: list[str]) -> list[int]:
    return [FEATURE_NAMES.index(n) for n in names]


FEATURE_GROUPS: dict[str, dict[str, list[int]]] = {
    "opp_wtp_heuristics": {
        "global_cols": _idx([
            "max_opp_wtp_norm",
            "second_opp_wtp_norm",
            "max_opp_vs_my_cps",
            "contender_frac",
            "strong_contender_frac",
        ]),
        "opp_cols": [8],  # est_wtp / my_cps
    },
    "market_tape": {
        "global_cols": _idx([
            "cr_per_vorp_norm",
            "market_premium_ratio_norm",
            "tier_premium_ratio_norm",
            "role_premium_ratio_norm",
            "unsold_rate",
            "expected_price_norm",
            "expected_price_vs_cps",
        ]),
        "opp_cols": [5],  # buyer_mult
    },
    "lookahead_cliffs": {
        "global_cols": _idx([
            "role_alts_near_norm",
            "role_alts_later_norm",
            "team_alts_norm",
            "t1_rem_frac",
            "t2_rem_frac",
            "marginal_role_cliff_frac",
            "marginal_team_cliff_frac",
        ]),
        "opp_cols": [],
    },
    "shadow_price": {
        "global_cols": _idx([
            "my_projected_score_norm",
            "shadow_price_norm",
            "break_even_price_norm",
            "value_surplus_ratio",
        ]),
        "opp_cols": [],
    },
}


# ── Core Metrics ─────────────────────────────────────────────────────────────
def compute_nar(win_rate: float, field_size: float) -> float:
    """Normalized Advantage over Random: (win_rate - 1/N) / (1 - 1/N)."""
    if field_size <= 1.0:
        return 0.0
    baseline = 1.0 / float(field_size)
    denom = max(1e-9, 1.0 - baseline)
    return (float(win_rate) - baseline) / denom


def compute_robust_score(nar_id: float, nar_ood: float, nar_belief_025: float) -> float:
    """Worst-case weighted robustness score across ID, OOD, and Belief0.25."""
    return (
        0.30 * float(nar_id)
        + 0.45 * float(nar_ood)
        + 0.25 * min(float(nar_id), float(nar_ood), float(nar_belief_025))
    )


def compute_role_medians(pool: list[dict]) -> dict[str, float]:
    """Median projected_points per role across the player pool."""
    by_role: dict[str, list[float]] = {}
    for p in pool:
        by_role.setdefault(p.get("role", "BAT"), []).append(float(p["projected_points"]))
    return {
        role: float(np.median(vals)) if vals else 50.0
        for role, vals in by_role.items()
    }


# ── Instrumentation for Pass-Rate & Suboptimal T3 Filler Acquisition ─────────
def _attach_behavior_tracker(agent: Manager, role_medians: dict[str, float]) -> dict[str, int]:
    """Wrap agent.bid and agent.buy non-invasively to track passes and T3 fillers."""
    stats = {
        "eligible_lots": 0,
        "passes": 0,
        "buys": 0,
        "suboptimal_t3_early": 0,      # rnd==1, T3, pts < role_med, slots > 4
        "suboptimal_t3_optional": 0,   # rnd==1, T3, pts < role_med, mandatory == 0, slots > 1
        "suboptimal_t3_filler": 0,     # union of early or optional Round-1 T3 filler
    }
    current_rnd = {"rnd": 1}

    orig_bid = agent.bid.__func__  # type: ignore[attr-defined]
    orig_buy = agent.buy.__func__  # type: ignore[attr-defined]

    def _tracked_bid(self: Manager, player: dict, state: dict, rnd: int) -> float:
        current_rnd["rnd"] = rnd
        wtp = orig_bid(self, player, state, rnd)
        floor = float(player.get("base_price", MIN_BID))
        if self.slots > 0 and self.max_bid >= floor:
            stats["eligible_lots"] += 1
            if wtp < floor:
                stats["passes"] += 1
        return wtp

    def _tracked_buy(self: Manager, player: dict, price: float) -> None:
        slots_before = self.slots
        mand_before = self.mandatory
        orig_buy(self, player, price)
        stats["buys"] += 1
        rnd = current_rnd["rnd"]
        tier = int(player.get("tier", 3))
        role = player.get("role", "BAT")
        pts = float(player.get("projected_points", 0.0))
        role_med = role_medians.get(role, 50.0)
        if rnd == 1 and tier >= 3 and pts < role_med:
            early = slots_before > 4
            optional = mand_before == 0 and slots_before > 1
            if early:
                stats["suboptimal_t3_early"] += 1
            if optional:
                stats["suboptimal_t3_optional"] += 1
            if early or optional:
                stats["suboptimal_t3_filler"] += 1

    agent.bid = types.MethodType(_tracked_bid, agent)
    agent.buy = types.MethodType(_tracked_buy, agent)
    return stats


# ── Ablated Attention Forward Wrapper (Supports 1-Head & 2-Head .npz) ────────
def _forward_attention_weights(
    global_vec: np.ndarray,
    opp_mat: np.ndarray,
    opp_mask: np.ndarray,
    weights: dict[str, np.ndarray],
    base_price: float,
    agent: Manager,
    player: dict,
) -> float:
    """Run pure-NumPy attention forward supporting legacy 1-head and 2-head .npz."""
    obs_clip = float(weights["obs_clip"].item()) if "obs_clip" in weights else 10.0
    gx = (global_vec - weights["g_mean"]) / (weights["g_std"] + 1e-8)
    gx = np.clip(gx, -obs_clip, obs_clip)
    ox = (opp_mat - weights["o_mean"]) / (weights["o_std"] + 1e-8)
    ox = np.clip(ox, -obs_clip, obs_clip)

    e = np.tanh(ox @ weights["W_opp"].T + weights["b_opp"])
    q = gx @ weights["W_q"].T + weights["b_q"]
    d_emb = e.shape[-1]

    if float(opp_mask.sum()) > 0.5:
        scores = (e @ q) / math.sqrt(float(d_emb))
        scores = np.where(opp_mask > 0.5, scores, -1e9)
        w = np.exp(scores - np.max(scores)) * opp_mask
        w_sum = float(w.sum())
        w = w / w_sum if w_sum > 1e-12 else opp_mask / float(opp_mask.sum())
        attn_ctx = w @ e
        e_masked = np.where(opp_mask[:, None] > 0.5, e, -1e9)
        max_pool = np.max(e_masked, axis=0)
    else:
        attn_ctx = np.zeros((d_emb,), dtype=np.float32)
        max_pool = np.zeros((d_emb,), dtype=np.float32)

    fused = np.concatenate([gx, attn_ctx, max_pool]).astype(np.float32)
    h1 = np.tanh(fused @ weights["W0"].T + weights["b0"])
    h2 = np.tanh(h1 @ weights["W1"].T + weights["b1"])

    if "bid_head_w" in weights:
        logit_bid = float((h2 @ weights["bid_head_w"].T + weights["bid_head_b"])[0])
        prob_bid = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit_bid))))
        if prob_bid < 0.5:
            return 0.0
        mu_wtp = float(np.tanh(h2 @ weights["W2"].T + weights["b2"])[0])
        wtp = action_to_wtp(mu_wtp, agent, player)
        return min(agent.max_bid, max(base_price, wtp))

    a = float(np.tanh(h2 @ weights["W2"].T + weights["b2"])[0])
    return action_to_wtp(a, agent, player)


def make_ablated_rl_attention_agent(
    *,
    name: str = "RLAttentionBidder",
    policy_path: str | Path | None = None,
    ablate_global_cols: list[int] | None = None,
    ablate_opp_cols: list[int] | None = None,
) -> RLAttentionBidder:
    """Instantiate an RLAttentionBidder with selected feature columns zeroed out."""
    agent = RLAttentionBidder(
        name=name,
        params=RLAttentionBidderParams(),
        policy_path=policy_path,
    )
    g_cols = ablate_global_cols or []
    o_cols = ablate_opp_cols or []
    if not g_cols and not o_cols:
        return agent

    def _ablated_wtp(self: RLAttentionBidder, player: dict, state: dict, rnd: int) -> float:
        if self.slots == 0:
            return 0.0
        g_vec, o_mat, o_mask = extract_attention_obs(self, player, state, self._market)
        if g_cols:
            g_vec = g_vec.copy()
            g_vec[g_cols] = 0.0
        if o_cols:
            o_mat = o_mat.copy()
            o_mat[:, o_cols] = 0.0
        p = self.policy_path if self.policy_path is not None else DEFAULT_ATTN_POLICY_PATH
        weights = load_policy_weights(p)
        if weights is None:
            return 0.0
        base_price = float(player.get("base_price", 0.5))
        return _forward_attention_weights(g_vec, o_mat, o_mask, weights, base_price, self, player)

    agent.willingness_to_pay = types.MethodType(_ablated_wtp, agent)
    return agent


# ── Core Suite Evaluator ─────────────────────────────────────────────────────
def evaluate_suite(
    target_factory: Callable[[], Manager],
    pool: list[dict],
    *,
    mode: str = "id",
    n_auctions: int = 40,
    field_range: tuple[int, int] = (6, 10),
    belief_sigma: float = 0.0,
    stochastic_seasons: int = 0,
    seed: int = 42,
    evolved_opps: bool = True,
) -> dict[str, float]:
    """
    Evaluate ``target_factory()`` across ``n_auctions`` tables of size ``field_range``.

    Args:
        mode: ``"id"`` (22 built-in strategies) or ``"ood"`` (5 held-out blackboxes).
        belief_sigma: Private belief noise applied independently to each opponent.
        stochastic_seasons: If > 0, evaluates K Gamma season draws via
            ``stochastic_season_scores()``; otherwise deterministic ``season_score()``.
    """
    role_medians = compute_role_medians(pool)
    probe_target = target_factory()
    target_name = probe_target.name
    id_candidates = [nm for nm in ID_OPPONENT_POOL if nm != target_name]

    nars: list[float] = []
    win_shares: list[float] = []
    field_sizes: list[int] = []
    scores: list[float] = []
    budget_utils: list[float] = []
    agg_stats = {
        "eligible_lots": 0,
        "passes": 0,
        "buys": 0,
        "suboptimal_t3_early": 0,
        "suboptimal_t3_optional": 0,
        "suboptimal_t3_filler": 0,
    }

    for i in range(n_auctions):
        auc_seed = seed + i
        py_rng = random.Random(auc_seed)
        np_rng = np.random.default_rng(auc_seed)
        random.seed(auc_seed)

        fs = py_rng.randint(field_range[0], field_range[1])
        target = target_factory()
        t_stats = _attach_behavior_tracker(target, role_medians)

        if mode == "id":
            opp_names = py_rng.sample(id_candidates, min(fs - 1, len(id_candidates)))
            opps = [instantiate(nm, evolved=evolved_opps) for nm in opp_names]
        elif mode == "ood":
            opps = sample_ood_opponents(fs - 1, py_rng)
        else:
            raise ValueError(f"Unknown mode: {mode!r}")

        if belief_sigma > 0.0:
            for opp in opps:
                priv_pool = perturb_pool_for_opponent(
                    pool,
                    np_rng,
                    belief_sigma=belief_sigma,
                )
                wrap_agent_private_pool(opp, priv_pool)

        agents = [target] + opps
        run_auction([p.copy() for p in pool], agents, verbose=False)

        if stochastic_seasons > 0:
            sres = stochastic_season_scores(
                agents,
                n_seasons=stochastic_seasons,
                seed=np_rng,
            )
            ws = sres["win_shares"][target.name]
            sc = sres["expected_scores"][target.name]
        else:
            sim = {a.name: a.season_score() for a in agents}
            top = max(sim.values())
            winners = [nm for nm, val in sim.items() if val >= top - 1e-12]
            ws = (1.0 / len(winners)) if target.name in winners else 0.0
            sc = sim[target.name]

        n_tbl = len(agents)
        win_shares.append(ws)
        field_sizes.append(n_tbl)
        nars.append(compute_nar(ws, n_tbl))
        scores.append(sc)
        budget_utils.append(max(0.0, 1.0 - target.purse / max(1.0, target.total_purse)))

        for k in agg_stats:
            agg_stats[k] += t_stats[k]

    n_done = max(1, len(win_shares))
    return {
        "n_auctions": n_auctions,
        "avg_field_size": float(sum(field_sizes) / n_done),
        "win_rate": float(sum(win_shares) / n_done),
        "nar": float(sum(nars) / n_done),
        "avg_score": float(sum(scores) / n_done),
        "budget_utilization": float(sum(budget_utils) / n_done),
        "pass_rate": float(agg_stats["passes"] / max(1, agg_stats["eligible_lots"])),
        "suboptimal_t3_filler_rate": float(agg_stats["suboptimal_t3_filler"] / max(1, agg_stats["buys"])),
        "suboptimal_t3_early_rate": float(agg_stats["suboptimal_t3_early"] / max(1, agg_stats["buys"])),
        "suboptimal_t3_optional_rate": float(agg_stats["suboptimal_t3_optional"] / max(1, agg_stats["buys"])),
        "avg_buys": float(agg_stats["buys"] / n_done),
    }


# ── Feature-Group LeakageIndex Audit ─────────────────────────────────────────
def run_feature_leakage_audit(
    pool: list[dict],
    *,
    policy_path: str | Path | None = None,
    n_auctions: int = 24,
    field_range: tuple[int, int] = (6, 10),
    ood_belief_sigma: float = 0.18,
    stochastic_seasons: int = 64,
    seed: int = 1000,
) -> dict[str, dict]:
    """
    Compare ID vs (OOD + PrivateBelief) NAR when zeroing each feature group.

    Flags groups where removing the group hurts ID (``drop_ID > 0``) while
    OOD+PrivateBelief is unharmed or improved (``drop_OOD_PB <= 0``).
    """
    base_factory = lambda: make_ablated_rl_attention_agent(policy_path=policy_path)
    base_id = evaluate_suite(
        base_factory,
        pool,
        mode="id",
        n_auctions=n_auctions,
        field_range=field_range,
        belief_sigma=0.0,
        stochastic_seasons=0,
        seed=seed,
    )
    base_ood_pb = evaluate_suite(
        base_factory,
        pool,
        mode="ood",
        n_auctions=n_auctions,
        field_range=field_range,
        belief_sigma=ood_belief_sigma,
        stochastic_seasons=stochastic_seasons,
        seed=seed + 500,
    )

    group_reports: dict[str, dict] = {}
    for gname, cols in FEATURE_GROUPS.items():
        g_cols = cols["global_cols"]
        o_cols = cols["opp_cols"]
        abl_factory = lambda gc=g_cols, oc=o_cols: make_ablated_rl_attention_agent(
            policy_path=policy_path,
            ablate_global_cols=gc,
            ablate_opp_cols=oc,
        )
        abl_id = evaluate_suite(
            abl_factory,
            pool,
            mode="id",
            n_auctions=n_auctions,
            field_range=field_range,
            belief_sigma=0.0,
            stochastic_seasons=0,
            seed=seed,
        )
        abl_ood_pb = evaluate_suite(
            abl_factory,
            pool,
            mode="ood",
            n_auctions=n_auctions,
            field_range=field_range,
            belief_sigma=ood_belief_sigma,
            stochastic_seasons=stochastic_seasons,
            seed=seed + 500,
        )

        drop_id = base_id["nar"] - abl_id["nar"]
        drop_ood_pb = base_ood_pb["nar"] - abl_ood_pb["nar"]
        leakage_index = drop_id - drop_ood_pb
        flagged = bool(drop_id > 0.0 and drop_ood_pb <= 0.0)

        group_reports[gname] = {
            "nar_id_full": round(base_id["nar"], 4),
            "nar_id_ablated": round(abl_id["nar"], 4),
            "drop_id": round(drop_id, 4),
            "nar_ood_pb_full": round(base_ood_pb["nar"], 4),
            "nar_ood_pb_ablated": round(abl_ood_pb["nar"], 4),
            "drop_ood_pb": round(drop_ood_pb, 4),
            "leakage_index": round(leakage_index, 4),
            "flagged_leaky": flagged,
        }

    return {
        "baseline_id_nar": round(base_id["nar"], 4),
        "baseline_ood_pb_nar": round(base_ood_pb["nar"], 4),
        "groups": group_reports,
    }


# ── Lightweight CEM Adversarial Counter-Bidder Exploitability Probe ──────────
@dataclass
class _CounterParams(StrategyParams):
    base_aggression: float = 1.0
    t1_mult: float = 1.15
    t2_mult: float = 1.0
    t3_mult: float = 0.8
    deny_target_boost: float = 1.25
    shade_margin: float = 0.5
    early_spend_tilt: float = 0.0
    cvc_stack_mult: float = 1.2
    new_team_premium: float = 1.0

    def get_bounds(self):
        return [
            (0.6, 1.8),
            (0.6, 2.2),
            (0.5, 2.0),
            (0.3, 1.6),
            (0.9, 2.2),
            (0.0, 3.0),
            (-0.4, 0.4),
            (0.8, 1.8),
        ]


@dataclass
class _AdversarialCounterBidder(Manager):
    """Parametric counter-bidder tuned via CEM to exploit a frozen target policy."""

    target_name: str = ""
    params: _CounterParams = field(default_factory=_CounterParams)

    def bid(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots <= 0:
            return 0.0
        wtp = self.willingness_to_pay(player, state, rnd)
        return max(0.0, min(wtp, self.max_bid))

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots <= 0:
            return 0.0
        p = self.params
        base = float(player.get("base_price", 1.0))
        if self.max_bid < base:
            return 0.0
        pts = float(player.get("projected_points", 50.0))
        tier = int(player.get("tier", 3))
        role = player.get("role", "BAT")
        team = player.get("ipl_team", "")

        tier_m = p.t1_mult if tier == 1 else (p.t2_mult if tier == 2 else p.t3_mult)
        prog = 1.0 - min(1.0, float(state.get("players_remaining", 80)) / 160.0)
        phase_m = max(0.5, 1.0 + p.early_spend_tilt * (1.0 - 2.0 * prog))

        same_team = sum(1 for e in self.roster if e["player"].get("ipl_team") == team)
        team_m = p.cvc_stack_mult if same_team == 1 else 1.0

        # Denial boost when the frozen target needs this role or team synergy
        t_state = state.get("agent_states", {}).get(self.target_name, {})
        t_roster = t_state.get("roster_players", [])
        t_role_cnt = sum(1 for rp in t_roster if rp["role"] == role)
        t_team_cnt = sum(1 for rp in t_roster if team and rp.get("ipl_team") == team)
        deny_m = p.deny_target_boost if (t_role_cnt < 2 or t_team_cnt == 1) and float(t_state.get("purse", 0.0)) > base else 1.0

        val = self.cash_per_slot * p.base_aggression * tier_m * phase_m * team_m * deny_m * ((pts / 70.0) ** 1.35)
        if val >= base:
            val += p.shade_margin
        if rnd > 1 and self.mandatory > 0:
            val = max(val, min(self.max_bid, max(base, self.cash_per_slot)))
        return min(self.max_bid, val)


def probe_exploitability(
    target_factory: Callable[[], Manager],
    pool: list[dict],
    *,
    n_iters: int = 3,
    pop_size: int = 6,
    elite_k: int = 2,
    eval_auctions: int = 6,
    seed: int = 2025,
) -> dict[str, object]:
    """
    Lightweight CEM counter-bidder probe measuring exploitability of a frozen target.
    """
    bounds = _CounterParams().get_bounds()
    lo = np.array([b[0] for b in bounds], dtype=np.float64)
    hi = np.array([b[1] for b in bounds], dtype=np.float64)
    mu = np.array([1.0, 1.15, 1.0, 0.8, 1.25, 0.5, 0.0, 1.2], dtype=np.float64)
    sigma = (hi - lo) * 0.28

    rng = np.random.default_rng(seed)
    target_name = target_factory().name
    table_opps = [nm for nm in ID_OPPONENT_POOL if nm != target_name]

    def _eval_theta(theta: np.ndarray, n_auc: int, auc_seed_base: int) -> tuple[float, float, float]:
        clipped = np.clip(theta, lo, hi)
        cparams = _CounterParams(
            base_aggression=float(clipped[0]),
            t1_mult=float(clipped[1]),
            t2_mult=float(clipped[2]),
            t3_mult=float(clipped[3]),
            deny_target_boost=float(clipped[4]),
            shade_margin=float(clipped[5]),
            early_spend_tilt=float(clipped[6]),
            cvc_stack_mult=float(clipped[7]),
        )
        t_wins = 0.0
        c_wins = 0.0
        for j in range(n_auc):
            s = auc_seed_base + j
            random.seed(s)
            py_rng = random.Random(s)
            target = target_factory()
            counter = _AdversarialCounterBidder(
                name="__Counter__",
                target_name=target.name,
                params=cparams,
            )
            fillers = [instantiate(nm, evolved=True) for nm in py_rng.sample(table_opps, 4)]
            agents = [target, counter] + fillers
            run_auction([p.copy() for p in pool], agents, verbose=False)
            sim = {a.name: a.season_score() for a in agents}
            top = max(sim.values())
            winners = [nm for nm, val in sim.items() if val >= top - 1e-12]
            if target.name in winners:
                t_wins += 1.0 / len(winners)
            if counter.name in winners:
                c_wins += 1.0 / len(winners)
        t_wr = t_wins / max(1, n_auc)
        c_wr = c_wins / max(1, n_auc)
        return compute_nar(t_wr, 6.0), compute_nar(c_wr, 6.0), c_wr

    base_t_nar, base_c_nar, base_c_wr = _eval_theta(mu, eval_auctions * 2, seed + 5000)

    best_theta = mu.copy()
    best_obj = -1e9
    for it in range(n_iters):
        cands = np.clip(
            rng.normal(mu[None, :], sigma[None, :], size=(pop_size, len(bounds))),
            lo,
            hi,
        )
        scored: list[tuple[float, np.ndarray]] = []
        for idx, th in enumerate(cands):
            t_nar, c_nar, _ = _eval_theta(th, eval_auctions, seed + it * 100)
            obj = c_nar - 0.5 * t_nar
            scored.append((obj, th))
            if obj > best_obj:
                best_obj = obj
                best_theta = th.copy()
        scored.sort(key=lambda x: x[0], reverse=True)
        elites = np.stack([x[1] for x in scored[:elite_k]], axis=0)
        mu = elites.mean(axis=0)
        sigma = np.maximum(0.05 * (hi - lo), elites.std(axis=0))

    adv_t_nar, adv_c_nar, adv_c_wr = _eval_theta(best_theta, eval_auctions * 2, seed + 5000)
    return {
        "baseline_target_nar": round(base_t_nar, 4),
        "adversarial_target_nar": round(adv_t_nar, 4),
        "target_nar_drop": round(base_t_nar - adv_t_nar, 4),
        "baseline_counter_win_rate": round(base_c_wr, 4),
        "adversarial_counter_win_rate": round(adv_c_wr, 4),
        "adversarial_counter_nar": round(adv_c_nar, 4),
        "best_counter_theta": [round(float(x), 4) for x in best_theta],
    }


# ── End-to-End Strategy Audit ────────────────────────────────────────────────
def audit_strategy(
    strategy_name: str,
    pool: list[dict],
    *,
    policy_path: str | Path | None = None,
    evolved: bool = True,
    n_auctions: int = 30,
    n_ablation: int = 20,
    stochastic_seasons: int = 64,
    run_leakage_index: bool | None = None,
    run_exploitability: bool = True,
    seed: int = 42,
) -> dict:
    """Run the complete Track 0 leakage & robustness audit for one strategy."""
    if strategy_name == "RLAttentionBidder" and policy_path is not None:
        target_factory = lambda: instantiate(
            "RLAttentionBidder",
            evolved=evolved,
            policy_path=policy_path,
        )
    else:
        target_factory = lambda: instantiate(strategy_name, evolved=evolved)

    print(f"  [{strategy_name}] ID suite ({n_auctions} auctions)...", flush=True)
    id_res = evaluate_suite(
        target_factory,
        pool,
        mode="id",
        n_auctions=n_auctions,
        field_range=(6, 10),
        belief_sigma=0.0,
        stochastic_seasons=0,
        seed=seed,
    )
    print(f"  [{strategy_name}] OOD suite ({n_auctions} auctions)...", flush=True)
    ood_res = evaluate_suite(
        target_factory,
        pool,
        mode="ood",
        n_auctions=n_auctions,
        field_range=(6, 10),
        belief_sigma=0.0,
        stochastic_seasons=stochastic_seasons,
        seed=seed + 2000,
    )

    print(f"  [{strategy_name}] Belief sweep (0.00/0.15/0.25/0.30)...", flush=True)
    belief_sweep: dict[str, dict[str, float]] = {}
    for b_idx, sigma in enumerate((0.0, 0.15, 0.25, 0.30)):
        key = f"{sigma:.2f}"
        belief_sweep[key] = evaluate_suite(
            target_factory,
            pool,
            mode="id",
            n_auctions=n_auctions,
            field_range=(6, 10),
            belief_sigma=sigma,
            stochastic_seasons=stochastic_seasons,
            seed=seed + 4000,  # paired seeds across sigma levels
        )

    nar_id = id_res["nar"]
    nar_ood = ood_res["nar"]
    nar_b025 = belief_sweep["0.25"]["nar"]
    gr_ood = nar_ood / max(1e-6, nar_id) if nar_id > 0 else 0.0
    delta_ood = nar_id - nar_ood
    delta_belief = belief_sweep["0.00"]["nar"] - belief_sweep["0.30"]["nar"]
    robust_score = compute_robust_score(nar_id, nar_ood, nar_b025)

    out: dict[str, object] = {
        "strategy": strategy_name,
        "policy_path": str(policy_path) if policy_path is not None else None,
        "NAR_ID": round(nar_id, 4),
        "NAR_OOD": round(nar_ood, 4),
        "GR_OOD": round(gr_ood, 4),
        "delta_OOD": round(delta_ood, 4),
        "NAR_Belief0.00": round(belief_sweep["0.00"]["nar"], 4),
        "NAR_Belief0.15": round(belief_sweep["0.15"]["nar"], 4),
        "NAR_Belief0.25": round(nar_b025, 4),
        "NAR_Belief0.30": round(belief_sweep["0.30"]["nar"], 4),
        "delta_Belief": round(delta_belief, 4),
        "RobustScore": round(robust_score, 4),
        "pass_rate_ID": round(id_res["pass_rate"], 4),
        "pass_rate_OOD": round(ood_res["pass_rate"], 4),
        "suboptimal_t3_filler_rate_ID": round(id_res["suboptimal_t3_filler_rate"], 4),
        "suboptimal_t3_filler_rate_OOD": round(ood_res["suboptimal_t3_filler_rate"], 4),
        "id_details": id_res,
        "ood_details": ood_res,
        "belief_sweep": belief_sweep,
    }

    do_leakage = (
        run_leakage_index
        if run_leakage_index is not None
        else (strategy_name == "RLAttentionBidder")
    )
    if do_leakage:
        print(f"  [{strategy_name}] Feature-group LeakageIndex audit ({n_ablation} paired auctions)...", flush=True)
        out["leakage_index_audit"] = run_feature_leakage_audit(
            pool,
            policy_path=policy_path,
            n_auctions=n_ablation,
            field_range=(6, 10),
            ood_belief_sigma=0.18,
            stochastic_seasons=stochastic_seasons,
            seed=seed + 6000,
        )

    if run_exploitability:
        print(f"  [{strategy_name}] CEM exploitability probe...", flush=True)
        out["exploitability_probe"] = probe_exploitability(
            target_factory,
            pool,
            seed=seed + 8000,
        )

    return out


def run_v2_audit(
    pool_path: str | Path | None = None,
    out_path: str | Path | None = None,
    *,
    rl_policy_path: str | Path | None = None,
    n_auctions: int = 30,
    n_ablation: int = 20,
    stochastic_seasons: int = 64,
    seed: int = 42,
) -> dict:
    """Audit current champions (RLAttentionBidder, ShadowPriceBidder, AdaptiveRecoveryManager)."""
    p_path = Path(pool_path) if pool_path else ROOT / "player_pool.json"
    with open(p_path) as f:
        pool = json.load(f)

    if rl_policy_path is None:
        v2_base = ROOT / "models" / "rl_attn_v2_baseline.npz"
        rl_policy_path = v2_base if v2_base.exists() else DEFAULT_ATTN_POLICY_PATH

    t0 = time.perf_counter()
    targets = [
        ("RLAttentionBidder", rl_policy_path),
        ("ShadowPriceBidder", None),
        ("AdaptiveRecoveryManager", None),
    ]
    results: dict[str, dict] = {}
    for idx, (nm, pol) in enumerate(targets):
        print(f"[LeakageAudit] Auditing {nm} (n_auctions={n_auctions}, K={stochastic_seasons})...", flush=True)
        res = audit_strategy(
            nm,
            pool,
            policy_path=pol,
            evolved=True,
            n_auctions=n_auctions,
            n_ablation=n_ablation,
            stochastic_seasons=stochastic_seasons,
            run_leakage_index=(nm == "RLAttentionBidder"),
            run_exploitability=True,
            seed=seed + idx * 10000,
        )
        results[nm] = res
        print(
            f"  -> {nm}: NAR_ID={res['NAR_ID']:.4f}  NAR_OOD={res['NAR_OOD']:.4f}  "
            f"GR_OOD={res['GR_OOD']:.4f}  NAR_B0.25={res['NAR_Belief0.25']:.4f}  "
            f"Robust={res['RobustScore']:.4f}  T3Fill_ID={res['suboptimal_t3_filler_rate_ID']:.3f}",
            flush=True,
        )

    payload = {
        "meta": {
            "pool_size": len(pool),
            "n_auctions": n_auctions,
            "n_ablation": n_ablation,
            "stochastic_seasons": stochastic_seasons,
            "field_range": [6, 10],
            "seed": seed,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "strategies": results,
    }

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"[LeakageAudit] Saved results to {out_p}", flush=True)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 0 Leakage & OOD Generalization Audit")
    parser.add_argument("--pool", default=str(ROOT / "player_pool.json"))
    parser.add_argument("--out", default=str(ROOT / "benchmarks" / "v2_leakage_baseline.json"))
    parser.add_argument("--rl-policy", default=None)
    parser.add_argument("--n-auctions", type=int, default=30)
    parser.add_argument("--n-ablation", type=int, default=20)
    parser.add_argument("--stochastic-seasons", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_v2_audit(
        pool_path=args.pool,
        out_path=args.out,
        rl_policy_path=args.rl_policy,
        n_auctions=args.n_auctions,
        n_ablation=args.n_ablation,
        stochastic_seasons=args.stochastic_seasons,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
