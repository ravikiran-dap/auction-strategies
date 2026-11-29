"""
benchmarks/eval_autoresearch.py
===============================
Track 5 — Locked, paired-seed AutoResearch evaluation oracle.

Evaluates any candidate strategy (name in ``STRATEGY_REGISTRY``, ``(name, factory_fn)``,
or ``factory_fn``) across 3 fixed-seed paired slices:
  1. **OOD (45%)**: Variable 6-10 team tables of held-out ``ood_blackboxes``
     with ``opponent_belief_sigma = 0.20`` and ``stochastic_seasons = 64``.
  2. **ID-Mixed (30%)**: Variable 6-10 team tables of standard strategies with
     ``marquee_pressure ~ U(1.0, 1.4)``, ``opponent_belief_sigma = 0.15``,
     and ``stochastic_seasons = 64``.
  3. **Elite-H2H (25%)**: Fixed 6-team elite tables (``AdaptiveRecoveryManager``,
     ``SquadCompletionBidder``, ``ShadowPriceBidder``, ``RLAttentionBidder(v2_baseline)``,
     ``VampireMaximizer``, plus candidate) with ``opponent_belief_sigma = 0.15``
     and ``stochastic_seasons = 64``.

Modes:
  - ``--fast``: ``n=24`` auctions per slice, ``stochastic_seasons=64``
  - ``--full``: ``n=45`` auctions per slice, ``stochastic_seasons=64``

Zero PyTorch imports: latency check strictly measures pure-NumPy CPU single-lot time.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import statistics
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmarks.leakage_audit import (
    ID_OPPONENT_POOL,
    _attach_behavior_tracker,
    compute_nar,
    compute_role_medians,
)
from benchmarks.ood_blackboxes import sample_ood_opponents
from engine.auction import build_state, run_auction
from engine.pta_strategies import PTAManager, register_pta_strategies
from engine.simulation import _wrap_marquee_pressure
from engine.stochastic import (
    perturb_pool_for_opponent,
    stochastic_season_scores,
    wrap_agent_private_pool,
)
from engine.strategies import Manager, instantiate

register_pta_strategies()

DEFAULT_POOL_PATH = ROOT / "player_pool.json"
DEFAULT_V2_BASELINE_POLICY = ROOT / "models" / "rl_attn_v2_baseline.npz"
DEFAULT_INCUMBENT_OUT = ROOT / "benchmarks" / "autoresearch_incumbent.json"

SLICE_WEIGHTS: dict[str, float] = {
    "ood": 0.45,
    "id_mixed": 0.30,
    "elite_h2h": 0.25,
}
MODE_AUCTIONS: dict[str, int] = {
    "fast": 24,
    "full": 45,
}
DEFAULT_SEED = 202601
LATENCY_GATE_MS = 2.0
GR_OOD_GATE = 0.78

ELITE_H2H_ROSTER: tuple[str, ...] = (
    "AdaptiveRecoveryManager",
    "SquadCompletionBidder",
    "ShadowPriceBidder",
    "RLAttentionBidder_v2",
    "VampireMaximizer",
)


def _load_pool(pool: list[dict] | None = None, pool_path: str | Path | None = None) -> list[dict]:
    if pool is not None:
        return pool
    p = Path(pool_path) if pool_path is not None else DEFAULT_POOL_PATH
    with open(p) as f:
        return json.load(f)


def _resolve_candidate(
    candidate: str | tuple[str, Callable[[], Manager]] | Callable[[], Manager],
    *,
    evolved: bool = True,
    policy_path: str | Path | None = None,
) -> tuple[str, Callable[[], Manager]]:
    if isinstance(candidate, tuple):
        cand_name, factory_fn = candidate
        return str(cand_name), factory_fn
    if callable(candidate):
        probe = candidate()
        return str(probe.name), candidate
    if isinstance(candidate, str):
        def _factory() -> Manager:
            if policy_path is not None:
                return instantiate(candidate, evolved=evolved, policy_path=policy_path)
            return instantiate(candidate, evolved=evolved)

        return candidate, _factory
    raise TypeError(f"Unsupported candidate specification: {candidate!r}")


def _make_elite_opponents(target_name: str) -> list[Manager]:
    """Build the 5 fixed elite opponents, renaming any entry colliding with target_name."""
    opps: list[Manager] = []
    v2_path = DEFAULT_V2_BASELINE_POLICY if DEFAULT_V2_BASELINE_POLICY.exists() else None
    for spec in ELITE_H2H_ROSTER:
        if spec == "RLAttentionBidder_v2":
            opp = instantiate("RLAttentionBidder", evolved=True, policy_path=v2_path)
            opp.name = "Elite_RLAttention_v2"
        else:
            opp = instantiate(spec, evolved=True)
            if opp.name == target_name:
                opp.name = f"Elite_{opp.name}"
        opps.append(opp)
    return opps


def _is_illegal_roster(agent: Manager) -> bool:
    return (
        len(agent.roster) < agent.min_roster
        or len(agent.roster) > agent.max_roster
        or agent.purse < -1e-6
    )


@contextmanager
def _deterministic_auction_ordering(auc_seed: int):
    """Ensure ``engine.auction.order_pool`` uses a seed-locked RNG without mutating engine files."""
    import engine.auction as _auc_mod

    orig_order_pool = _auc_mod.order_pool
    ord_rng = random.Random(auc_seed + 100_000)

    def _seeded_order_pool(pool: list[dict], *, rng: random.Random | None = None) -> list[dict]:
        return orig_order_pool(pool, rng=ord_rng if rng is None else rng)

    _auc_mod.order_pool = _seeded_order_pool
    try:
        yield
    finally:
        _auc_mod.order_pool = orig_order_pool


def _run_slice(
    target_factory: Callable[[], Manager],
    target_name: str,
    pool: list[dict],
    role_medians: dict[str, float],
    *,
    slice_name: str,
    n_auctions: int,
    stochastic_seasons: int,
    seed_base: int,
    evolved: bool,
) -> dict[str, Any]:
    nars: list[float] = []
    win_shares: list[float] = []
    field_sizes: list[int] = []
    scores: list[float] = []
    budget_utils: list[float] = []
    illegal_count = 0
    agg_stats = {
        "eligible_lots": 0,
        "passes": 0,
        "buys": 0,
        "suboptimal_t3_filler": 0,
    }

    for i in range(n_auctions):
        auc_seed = seed_base + i
        py_rng = random.Random(auc_seed)
        np_rng = np.random.default_rng(auc_seed)

        target = target_factory()
        t_stats = _attach_behavior_tracker(target, role_medians)

        if slice_name == "ood":
            fs = py_rng.randint(6, 10)
            opps = sample_ood_opponents(fs - 1, py_rng)
            belief_sigma = 0.20
        elif slice_name == "id_mixed":
            fs = py_rng.randint(6, 10)
            opp_names = py_rng.sample(ID_OPPONENT_POOL, min(fs - 1, len(ID_OPPONENT_POOL)))
            opps = []
            for nm in opp_names:
                opp = instantiate(nm, evolved=evolved)
                if opp.name == target.name:
                    opp.name = f"Opp_{opp.name}"
                opps.append(opp)
            marquee_p = py_rng.uniform(1.0, 1.4)
            for opp in opps:
                if not isinstance(opp, PTAManager):
                    _wrap_marquee_pressure(opp, marquee_p)
            belief_sigma = 0.15
        elif slice_name == "elite_h2h":
            opps = _make_elite_opponents(target.name)
            belief_sigma = 0.15
        else:
            raise ValueError(f"Unknown slice_name: {slice_name!r}")

        if belief_sigma > 0.0:
            for opp in opps:
                priv_pool = perturb_pool_for_opponent(
                    pool,
                    np_rng,
                    belief_sigma=belief_sigma,
                )
                wrap_agent_private_pool(opp, priv_pool)

        agents = [target] + opps
        random.seed(auc_seed)
        with _deterministic_auction_ordering(auc_seed):
            run_auction([p.copy() for p in pool], agents, verbose=False)

        if _is_illegal_roster(target):
            illegal_count += 1

        if stochastic_seasons > 0:
            sres = stochastic_season_scores(
                agents,
                n_seasons=stochastic_seasons,
                seed=auc_seed + 500_000,
            )
            ws = float(sres["win_shares"][target.name])
            sc = float(sres["expected_scores"][target.name])
        else:
            sim = {a.name: a.season_score() for a in agents}
            top = max(sim.values())
            winners = [nm for nm, val in sim.items() if val >= top - 1e-12]
            ws = (1.0 / len(winners)) if target.name in winners else 0.0
            sc = float(sim[target.name])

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
        "slice": slice_name,
        "n_auctions": n_auctions,
        "avg_field_size": round(float(sum(field_sizes) / n_done), 4),
        "win_rate": round(float(sum(win_shares) / n_done), 6),
        "nar": round(float(sum(nars) / n_done), 6),
        "avg_score": round(float(sum(scores) / n_done), 2),
        "budget_utilization": round(float(sum(budget_utils) / n_done), 6),
        "pass_rate": round(float(agg_stats["passes"] / max(1, agg_stats["eligible_lots"])), 6),
        "suboptimal_t3_filler_rate": round(float(agg_stats["suboptimal_t3_filler"] / max(1, agg_stats["buys"])), 6),
        "illegal_roster_count": illegal_count,
        "per_auction_nar": [round(float(x), 6) for x in nars],
        "_buys": int(agg_stats["buys"]),
        "_suboptimal_t3_filler": int(agg_stats["suboptimal_t3_filler"]),
    }


def measure_single_lot_latency(
    target_factory: Callable[[], Manager],
    pool: list[dict],
    *,
    n_lots: int = 200,
    seed: int = DEFAULT_SEED,
) -> dict[str, float]:
    """Measure pure-NumPy CPU single-lot bid() latency (mean and p95 in ms)."""
    rng = random.Random(seed + 77_777)
    target = target_factory()
    target.reset()
    opps = [
        instantiate(nm, evolved=True)
        for nm in ("DynamicMaximizer", "ValueInvestor", "StarChaser", "TierSniper", "VampireMaximizer")
    ]
    for opp in opps:
        if opp.name == target.name:
            opp.name = f"Lat_{opp.name}"
        opp.reset()

    # Populate realistic partial mid-auction rosters on opponents & target
    sample_players = [dict(p) for p in pool]
    rng.shuffle(sample_players)
    idx = 0
    for ag in [target] + opps:
        for _ in range(5):
            if idx < len(sample_players):
                pl = sample_players[idx]
                idx += 1
                ag.buy(pl, min(ag.max_bid, float(pl.get("base_price", 1.0)) * 2.0))

    remaining = sample_players[idx:] if idx < len(sample_players) else sample_players
    agents = [target] + opps
    state = build_state(agents, remaining, lot_idx=35, rnd=1)

    # Warm up weight caches & helper lookups
    warmup_lots = remaining[: min(10, len(remaining))]
    for pl in warmup_lots:
        target.bid(pl, state, 1)

    n_eval = max(1, int(n_lots))
    best_mean = float("inf")
    best_p95 = float("inf")

    for _ in range(3):
        latencies_ms: list[float] = []
        gc.collect()
        gc.disable()
        try:
            for j in range(n_eval):
                pl = remaining[j % len(remaining)]
                t0 = time.perf_counter_ns()
                target.bid(pl, state, 1)
                t1 = time.perf_counter_ns()
                latencies_ms.append((t1 - t0) / 1_000_000.0)
        finally:
            gc.enable()

        sorted_lat = sorted(latencies_ms)
        p95_idx = min(len(sorted_lat) - 1, int(math.floor(0.95 * len(sorted_lat)))) if sorted_lat else 0
        mean_ms = float(statistics.mean(latencies_ms))
        p95_ms = float(sorted_lat[p95_idx])
        if mean_ms < best_mean:
            best_mean = mean_ms
            best_p95 = p95_ms

    return {
        "latency_ms_mean": round(best_mean, 4),
        "latency_ms_p95": round(best_p95, 4),
    }


def _bootstrap_se(values: np.ndarray, *, iters: int = 2000, seed: int = DEFAULT_SEED) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(max(100, int(iters)), n))
    boot_means = values[idx].mean(axis=1)
    return float(np.std(boot_means, ddof=1))


def compare_candidates(
    cand_res: dict[str, Any],
    inc_res: dict[str, Any],
    *,
    bootstrap_iters: int = 2000,
    seed: int = DEFAULT_SEED + 99_999,
) -> dict[str, Any]:
    """
    Paired bootstrap comparison between two ``evaluate_candidate`` result dicts.

    Returns ``delta_score``, ``delta_se``, ``z_score``, and ``paired`` flag.
    """
    cand_arr = np.asarray(cand_res.get("per_auction_scores", []), dtype=np.float64)
    inc_arr = np.asarray(inc_res.get("per_auction_scores", []), dtype=np.float64)
    paired = (
        len(cand_arr) > 0
        and len(cand_arr) == len(inc_arr)
        and cand_res.get("seed") == inc_res.get("seed")
    )
    if paired:
        diff = cand_arr - inc_arr
        delta_score = float(diff.mean())
        delta_se = _bootstrap_se(diff, iters=bootstrap_iters, seed=seed)
    else:
        delta_score = float(cand_res["CompositeRobustScore"]) - float(inc_res["CompositeRobustScore"])
        se1 = float(cand_res.get("score_se", 0.0))
        se2 = float(inc_res.get("score_se", 0.0))
        delta_se = float(math.sqrt(se1 * se1 + se2 * se2))

    z_score = delta_score / max(1e-9, delta_se) if delta_se > 1e-12 else 0.0
    return {
        "candidate": cand_res.get("strategy"),
        "incumbent": inc_res.get("strategy"),
        "delta_score": round(delta_score, 6),
        "delta_se": round(delta_se, 6),
        "z_score": round(z_score, 4),
        "paired": paired,
    }


def evaluate_candidate(
    candidate: str | tuple[str, Callable[[], Manager]] | Callable[[], Manager],
    pool: list[dict] | None = None,
    *,
    mode: str = "fast",
    n_auctions: int | None = None,
    stochastic_seasons: int = 64,
    seed: int = DEFAULT_SEED,
    evolved: bool = True,
    policy_path: str | Path | None = None,
    bootstrap_iters: int = 2000,
    latency_lots: int = 200,
) -> dict[str, Any]:
    """
    Evaluate a candidate strategy on the locked 3-slice paired-seed harness.

    Args:
        candidate: Strategy name in ``STRATEGY_REGISTRY``, ``(name, factory_fn)``,
            or zero-arg ``factory_fn``.
        pool: Optional player pool list (defaults to ``player_pool.json``).
        mode: ``"fast"`` (24 auctions/slice) or ``"full"`` (45 auctions/slice).
        n_auctions: Optional explicit override for auctions per slice.
        stochastic_seasons: Number of Gamma season draws per auction (default 64).
        seed: Master paired seed base.
        evolved: Whether to load evolved parameters when ``candidate`` is a name.
        policy_path: Optional ``.npz`` path forwarded to ``instantiate()``.
        bootstrap_iters: Number of bootstrap resamples for ``score_se``.
        latency_lots: Number of single-lot CPU calls for latency measurement.
    """
    if mode not in MODE_AUCTIONS:
        raise ValueError(f"Unknown mode {mode!r}; expected 'fast' or 'full'")

    t0 = time.perf_counter()
    loaded_pool = _load_pool(pool)
    role_medians = compute_role_medians(loaded_pool)
    n_auc = int(n_auctions) if n_auctions is not None else MODE_AUCTIONS[mode]
    cand_name, factory_fn = _resolve_candidate(
        candidate, evolved=evolved, policy_path=policy_path
    )

    ood_res = _run_slice(
        factory_fn,
        cand_name,
        loaded_pool,
        role_medians,
        slice_name="ood",
        n_auctions=n_auc,
        stochastic_seasons=stochastic_seasons,
        seed_base=seed + 0,
        evolved=evolved,
    )
    id_res = _run_slice(
        factory_fn,
        cand_name,
        loaded_pool,
        role_medians,
        slice_name="id_mixed",
        n_auctions=n_auc,
        stochastic_seasons=stochastic_seasons,
        seed_base=seed + 10_000,
        evolved=evolved,
    )
    elite_res = _run_slice(
        factory_fn,
        cand_name,
        loaded_pool,
        role_medians,
        slice_name="elite_h2h",
        n_auctions=n_auc,
        stochastic_seasons=stochastic_seasons,
        seed_base=seed + 20_000,
        evolved=evolved,
    )

    nar_ood = float(ood_res["nar"])
    nar_id = float(id_res["nar"])
    nar_elite = float(elite_res["nar"])

    per_auc_ood = np.asarray(ood_res["per_auction_nar"], dtype=np.float64)
    per_auc_id = np.asarray(id_res["per_auction_nar"], dtype=np.float64)
    per_auc_elite = np.asarray(elite_res["per_auction_nar"], dtype=np.float64)
    per_auc_comp = (
        SLICE_WEIGHTS["ood"] * per_auc_ood
        + SLICE_WEIGHTS["id_mixed"] * per_auc_id
        + SLICE_WEIGHTS["elite_h2h"] * per_auc_elite
    )
    composite_score = float(per_auc_comp.mean())
    score_se = _bootstrap_se(per_auc_comp, iters=bootstrap_iters, seed=seed + 99_999)

    gr_ood = nar_ood / max(1e-6, nar_id) if nar_id > 0.0 else 0.0
    total_buys = ood_res["_buys"] + id_res["_buys"] + elite_res["_buys"]
    total_t3_fill = (
        ood_res["_suboptimal_t3_filler"]
        + id_res["_suboptimal_t3_filler"]
        + elite_res["_suboptimal_t3_filler"]
    )
    suboptimal_t3_rate = float(total_t3_fill / max(1, total_buys))
    illegal_rosters = int(
        ood_res["illegal_roster_count"]
        + id_res["illegal_roster_count"]
        + elite_res["illegal_roster_count"]
    )

    lat = measure_single_lot_latency(factory_fn, loaded_pool, n_lots=latency_lots, seed=seed)
    gate_latency = lat["latency_ms_mean"] < LATENCY_GATE_MS
    gate_illegal = illegal_rosters == 0
    gate_gr = gr_ood >= GR_OOD_GATE
    passes_gates = bool(gate_latency and gate_illegal and gate_gr)

    # Strip internal counters from public slice dicts
    slices_clean = {}
    for key, sres in (("ood", ood_res), ("id_mixed", id_res), ("elite_h2h", elite_res)):
        slices_clean[key] = {k: v for k, v in sres.items() if not k.startswith("_")}

    return {
        "strategy": cand_name,
        "policy_path": str(policy_path) if policy_path is not None else None,
        "mode": mode,
        "n_auctions": n_auc,
        "stochastic_seasons": int(stochastic_seasons),
        "seed": int(seed),
        "NAR_OOD": round(nar_ood, 6),
        "NAR_ID_Mixed": round(nar_id, 6),
        "NAR_Elite": round(nar_elite, 6),
        "CompositeRobustScore": round(composite_score, 6),
        "score_se": round(score_se, 6),
        "GR_OOD": round(gr_ood, 6),
        "budget_utilization_ood": round(float(ood_res["budget_utilization"]), 6),
        "suboptimal_t3_filler_rate": round(suboptimal_t3_rate, 6),
        "illegal_roster_count": illegal_rosters,
        "latency_ms_mean": lat["latency_ms_mean"],
        "latency_ms_p95": lat["latency_ms_p95"],
        "passes_gates": passes_gates,
        "gates": {
            "latency_lt_2ms": gate_latency,
            "illegal_rosters_eq_0": gate_illegal,
            "gr_ood_ge_0_78": gate_gr,
        },
        "per_auction_scores": [round(float(x), 6) for x in per_auc_comp],
        "slices": slices_clean,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


evaluate_autoresearch = evaluate_candidate


def evaluate_incumbents(
    pool: list[dict] | None = None,
    *,
    mode: str = "full",
    n_auctions: int | None = None,
    stochastic_seasons: int = 64,
    seed: int = DEFAULT_SEED,
    out_path: str | Path | None = DEFAULT_INCUMBENT_OUT,
) -> dict[str, Any]:
    """Evaluate the Track 0-3 incumbents and persist ``autoresearch_incumbent.json``."""
    loaded_pool = _load_pool(pool)
    t0 = time.perf_counter()
    targets: list[tuple[str, str | Path | None]] = [
        ("AdaptiveRecoveryManager", None),
        ("RLAttentionBidder", ROOT / "models" / "rl_attn_policy.npz"),
        ("ShadowPriceBidder", None),
    ]
    results: dict[str, dict[str, Any]] = {}
    for nm, pol in targets:
        print(f"[AutoResearchEval] Evaluating incumbent {nm} (mode={mode})...", flush=True)
        res = evaluate_candidate(
            nm,
            loaded_pool,
            mode=mode,
            n_auctions=n_auctions,
            stochastic_seasons=stochastic_seasons,
            seed=seed,
            evolved=True,
            policy_path=pol,
        )
        results[nm] = res
        print(
            f"  -> {nm}: Composite={res['CompositeRobustScore']:.4f} (±{res['score_se']:.4f})  "
            f"OOD={res['NAR_OOD']:.4f}  ID={res['NAR_ID_Mixed']:.4f}  Elite={res['NAR_Elite']:.4f}  "
            f"GR_OOD={res['GR_OOD']:.4f}  UtilOOD={res['budget_utilization_ood']:.3f}  "
            f"Lat={res['latency_ms_mean']:.3f}ms  Gates={res['passes_gates']}",
            flush=True,
        )

    arm = results["AdaptiveRecoveryManager"]
    comparisons = {
        nm: compare_candidates(res, arm)
        for nm, res in results.items()
        if nm != "AdaptiveRecoveryManager"
    }
    best_inc = max(results.values(), key=lambda r: r["CompositeRobustScore"])
    payload = {
        "meta": {
            "mode": mode,
            "n_auctions": best_inc["n_auctions"],
            "stochastic_seasons": stochastic_seasons,
            "seed": seed,
            "slice_weights": SLICE_WEIGHTS,
            "gates": {
                "latency_ms_mean_lt": LATENCY_GATE_MS,
                "illegal_roster_count_eq": 0,
                "gr_ood_ge": GR_OOD_GATE,
            },
            "pool_size": len(loaded_pool),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "best_incumbent": {
            "strategy": best_inc["strategy"],
            "CompositeRobustScore": best_inc["CompositeRobustScore"],
            "score_se": best_inc["score_se"],
            "passes_gates": best_inc["passes_gates"],
        },
        "comparisons_vs_arm": comparisons,
        "strategies": results,
    }

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"[AutoResearchEval] Saved incumbent baseline to {out_p}", flush=True)

    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Immutable AutoResearch Evaluation Harness")
    parser.add_argument("--strategy", default="RLAttentionBidder", help="Strategy name in STRATEGY_REGISTRY")
    parser.add_argument("--policy-path", default=None, help="Optional .npz policy path")
    parser.add_argument("--pool", default=str(DEFAULT_POOL_PATH), help="Path to player_pool.json")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--fast", action="store_true", help="Fast screening mode (n=24/slice)")
    group.add_argument("--full", action="store_true", help="Full ratification mode (n=45/slice)")
    parser.add_argument("--n-auctions", type=int, default=None, help="Override auctions per slice")
    parser.add_argument("--stochastic-seasons", type=int, default=64)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--out", default=None, help="Optional JSON output path")
    parser.add_argument("--incumbents", action="store_true", help="Evaluate all 3 incumbents")
    args = parser.parse_args()

    mode = "full" if args.full else "fast"
    pool = _load_pool(pool_path=args.pool)

    if args.incumbents:
        out_p = args.out if args.out is not None else str(DEFAULT_INCUMBENT_OUT)
        evaluate_incumbents(
            pool,
            mode=mode,
            n_auctions=args.n_auctions,
            stochastic_seasons=args.stochastic_seasons,
            seed=args.seed,
            out_path=out_p,
        )
        return

    res = evaluate_candidate(
        args.strategy,
        pool,
        mode=mode,
        n_auctions=args.n_auctions,
        stochastic_seasons=args.stochastic_seasons,
        seed=args.seed,
        evolved=True,
        policy_path=args.policy_path,
    )
    print(json.dumps({k: v for k, v in res.items() if k != "per_auction_scores"}, indent=2))
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with open(out_p, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
