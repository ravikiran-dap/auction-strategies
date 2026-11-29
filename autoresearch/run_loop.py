"""
autoresearch/run_loop.py
========================
Track 5 — Autonomous AutoResearch Loop.

Stage 1: Head-to-head Track 4 representation bake-off (Options A, B, C)
         trained on the identical procedural + standard + league mix.
Stage 2: 5 targeted AutoResearch refinement iterations on the strongest
         architecture(s), testing concrete hypotheses to close the OOD
         budget-utilization and regime-adaptation gap.
Stage 3: Full ratification (`--full`, n=45/slice) of Options A, B, C and
         the ratcheted `models/autoresearch_best.npz` against
         `benchmarks/autoresearch_incumbent.json`, saving
         `benchmarks/track4_5_results.json`.

Logs every experiment row to `autoresearch/ledger.tsv`.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.candidate_train import train_candidate
from benchmarks.eval_autoresearch import (
    DEFAULT_INCUMBENT_OUT,
    compare_candidates,
    evaluate_candidate,
)
from engine.entity_agent import (
    AutoResearchChampionBidder,
    AutoResearchChampionBidderParams,
    CleanSignalsBidder,
    CleanSignalsBidderParams,
    EntityTransformerBidder,
    EntityTransformerBidderParams,
    HybridEntityBidder,
    HybridEntityBidderParams,
    register_entity_strategies,
)
from engine.export import load_pool
from engine.intel import load_intel
from engine.pta_strategies import register_pta_strategies

LEDGER_PATH = ROOT / "autoresearch" / "ledger.tsv"
MODELS_DIR = ROOT / "models"
BEST_NPZ = MODELS_DIR / "autoresearch_best.npz"
RESULTS_JSON = ROOT / "benchmarks" / "track4_5_results.json"

LEDGER_COLUMNS = [
    "exp_id",
    "timestamp",
    "architecture",
    "hypothesis",
    "nar_ood",
    "nar_id_mixed",
    "nar_elite",
    "composite_score",
    "score_se",
    "gr_ood",
    "budget_util_ood",
    "latency_ms",
    "accepted",
    "notes",
]


def _make_factory(arch: str, policy_path: Path, name: str):
    def _factory():
        if arch == "option_a":
            return CleanSignalsBidder(
                name=name, params=CleanSignalsBidderParams(), policy_path=policy_path
            )
        if arch == "option_b":
            return HybridEntityBidder(
                name=name, params=HybridEntityBidderParams(), policy_path=policy_path
            )
        if arch == "option_c":
            return EntityTransformerBidder(
                name=name, params=EntityTransformerBidderParams(), policy_path=policy_path
            )
        return AutoResearchChampionBidder(
            name=name, params=AutoResearchChampionBidderParams(), policy_path=policy_path
        )

    return _factory


def _append_ledger_row(ledger_path: Path, row: dict[str, Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not ledger_path.exists() or ledger_path.stat().st_size == 0
    with open(ledger_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LEDGER_COLUMNS, delimiter="\t")
        if write_header:
            writer.writeheader()
        writer.writerow({k: row[k] for k in LEDGER_COLUMNS})


def _run_one_experiment(
    exp_id: str,
    arch: str,
    hypothesis: str,
    pool: list[dict],
    out_npz: Path,
    train_kwargs: dict[str, Any],
    best_score: float,
    ledger_path: Path,
    *,
    eval_mode: str = "fast",
    eval_auctions: int | None = None,
    stochastic_seasons: int = 64,
    notes_extra: str = "",
) -> tuple[dict[str, Any], bool, float]:
    """Train one candidate, evaluate on immutable oracle, ratchet if better & gated."""
    print(f"\n{'=' * 72}", flush=True)
    print(f"  EXPERIMENT {exp_id} [{arch}] — {hypothesis}", flush=True)
    print(f"{'=' * 72}", flush=True)

    tr_info = train_candidate(pool, arch=arch, out_npz=out_npz, **train_kwargs)

    cand_name = f"{exp_id}_{arch}"
    eval_res = evaluate_candidate(
        (cand_name, _make_factory(arch, out_npz, cand_name)),
        pool,
        mode=eval_mode,
        n_auctions=eval_auctions,
        stochastic_seasons=stochastic_seasons,
        policy_path=out_npz,
    )

    score = float(eval_res["CompositeRobustScore"])
    passes = bool(eval_res["passes_gates"])
    accepted = bool(passes and score > best_score)
    if accepted:
        best_score = score
        BEST_NPZ.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_npz, BEST_NPZ)

    gate_str = ",".join(k for k, ok in eval_res["gates"].items() if not ok) or "all_pass"
    notes = f"train={tr_info['elapsed_s']}s;gates={gate_str};{notes_extra}".strip(";")
    row = {
        "exp_id": exp_id,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "architecture": arch,
        "hypothesis": hypothesis,
        "nar_ood": f"{eval_res['NAR_OOD']:.4f}",
        "nar_id_mixed": f"{eval_res['NAR_ID_Mixed']:.4f}",
        "nar_elite": f"{eval_res['NAR_Elite']:.4f}",
        "composite_score": f"{score:.4f}",
        "score_se": f"{eval_res['score_se']:.4f}",
        "gr_ood": f"{eval_res['GR_OOD']:.4f}",
        "budget_util_ood": f"{eval_res['budget_utilization_ood']:.4f}",
        "latency_ms": f"{eval_res['latency_ms_mean']:.3f}",
        "accepted": "True" if accepted else "False",
        "notes": notes,
    }
    _append_ledger_row(ledger_path, row)

    print(
        f"  [Oracle {exp_id}] Composite={score:.4f} (±{eval_res['score_se']:.4f}) | "
        f"OOD={eval_res['NAR_OOD']:.4f} ID={eval_res['NAR_ID_Mixed']:.4f} Elite={eval_res['NAR_Elite']:.4f} | "
        f"GR={eval_res['GR_OOD']:.3f} UtilOOD={eval_res['budget_utilization_ood']*100:.1f}% "
        f"Lat={eval_res['latency_ms_mean']:.3f}ms | accepted={accepted}",
        flush=True,
    )
    return eval_res, accepted, best_score


def run_autoresearch_campaign(
    *,
    bc_episodes: int = 60,
    bc_epochs: int = 16,
    ppo_updates: int = 24,
    steps_per_worker: int = 512,
    workers: int = 4,
    eval_mode: str = "fast",
    eval_auctions: int | None = None,
    stochastic_seasons: int = 64,
    full_auctions: int | None = None,
    seed: int = 42,
    fresh_ledger: bool = True,
) -> dict[str, Any]:
    os.chdir(ROOT)
    register_pta_strategies()
    register_entity_strategies()
    load_intel()
    pool = load_pool()

    if fresh_ledger and LEDGER_PATH.exists():
        LEDGER_PATH.unlink()

    base_train = {
        "bc_episodes": bc_episodes,
        "bc_epochs": bc_epochs,
        "ppo_updates": ppo_updates,
        "steps_per_worker": steps_per_worker,
        "workers": workers,
        "kl_coef": 0.004,
        "teacher_mode": "spb",
        "procedural_frac": 0.45,
        "unspent_penalty": 0.0,
        "surplus_gate_bias": 0.0,
        "tape_temp": 1.0,
        "eval_every": max(1, ppo_updates // 2),
        "val_episodes": 8,
        "seed": seed,
    }

    best_score = -1e9
    best_arch = "option_b"
    best_cfg = dict(base_train)
    all_runs: dict[str, dict[str, Any]] = {}

    # ── Stage 1: Clean Head-to-Head Representation Bake-Off (A vs B vs C) ────
    bakeoff_specs = [
        ("exp_01_opt_a_clean", "option_a", MODELS_DIR / "option_a_clean.npz", "Option A CleanSignals baseline (SPB teacher, 45% procedural)"),
        ("exp_02_opt_b_hybrid", "option_b", MODELS_DIR / "option_b_hybrid.npz", "Option B HybridEntityAttn baseline (Pool+Opp+SalesTape, SPB teacher, 45% proc)"),
        ("exp_03_opt_c_entity", "option_c", MODELS_DIR / "option_c_entity.npz", "Option C EntityTransformer baseline (5 raw entity sets, d=48, SPB teacher, 45% proc)"),
    ]
    stage1_results: dict[str, dict[str, Any]] = {}
    for exp_id, arch, out_npz, hyp in bakeoff_specs:
        res, accepted, best_score = _run_one_experiment(
            exp_id,
            arch,
            hyp,
            pool,
            out_npz,
            dict(base_train),
            best_score,
            LEDGER_PATH,
            eval_mode=eval_mode,
            eval_auctions=eval_auctions,
            stochastic_seasons=stochastic_seasons,
            notes_extra="stage=bakeoff",
        )
        stage1_results[arch] = res
        all_runs[exp_id] = res
        if accepted:
            best_arch = arch

    # Select strongest architecture from Stage 1 (preferring gated models)
    gated_s1 = [(a, r) for a, r in stage1_results.items() if r["passes_gates"]]
    if gated_s1:
        best_arch = max(gated_s1, key=lambda kv: kv[1]["CompositeRobustScore"])[0]
    else:
        best_arch = max(stage1_results.items(), key=lambda kv: kv[1]["CompositeRobustScore"])[0]
    runner_up_arch = sorted(
        stage1_results.items(), key=lambda kv: kv[1]["CompositeRobustScore"], reverse=True
    )[1][0]
    print(f"\n[Bake-Off Winner] {best_arch} (runner-up: {runner_up_arch})", flush=True)

    # ── Stage 2: 5 Targeted AutoResearch Refinements ─────────────────────────
    refinements = [
        (
            "exp_04_portfolio_bc",
            best_arch,
            {"teacher_mode": "portfolio"},
            "Portfolio Teacher BC blending AdaptiveRecoveryManager + ShadowPriceBidder (50/50)",
        ),
        (
            "exp_05_unspent_pen",
            best_arch,
            {"unspent_penalty": 2.5},
            "Add terminal unspent-purse penalty -2.5*max(0, purse-3.5)/120 to deploy stranded OOD cash",
        ),
        (
            "exp_06_proc_65_kl",
            best_arch,
            {"procedural_frac": 0.65, "kl_coef": 0.0025},
            "Raise procedural opponent fraction 45%->65% and relax KL anchor 0.004->0.0025",
        ),
        (
            "exp_07_surplus_gate",
            best_arch,
            {"surplus_gate_bias": 0.85},
            "Surplus-conditioned pass-gate bias (+0.85 * excess_cps) to buy Tier-1/2 upgrades when cash-rich",
        ),
        (
            "exp_08_final_refine",
            best_arch if best_arch == "option_b" else runner_up_arch,
            (
                {"tape_temp": 0.65, "ppo_updates": max(ppo_updates, int(round(ppo_updates * 1.25))), "seed": seed + 7}
                if best_arch == "option_b"
                else {"seed": seed + 7}
            ),
            (
                "Sharpen sales-tape attention temperature (tau=0.65) + extended PPO horizon"
                if best_arch == "option_b"
                else f"Transfer best refinement recipe to runner-up {runner_up_arch}"
            ),
        ),
    ]

    for idx, (exp_id, target_arch, delta_cfg, hyp) in enumerate(refinements, start=1):
        trial_cfg = dict(best_cfg)
        trial_cfg.update(delta_cfg)
        trial_npz = MODELS_DIR / f"cand_{exp_id}.npz"
        res, accepted, best_score = _run_one_experiment(
            exp_id,
            target_arch,
            hyp,
            pool,
            trial_npz,
            trial_cfg,
            best_score,
            LEDGER_PATH,
            eval_mode=eval_mode,
            eval_auctions=eval_auctions,
            stochastic_seasons=stochastic_seasons,
            notes_extra=f"stage=refine_{idx}",
        )
        all_runs[exp_id] = res
        if accepted:
            best_cfg = trial_cfg
            best_arch = target_arch
            # Also update canonical arch npz if it's the champion of that arch
            arch_map = {
                "option_a": MODELS_DIR / "option_a_clean.npz",
                "option_b": MODELS_DIR / "option_b_hybrid.npz",
                "option_c": MODELS_DIR / "option_c_entity.npz",
            }
            shutil.copy2(trial_npz, arch_map[target_arch])
        if trial_npz.exists():
            trial_npz.unlink()

    # Fallback: if nothing passed gates yet, ensure autoresearch_best.npz has the highest composite score
    if not BEST_NPZ.exists():
        top_exp = max(all_runs.items(), key=lambda kv: kv[1]["CompositeRobustScore"])[0]
        src_arch = "option_b"
        if "opt_a" in top_exp:
            src_arch = "option_a"
        elif "opt_c" in top_exp:
            src_arch = "option_c"
        else:
            src_arch = best_arch
        arch_map = {
            "option_a": MODELS_DIR / "option_a_clean.npz",
            "option_b": MODELS_DIR / "option_b_hybrid.npz",
            "option_c": MODELS_DIR / "option_c_entity.npz",
        }
        shutil.copy2(arch_map[src_arch], BEST_NPZ)

    # ── Stage 3: Full Ratification (--full) ──────────────────────────────────
    print("\n" + "=" * 72, flush=True)
    print("  STAGE 3 — FULL RATIFICATION (--full, 45 auctions/slice × 64 seasons)", flush=True)
    print("=" * 72, flush=True)

    full_specs = [
        ("CleanSignalsBidder", "option_a", MODELS_DIR / "option_a_clean.npz"),
        ("HybridEntityBidder", "option_b", MODELS_DIR / "option_b_hybrid.npz"),
        ("EntityTransformerBidder", "option_c", MODELS_DIR / "option_c_entity.npz"),
        ("AutoResearchChampionBidder", "champion", BEST_NPZ),
    ]
    full_results: dict[str, dict[str, Any]] = {}
    for nm, arch, npz_p in full_specs:
        print(f"  Evaluating {nm} ({npz_p.name}) --full …", flush=True)
        full_results[nm] = evaluate_candidate(
            (nm, _make_factory(arch, npz_p, nm)),
            pool,
            mode="full",
            n_auctions=full_auctions,
            stochastic_seasons=stochastic_seasons,
            policy_path=npz_p,
        )

    incumbent_data = {}
    comparisons: dict[str, Any] = {}
    if DEFAULT_INCUMBENT_OUT.exists():
        incumbent_data = json.loads(DEFAULT_INCUMBENT_OUT.read_text(encoding="utf-8"))
        inc_strats = incumbent_data.get("strategies", {})
        champ_res = full_results["AutoResearchChampionBidder"]
        for inc_nm in ("AdaptiveRecoveryManager", "RLAttentionBidder", "ShadowPriceBidder"):
            if inc_nm in inc_strats:
                comparisons[f"champion_vs_{inc_nm}"] = compare_candidates(champ_res, inc_strats[inc_nm])

    # Keep models/rl_attn_policy.npz on the Track 0-3 72-dim schema for benchmarks/leakage_audit.py;
    # models/autoresearch_best.npz is served directly by AutoResearchChampionBidder.

    out_payload = {
        "meta": {
            "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "winning_arch": best_arch,
            "winning_config": best_cfg,
            "eval_mode_screen": eval_mode,
            "ratification_mode": "full",
        },
        "stage1_bakeoff_fast": {
            "option_a": stage1_results["option_a"],
            "option_b": stage1_results["option_b"],
            "option_c": stage1_results["option_c"],
        },
        "full_ratification": full_results,
        "incumbents": incumbent_data.get("strategies", {}),
        "comparisons": comparisons,
    }
    RESULTS_JSON.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_JSON.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\n[AutoResearch] Saved full results to {RESULTS_JSON}", flush=True)
    return out_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Track 4/5 AutoResearch Campaign")
    parser.add_argument("--bc-episodes", type=int, default=60)
    parser.add_argument("--bc-epochs", type=int, default=16)
    parser.add_argument("--ppo-updates", type=int, default=24)
    parser.add_argument("--steps-per-worker", type=int, default=512)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--eval-auctions", type=int, default=None)
    parser.add_argument("--full-auctions", type=int, default=None)
    parser.add_argument("--stochastic-seasons", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_autoresearch_campaign(
        bc_episodes=args.bc_episodes,
        bc_epochs=args.bc_epochs,
        ppo_updates=args.ppo_updates,
        steps_per_worker=args.steps_per_worker,
        workers=args.workers,
        eval_auctions=args.eval_auctions,
        full_auctions=args.full_auctions,
        stochastic_seasons=args.stochastic_seasons,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
