# IPL Auction Strategy Platform — Living Research & Optimization Plan (ROADMAP)

> **Milestone Reached (Tracks 0–3 Completed & Verified):** The unseen OOD blackbox suite, unbiased private-belief & Gamma match simulator (`p_play = 1.0`), dynamic remaining-demand VORP, and two-head `Bid/Pass` de-leaked `RLAttentionBidder` are complete (`31/31` unit tests pass, `test_mock_auction.py --both` passes, `0.79 ms/lot` pure-NumPy CPU latency, `-61%` suboptimal filler sniping, `0/4` leaky feature groups).

---

## Status Tracker

| Track | Focus Area | Status | Priority |
| :--- | :--- | :--- | :--- |
| **Track 0** | Overfitting & Feature-Leakage Quantification Suite (`benchmarks/leakage_audit.py`) | `Completed` | **P0** |
| **Track 1** | Pass Discipline, Two-Head `Bid/Pass` Gate & Option Value (`engine/rl_agent.py`) | `Completed` | **P0** |
| **Track 2** | Dynamic Remaining-Demand VORP (`engine/auction.py` & `engine/market.py`) | `Completed` | **P0** |
| **Track 3** | Private Opponent Beliefs & Mean-Preserving Match Variance (`engine/stochastic.py`) | `Completed` | **P0** |
| **Track 4** | Representation Bake-Off (`CleanSignals` vs `HybridEntityAttn` vs `PureEntityTransformer`) | `Ready Next` | **P1** |
| **Track 5** | AutoResearch Autonomous Optimizer (Harness Ready via `leakage_audit.py`) | `Unlocked` | **P1** |
| **Track 6** | Principled `play_prob` Modeling + Cricsheet / Multi-League `ProjectionModel` | `Deferred (Separate Workstream)` | **P2** |

---

## Empirical Scorecard (`benchmarks/v2_leakage_baseline.json` -> `benchmarks/track0_3_comparison.json`)

| Strategy / Metric | `v2` Baseline | After Tracks 0–3 | Delta / Takeaway |
| :--- | :---: | :---: | :--- |
| **`RLAttentionBidder` — `NAR_ID`** | `0.6097` | **`0.6969`** | `+0.0872` stronger in-distribution |
| **`RLAttentionBidder` — Suboptimal T3 Filler Rate (ID / OOD)** | `13.89%` / `12.04%` | **`5.42%` / `4.58%`** | **`-61%` / `-62%` fewer junk filler snipes** |
| **`RLAttentionBidder` — Flagged Leaky Feature Groups** | `1/4` (`0.4982`) | **`0/4` (`max 0.073`)** | `est_wtp` pruned; feature leakage cleared |
| **`RLAttentionBidder` — `NAR_OOD` / `GR_OOD`** | `0.4860` / `0.797` | `0.4566` / `0.655` | Still trails `ARM` (`0.6390`) on extreme OOD styles |
| **`RLAttentionBidder` — `RobustScore`** | `0.5231` | **`0.5287`** | `+0.0056` net gain; `0.79 ms/lot` CPU latency |
| **`ShadowPriceBidder` — `RobustScore` (`T3Fill_ID`)** | `0.1383` (`14.32%`) | **`0.3190` (`5.26%`)** | **`+0.1807` jump** (`GR_OOD = 1.08`) with slot hurdle |

### Key Insight Guiding Tracks 4 & 5
Clearing `est_wtp` and adding the Two-Head `Bid/Pass` gate slashed suboptimal filler buys by **>60%** and cleared feature leakage (`0/4`). At the same time, the OOD benchmark revealed that `AdaptiveRecoveryManager` (`NAR_OOD = 0.6390`, `RobustScore = 0.6465`) outperforms `RLAttentionBidder` (`NAR_OOD = 0.4566`) when facing extreme unseen spending curves (`StarsAndScrubsBarbell`, `LateSetHoarder`, `ZICBidder`) because:
1. `rl_league_train.py` still trained against jittered versions of the 22 standard bots rather than **synthetic latent budget/utility-curve generators**.
2. Attending directly over **Last-M Sales Tape tokens** + **Top-K Remaining Pool tokens** (Track 4 Option B) enables live in-context regime adaptation.

---

## Completed Deliverables (Tracks 0–3)
- **Track 0 (`benchmarks/ood_blackboxes.py`, `benchmarks/leakage_audit.py`):** 5 strictly held-out OOD blackbox classes (`ZICBidder`, `StarsAndScrubsBarbell`, `LateSetHoarder`, `FranchiseStacker`, `HumanAnchorJumpBidder`), `NAR_ID / NAR_OOD / Δ_Belief / LeakageIndex / Exploitability` scorecard, and `models/rl_attn_v2_baseline.npz` preserved for reproducible side-by-side comparison.
- **Track 1 (`engine/strategies.py`, `engine/pta_strategies.py`, `engine/features.py`, `engine/rl_agent.py`):** `allow_zero_pass` clean pass semantics, `slot_reservation_delta`, `ablate_est_wtp`, and backward-compatible Two-Head `(logit_bid, mu_wtp)` pure-NumPy inference (`0.79 ms/lot`).
- **Track 2 (`engine/auction.py`, `engine/market.py`):** Live remaining-demand role replacement levels `D_t(r)` updating `dynamic_vorp_map`, `cr_per_vorp`, and `MarketAnalyzer` clearing-price ratios.
- **Track 3 (`engine/stochastic.py`, `engine/simulation.py`):** Strict `p_play = 1.0` mean-preserving private opponent beliefs (`perturb_pool_for_opponent`, `wrap_agent_private_pool`) and vectorized Gamma match variance season evaluator (`stochastic_season_scores`, exact `E[X] = μ_i` with pre-match `μ_i`-ordered C/VC).
- **Tests:** `tests/test_track0_3_ood_stochastic.py` + `tests/test_track1_2_vorp_pass.py` (`31/31` total unit tests passing + `test_mock_auction.py --both` passing).

---

## Track 4 (Next) — Representation Bake-Off + Synthetic Utility-Curve Opponents
1. **Disjoint Procedural Opponent Generator (Training-Only):** Sample continuous synthetic opponents `(early_set_appetite, star_convexity, team_concentration, bid_noise, reserve_floor)` during RL training without touching `benchmarks/ood_blackboxes.py`.
2. **Architecture Bake-Off (`< 2.0 ms` CPU gate):**
   - **Option A (`CleanSignals`):** De-leaked `global_vec` + observable `opp_mat` two-head policy (implemented).
   - **Option B (`HybridEntityAttn`):** Exact `ScheduleIndex` + cross-attention over raw **Top-K Remaining Pool**, **Opponents**, and **Last-M Sales Tape** tokens.
   - **Option C (`PureEntityTransformer`):** End-to-end Set Transformer over `CurrentLot`, `MyRoster`, `RemainingPool`, `Opponents`, and `SalesTape` tokens.

---

## Track 5 (Unlocked) — AutoResearch Autonomous Optimizer
- **Immutable Harness (`benchmarks/eval_autoresearch.py`):** Paired-seed evaluation optimizing `RobustScore` (`> 0.65` target to beat both `ARM` on OOD and `RLAttentionBidder` on ID) with `< 2.0 ms/lot` latency and `0` rule violations.
- **Candidate Sandbox (`autoresearch/`):** Timeboxed (~6–8 min) autonomous experiment loop with Git-ratchet keep/revert + `autoresearch/ledger.tsv` hypothesis log.

---

## Track 6 (Deferred Separate Workstream) — Principled `play_prob` & Cricsheet `ProjectionModel`
- Derive `play_prob` carefully from current IPL franchise squad depth charts, 4-overseas XI slot competition, and real IPL auction/retention prices alongside multi-league Cricsheet ball-by-ball projections.
