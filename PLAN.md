# IPL Auction Strategy Platform — v2 Plan & Progress

This document captures the full phased roadmap executed on branch `v2` (and remaining ideas for future branches).

---

## Completed Phases (on `v2`)

### Phase 0 — Engine Integrity & Reproducible Baseline
- **Fixed `remaining` pool tracking** (`engine/auction.py`): sliced `current_lots[idx:] + unsold + lot_pool` so sold lots are removed and unsold lots are not double-counted; added `lot_idx` and `round` to `build_state()`.
- **Aligned `/api/advice` parity** (`server.py`): included the active lot in `remaining` to match `run_auction()` so `SquadBuilder.target_priority_score()` computes `cliff` consistently.
- **Fixed match-by-match scoring** (`engine/strategies.py`): updated `Manager.season_score()` so every eligible roster player scores `1×` per match in `ipl_2025_schedule.json`, plus `+1.0×` (Captain) and `+0.5×` (Vice-Captain).
- **Fixed simulation & fitness scaling** (`engine/simulation.py`): fixed `_wrap_marquee_pressure()` to check `rnd == 1 and lot_idx <= 30`, updated `_theoretical_max()` to be schedule-aware, and added variable `field_size: int | tuple[int, int]` support to `run_monte_carlo()` and evolution.
- **Fixed PTA edge cases** (`engine/pta_strategies.py`): normalized `role_cliff` in `SquadCompletionBidder` and fixed `_substitute_target` lifecycle in `AdaptiveRecoveryManager`.
- **Tests & Baseline**: `tests/test_phase0_integrity.py` (7 tests) + `benchmarks/phase0_baseline.json`.

### Phase 1 — Shared State & Signal Extraction Layer
- **Upgraded `MarketAnalyzer`** (`engine/market.py`): added `record_unsold()` / `unsold_rate`, tier-specific premiums (`premium_ratio_for_tier()`), `expected_clearing_price()`, and online Bayesian-shrunk per-buyer profiling (`buyer_pay_ratio()`).
- **Created `engine/features.py`**: unified `extract_signals()` (`68` normalized `float32` features in `FEATURE_NAMES`) across 7 signal groups:
  1. Self state (`10`)
  2. Lot valuation & Empirical Bayes shrinkage (`15`)
  3. Exact O(|matches|) `ScheduleIndex.marginal_season_score()` & C/VC coverage (`10`)
  4. Auction-set lookahead & marginal cliffs (`10`)
  5. Market & tier/role liquidity (`7`)
  6. Opponent contention & 2nd-price dynamics (`10`)
  7. C/VC-aware greedy completion & marginal shadow price of ₹1 Cr $\lambda$ (`6`)
- **Tests**: `tests/test_phase1_features.py` (5 tests, `< 1.0 ms/call` extraction latency).

### Phase 2 — `ShadowPriceBidder`, Upgraded PTA & CMA-ES Evolution
- **Added `ShadowPriceBidder`** (`engine/pta_strategies.py`): values each lot using same-state `marginal_season_score / marginal_alt_mean`, opportunity-cost `break_even_price`, schedule-aware role/team cliffs, liquidity, tier market temperature, and online buyer-profiled 2nd-price shading & denial.
- **Upgraded `SquadCompletionBidder` & `AdaptiveRecoveryManager`**: integrated same-state `marginal_ratio`, field-size exponent scaling, uncovered-matchday priority boost, and C/VC-aware `relative_standing_cvc`.
- **Evolved & Benchmarked**: ran CMA-ES across variable `(6, 10)` fields and `(1.0, 1.4)` marquee pressure (`evolved_params.json`, `strategy_params.json`, `benchmarks/phase2_results.json`) + `tests/test_phase2_strategies.py`.

### Phase 3 — Gymnasium Environment & PPO RL Agent (`RLBidder`)
- **Single-lot refactor** (`engine/auction.py`): extracted `resolve_lot()` with `wtp_overrides` so `run_auction()` and RL share identical auction mechanics.
- **Gymnasium Environment** (`engine/rl_env.py`): `AuctionEnv` (`68`-dim obs, `[-1, 1]` continuous action mapped via `action_to_wtp(a) = cash_per_slot * exp(1.8 * a)`).
- **Pure-NumPy Inference** (`engine/rl_agent.py`): `RLBidder` (zero `torch` import at runtime, mtime-cached `models/rl_ppo_policy.npz`).
- **Two-Stage Trainer** (`engine/rl_train.py`): Behavior Cloning warm-start + PPO with Critic warmup & KL-to-BC anchor + `tests/test_phase3_rl.py` + `benchmarks/phase3_results.json`.

### Phase 4 — Set-Attention Opponent Encoder (`RLAttentionBidder`) & League Self-Play
- **Per-Opponent Set Observations** (`engine/features.py`): `extract_attention_obs()` returning `(global_vec [72], opp_mat [9×10], opp_mask [9])`.
- **Set-Attention Strategy** (`engine/rl_agent.py`): `RLAttentionBidder` with pure-NumPy masked dot-product attention + masked max-pooling over active opponents (`models/rl_attn_policy.npz`).
- **Parallel League PPO** (`engine/rl_league_train.py`): Sharp `ShadowPriceBidder` BC + 4-worker parallel League Self-Play PPO across Elite H2H, variable `6–10` mixed, and high-marquee-pressure tables + frozen league snapshots.
- **Tests & Results** (`tests/test_phase4_attention_rl.py`, `benchmarks/phase4_results.json`):
  - **#1 across all 7 scenarios**: `fixed_6` (**21.5% / 87.8%** per game), `fixed_8` (**29.5% / 84.3%**), `var_6_10_p1.0` (**24.7% / 81.3%**), `var_6_10_p1.4` (**25.0% / 77.3%**), Elite 6-Way H2H (**72.0%** at `p=1.0`, **76.7%** at `p=1.4`), and Elite 7-Way H2H (**64.0%**).

---

## Future Ideas (for Next Branches)
1. **UI & Server Defaults**: Wire `RLAttentionBidder` as the default/recommended strategy in `ipl_live_advisor.html` and `caddy.html`, and refresh `insights.json` via `main.py simulate`.
2. **Real Human Personas (`personas.json`)**: Extract or define human manager profiles from past auctions and include them in `AuctionEnv` / `AttentionAuctionEnv` opponent sampling.
3. **Intra-Lot Bidding Dynamics**: Feed mid-lot opponent drop-out / bid-war signals into `MarketAnalyzer` to update opponent valuation posteriors in real time.
4. **Ensemble / Portfolio Mode**: Combine `RLAttentionBidder` and `AdaptiveRecoveryManager` (or train a multi-head critic/actor) for live tournament play.
