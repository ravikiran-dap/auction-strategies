# IPL Auction Strategy Platform — Living Research & Optimization Plan (ROADMAP)

> **Milestone Reached (Tracks 0–5 Completed & Ratified):** End-to-end **Option C (`EntityTransformerBidder` over 5 raw entity sets)** won the Track 4 representation bake-off, and Track 5 **AutoResearch** (`exp_05_unspent_pen`: Portfolio Teacher BC + Unspent-Purse Shaping) ratified **`AutoResearchChampionBidder`** at **`CompositeRobustScore = 0.6500 ± 0.0188`** (`--full`, 135 auctions × 64 stochastic seasons), statistically beating **`AdaptiveRecoveryManager` (`+0.0665`, `z = +2.63`)** and **Track 0–3 `RLAttentionBidder` (`+0.1515`, `z = +4.50`)** at **`1.09 ms/lot`** pure-NumPy CPU latency.

---

## Status Tracker

| Track | Focus Area | Status | Priority |
| :--- | :--- | :--- | :--- |
| **Track 0** | Overfitting & Feature-Leakage Quantification Suite (`benchmarks/leakage_audit.py`) | `Completed & Committed` | **P0** |
| **Track 1** | Pass Discipline, Two-Head `Bid/Pass` Gate & Option Value (`engine/rl_agent.py`) | `Completed & Committed` | **P0** |
| **Track 2** | Dynamic Remaining-Demand VORP (`engine/auction.py` & `engine/market.py`) | `Completed & Committed` | **P0** |
| **Track 3** | Private Opponent Beliefs & Mean-Preserving Match Variance (`engine/stochastic.py`) | `Completed & Committed` | **P0** |
| **Track 4** | Representation Bake-Off (`engine/representations.py`, `engine/entity_agent.py`) | `Completed (Option C Won)` | **P1** |
| **Track 5** | AutoResearch Optimizer (`benchmarks/eval_autoresearch.py`, `autoresearch/ledger.tsv`) | `Completed & Ratified` | **P1** |
| **Track 6** | Principled `play_prob` Modeling + Cricsheet / Multi-League `ProjectionModel` | `Deferred (Separate Workstream)` | **P2** |

---

## Full Ratification Leaderboard (`benchmarks/track4_5_results.json`, `n=45`/slice × 64 seasons)

| Strategy | Architecture | `Composite (±SE)` | `NAR_OOD` | `NAR_ID_Mixed` | `NAR_Elite` | `GR_OOD` | `UtilOOD` | Filler Rate | Latency |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`AutoResearchChampionBidder`** | **Opt C + Portfolio BC + Purse Pen** | **`0.6500 ± 0.0188`** | **`0.8328`** (`85.3%`) | `0.6384` (`68.9%`) | **`0.3350`** (`44.6%`) | **`1.305`** | **`95.0%`** | **`0.76%`** | **`1.09 ms`** |
| `AdaptiveRecoveryManager` | Upgraded PTA Portfolio | `0.5835 ± 0.0211` | `0.8333` (`85.4%`) | `0.5520` (`60.9%`) | `0.1717` (`31.0%`) | `1.510` | `94.8%` | `3.84%` | `1.07 ms` |
| `HybridEntityBidder` | Opt B (`Pool+Opp+SalesTape`) | `0.5226 ± 0.0279` | `0.6309` (`67.6%`) | `0.5191` (`58.3%`) | `0.3317` (`44.3%`) | `1.215` | `97.6%` | `5.23%` | `1.77 ms` |
| `RLAttentionBidder` (Track 0–3) | 1-Set Attn (De-leaked) | `0.4985 ± 0.0289` | `0.5610` (`61.8%`) | **`0.6996`** (`73.9%`) | `0.1446` (`28.7%`) | `0.802` | `85.9%` | `3.43%` | `1.46 ms` |
| `CleanSignalsBidder` | Opt A (`CleanSignals` + Proc) | `0.4681 ± 0.0293` | `0.6239` (`67.1%`) | `0.3665` (`45.0%`) | `0.3096` (`42.5%`) | `1.702` | `98.3%` | `7.41%` | `1.36 ms` |
| `ShadowPriceBidder` | Opportunity-Cost Heuristic | `0.3628 ± 0.0272` | `0.4697` (`53.5%`) | `0.3366` (`42.3%`) | `0.2017` (`33.5%`) | `1.395` | `97.0%` | `3.93%` | `0.82 ms` |

### Paired-Seed Statistical Significance
- **vs. `AdaptiveRecoveryManager`:** `+0.0665 ± 0.0253` (`z = +2.63`, `p < 0.01`)
- **vs. Track 0–3 `RLAttentionBidder`:** `+0.1515 ± 0.0337` (`z = +4.50`)
- **vs. `ShadowPriceBidder`:** `+0.2872 ± 0.0289` (`z = +9.93`)

---

## AutoResearch Experiment Ledger (`autoresearch/ledger.tsv`)
1. `exp_01_opt_a_clean` (`option_a`): `Composite = 0.4670`, `UtilOOD = 98.8%` -> `Accepted`
2. `exp_02_opt_b_hybrid` (`option_b`): `Composite = 0.5030`, `NAR_Elite = 0.3508` -> `Accepted`
3. `exp_03_opt_c_entity` (`option_c` 5-Set EntityTransformer): `Composite = 0.6251`, `NAR_Elite = 0.4000` -> `Accepted`
4. `exp_04_portfolio_bc` (`option_c` + `ARM/SPB` Portfolio Teacher BC): `Composite = 0.6553`, `NAR_ID = 0.6992` -> `Accepted`
5. `exp_05_unspent_pen` (`option_c` + terminal unspent-purse penalty): **`Composite = 0.6580`**, `NAR_OOD = 0.8796`, `UtilOOD = 94.7%` -> **`Accepted (Champion)`**
6. `exp_06_proc_65_kl` (`option_c`, 65% proc + looser KL): `Composite = 0.5741` -> `Rejected`
7. `exp_07_surplus_gate` (`option_c`, manual `+0.85` gate bias): `Composite = 0.5326` -> `Rejected`
8. `exp_08_final_refine` (`option_b`, transfer recipe): `Composite = 0.5873` -> `Rejected`

---

## Remaining Separate Workstream — Track 6 (`play_prob` & Cricsheet `ProjectionModel`)
- Derive `play_prob` carefully from current IPL franchise squad depth charts, 4-overseas XI slot competition, and real IPL auction/retention prices alongside multi-league Cricsheet ball-by-ball projections.
