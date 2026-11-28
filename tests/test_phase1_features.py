"""
Phase 1 tests for MarketAnalyzer upgrades, ScheduleIndex exactness,
Empirical Bayes shrinkage, unified AuctionSignals extraction, edge cases,
and per-lot latency.
"""

from __future__ import annotations

import json
import random
import time
import unittest
from pathlib import Path

import numpy as np

from engine.auction import build_state, run_auction
from engine.features import (
    FEATURE_NAMES,
    ScheduleIndex,
    extract_signals,
    get_schedule_index,
    sample_confidence,
    shrunk_points,
)
from engine.market import MarketAnalyzer
from engine.pta_strategies import PTAManager, register_pta_strategies
from engine.strategies import Manager, STRATEGY_REGISTRY, StrategyParams, instantiate

register_pta_strategies()

ROOT = Path(__file__).resolve().parent.parent


class _DummyParams(StrategyParams):
    def get_bounds(self):
        return []


class _SignalSpyManager(PTAManager):
    def __init__(self, name: str, **kwargs):
        super().__init__(name=name, params=_DummyParams(), **kwargs)
        self.vectors: list[np.ndarray] = []
        self.total_extract_s: float = 0.0

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        t0 = time.perf_counter()
        sig = extract_signals(self, player, state, self._market)
        vec = sig.to_vector()
        self.total_extract_s += time.perf_counter() - t0
        self.vectors.append(vec)
        if self.slots == 0:
            return 0.0
        # Bid minimally so the spy remains active across nearly the whole auction
        return 0.5 if rnd == 1 else min(self.max_bid, player.get("base_price", 0.5))


class Phase1FeaturesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "player_pool.json") as f:
            cls.pool = json.load(f)

    def test_schedule_index_exactness(self):
        rng = random.Random(7)
        sidx = get_schedule_index()
        self.assertGreater(sidx.num_matches, 0)

        for size in range(0, 17):
            roster = rng.sample(self.pool, size)
            mgr = _SignalSpyManager(name="Check")
            for p in roster:
                mgr.buy(p, 1.0)
            self.assertAlmostEqual(sidx.season_score(roster), mgr.season_score(), places=6)

            cand = rng.choice(self.pool)
            top1, top2 = sidx.match_top2(roster)
            delta = sidx.marginal_season_score(roster, cand, top1=top1, top2=top2)
            exact_delta = sidx.season_score(roster + [cand]) - sidx.season_score(roster)
            self.assertAlmostEqual(delta, exact_delta, places=6)

        # Unknown team graceful handling + coverage_stats bounds
        unk = {**self.pool[0], "ipl_team": "UNK"}
        cov = sidx.coverage_stats(self.pool[:5], unk)
        self.assertAlmostEqual(cov["frac_0_covered"] + cov["frac_1_covered"] + cov["frac_2_covered"], 1.0, places=6)
        self.assertEqual(sidx.marginal_season_score(self.pool[:5], unk), 0.0)

        # Empty schedule fallback
        empty_idx = ScheduleIndex([])
        self.assertAlmostEqual(empty_idx.marginal_season_score(self.pool[:2], self.pool[3]), self.pool[3]["projected_points"])

    def test_market_analyzer_upgrades(self):
        m = MarketAnalyzer()
        t1_p = {"player_name": "T1Star", "role": "BAT", "tier": 1, "projected_points": 120.0, "vorp": 70.0, "base_price": 5.0}
        t3_p = {"player_name": "T3Depth", "role": "BOWL", "tier": 3, "projected_points": 45.0, "vorp": 10.0, "base_price": 1.0}

        # Fair price = 0.5 + vorp * 0.2 -> T1=14.5, T3=2.5
        m.record_sale(t1_p, price=26.1, buyer="Aggro", cr_per_vorp=0.2)   # ratio ~1.8
        m.record_sale(t1_p, price=26.1, buyer="Aggro", cr_per_vorp=0.2)
        m.record_sale(t3_p, price=1.75, buyer="Thrifty", cr_per_vorp=0.2) # ratio ~0.7
        m.record_unsold(t3_p)
        m.record_unsold(t3_p)

        self.assertAlmostEqual(m.unsold_rate, 2.0 / 5.0, places=6)
        self.assertGreater(m.t1_premium_ratio, 1.5)
        self.assertLess(m.t3_premium_ratio, 0.9)

        aggro_ratio = m.buyer_pay_ratio("Aggro", tier=1)
        thrifty_ratio = m.buyer_pay_ratio("Thrifty", tier=3)
        self.assertGreater(aggro_ratio, 1.5)
        self.assertLess(thrifty_ratio, 0.85)
        self.assertEqual(m.buyer_purchase_count("Aggro"), 2)
        self.assertEqual(m.buyer_purchase_count("UnknownBuyer"), 0)

        exp_t1 = m.expected_clearing_price(t1_p, cr_per_vorp=0.2)
        exp_t3 = m.expected_clearing_price(t3_p, cr_per_vorp=0.2)
        self.assertGreater(exp_t1, 14.5)
        self.assertGreaterEqual(exp_t3, t3_p["base_price"])

    def test_empirical_bayes_shrinkage(self):
        outlier = {"player_name": "Outlier", "projected_points": 143.7, "matches": 2}
        star = {"player_name": "Star", "projected_points": 137.0, "matches": 18}
        self.assertGreater(shrunk_points(star), shrunk_points(outlier))
        self.assertGreater(sample_confidence(star), sample_confidence(outlier))
        self.assertEqual(sample_confidence({"projected_points": 40.0, "matches": 0}), 0.0)

    def test_extract_signals_full_auction_and_edge_cases(self):
        random.seed(99)
        spy = _SignalSpyManager(name="RLSpy")
        opp_names = [
            "DynamicMaximizer",
            "FieldAwareAdaptor",
            "PositionalArbitrageur",
            "SquadCompletionBidder",
            "VampireMaximizer",
        ]
        agents = [spy] + [instantiate(nm, evolved=True) for nm in opp_names]
        run_auction([p.copy() for p in self.pool], agents, verbose=False)

        self.assertGreater(len(spy.vectors), 100)
        for vec in spy.vectors:
            self.assertEqual(vec.shape, (len(FEATURE_NAMES),))
            self.assertEqual(vec.dtype, np.float32)
            self.assertTrue(np.all(np.isfinite(vec)))
            self.assertTrue(np.all(vec >= -5.0) and np.all(vec <= 5.0))

        avg_ms = (spy.total_extract_s / len(spy.vectors)) * 1000.0
        print(f"\n  [Phase 1] {len(FEATURE_NAMES)} features | {len(spy.vectors)} lots | {avg_ms:.3f} ms/call")
        self.assertLess(avg_ms, 3.0)

        # Edge cases: slots==0, purse==0, remaining==[player], 0 opponents
        edge_agent = _SignalSpyManager(name="Edge")
        for p in self.pool[:16]:
            edge_agent.buy(p, 7.5)
        edge_agent.purse = 0.0
        state_min = build_state([edge_agent], [self.pool[20]], lot_idx=1, rnd=2)
        sig = extract_signals(edge_agent, self.pool[20], state_min, edge_agent._market)
        vec = sig.to_vector()
        self.assertEqual(vec.shape, (len(FEATURE_NAMES),))
        self.assertTrue(np.all(np.isfinite(vec)))

    def test_server_advice_style_state_compatibility(self):
        # 0 opponents and 7 opponents (matching server.py /api/advice shape)
        player = self.pool[0]
        agent = _SignalSpyManager(name="__me__")
        agent.purse = 95.0
        agent.buy(self.pool[5], 10.0)

        state_0 = {
            "players_remaining": len(self.pool) - 1,
            "cr_per_vorp": 0.35,
            "pool_by_role": {
                r: sorted([p for p in self.pool if p["role"] == r], key=lambda x: x["projected_points"], reverse=True)
                for r in ["BAT", "BOWL", "AR", "WK"]
            },
            "agent_states": {
                "__me__": {
                    "purse": agent.purse,
                    "slots": agent.slots,
                    "mandatory": agent.mandatory,
                    "name": "__me__",
                    "roster_players": [e["player"] for e in agent.roster],
                }
            },
        }
        sig0 = extract_signals(agent, player, state_0, MarketAnalyzer())
        self.assertTrue(np.all(np.isfinite(sig0.to_vector())))
        self.assertGreater(sig0.marginal_season_score, 0.0)
        self.assertGreaterEqual(sig0.expected_price, player["base_price"])

        # Add 7 opponents
        for i in range(7):
            state_0["agent_states"][f"Opp_{i}"] = {
                "purse": 100.0 - i * 5.0,
                "slots": 15,
                "mandatory": 12,
                "name": f"Opp_{i}",
                "roster_players": [self.pool[10 + i]],
            }
        sig7 = extract_signals(agent, player, state_0, MarketAnalyzer())
        self.assertTrue(np.all(np.isfinite(sig7.to_vector())))
        self.assertGreater(sig7.max_opp_wtp, 0.0)


if __name__ == "__main__":
    unittest.main()
