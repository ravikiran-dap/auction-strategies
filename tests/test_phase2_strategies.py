"""
Phase 2 tests for ShadowPriceBidder, upgraded SquadCompletionBidder &
AdaptiveRecoveryManager, FastAPI /api/advice compatibility, and variable
field_size / marquee_pressure CMA-ES evolution.
"""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

from engine.pta_strategies import (
    AdaptiveRecoveryManager,
    ShadowPriceBidder,
    ShadowPriceBidderParams,
    SquadCompletionBidder,
    register_pta_strategies,
)
from engine.simulation import evolve_strategy
from engine.strategies import STRATEGY_REGISTRY, instantiate

register_pta_strategies()

ROOT = Path(__file__).resolve().parent.parent


class Phase2StrategiesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "player_pool.json") as f:
            cls.pool = json.load(f)

    def test_shadow_price_bidder_registered_and_instantiates(self):
        self.assertIn("ShadowPriceBidder", STRATEGY_REGISTRY)
        agent = instantiate("ShadowPriceBidder", evolved=False)
        self.assertIsInstance(agent, ShadowPriceBidder)
        self.assertIsInstance(agent.params, ShadowPriceBidderParams)
        self.assertEqual(len(agent.params.to_vector()), len(agent.params.get_bounds()))

    def test_shadow_price_bidder_cvc_marginal_awareness(self):
        agent = ShadowPriceBidder(name="SPB", params=ShadowPriceBidderParams())
        # Fill 3 MI players on roster so MI matchdays are already saturated
        mi_players = [p for p in self.pool if p.get("ipl_team") == "MI"][:3]
        for p in mi_players:
            agent.buy(p, 5.0)

        p_mi = {
            "player_name": "Cand_MI",
            "role": "BAT",
            "projected_points": 90.0,
            "std_dev": 20.0,
            "vorp": 40.0,
            "tier": 2,
            "base_price": 2.0,
            "matches": 14,
            "ipl_team": "MI",
            "auction_set": 2,
        }
        p_gt = {**p_mi, "player_name": "Cand_GT", "ipl_team": "GT"}

        remaining = [p for p in self.pool if p["player_name"] not in {x["player_name"] for x in mi_players}]
        state = {
            "players_remaining": len(remaining) + 1,
            "cr_per_vorp": 0.3,
            "pool_by_role": {
                r: sorted(
                    [p for p in remaining + [p_mi, p_gt] if p["role"] == r],
                    key=lambda x: x["projected_points"],
                    reverse=True,
                )
                for r in ["BAT", "BOWL", "AR", "WK"]
            },
            "agent_states": {
                "SPB": {
                    "purse": agent.purse,
                    "slots": agent.slots,
                    "mandatory": agent.mandatory,
                    "name": "SPB",
                    "roster_players": [e["player"] for e in agent.roster],
                },
                "Opp1": {
                    "purse": 100.0,
                    "slots": 13,
                    "mandatory": 10,
                    "name": "Opp1",
                    "roster_players": [],
                },
            },
        }
        wtp_mi = agent.willingness_to_pay(p_mi, state, rnd=1)
        wtp_gt = agent.willingness_to_pay(p_gt, state, rnd=1)
        self.assertGreater(wtp_gt, wtp_mi)

    def test_server_advice_all_pta_strategies(self):
        from fastapi.testclient import TestClient
        import server

        client = TestClient(server.app)
        sample_player = self.pool[2]["player_name"]
        for strat in ("ShadowPriceBidder", "SquadCompletionBidder", "AdaptiveRecoveryManager"):
            resp = client.post(
                "/api/advice",
                json={
                    "player_name": sample_player,
                    "my_purse": 105.0,
                    "my_roster": [self.pool[0]["player_name"]],
                    "opponents": [
                        {"name": "OppA", "purse": 90.0, "roster": [self.pool[1]["player_name"]]},
                    ],
                    "strategy": strat,
                    "evolved": False,
                },
            )
            self.assertEqual(resp.status_code, 200, msg=f"{strat}: {resp.text}")
            data = resp.json()
            self.assertGreaterEqual(data["recommended_bid"], 0.0)

    def test_variable_cmaes_evolution_smoke(self):
        random.seed(123)
        with tempfile.TemporaryDirectory() as tmp:
            p_path = Path(tmp) / "params.json"
            s_path = Path(tmp) / "evolved.json"
            res = evolve_strategy(
                self.pool[:45],
                "ShadowPriceBidder",
                ["DynamicMaximizer", "FieldAwareAdaptor", "PositionalArbitrageur", "VampireMaximizer", "TeamDiversifier"],
                algo="cmaes",
                generations=1,
                mc_runs=2,
                evolved=False,
                params_path=p_path,
                save_path=s_path,
                plot=False,
                field_size=(4, 6),
                marquee_pressure=(1.0, 1.3),
            )
            self.assertIn("cmaes", res)
            self.assertTrue(p_path.exists())
            self.assertTrue(s_path.exists())


if __name__ == "__main__":
    unittest.main()
