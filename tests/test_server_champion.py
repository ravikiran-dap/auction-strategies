"""
tests/test_server_champion.py
=============================
FastAPI integration tests for AutoResearchChampionBidder and Track 4/5 entity
strategies in `server.py`:
  - GET /api/strategies exposes all entity + RL + PTA strategies
  - GET /api/playbook returns non-empty phases & tips for champion/entity/RL/SPB
  - POST /api/advice with AutoResearchChampionBidder returns valid ceiling,
    handles injured players (intel_mult == 0 -> 0.0 Cr), populates dynamic VORP
    state keys matching engine/auction.py, and responds in < 5 ms (warmed)
  - GET /caddy includes AutoResearchChampionBidder alongside SquadCompletionBidder
"""

from __future__ import annotations

import json
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import server
from engine.entity_agent import AutoResearchChampionBidder
from engine.intel import intel_mult


class ServerChampionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "player_pool.json", encoding="utf-8") as f:
            cls.pool = json.load(f)
        cls.client = TestClient(server.app)

    def test_strategies_endpoint_exposes_entity_and_champion(self):
        resp = self.client.get("/api/strategies")
        self.assertEqual(resp.status_code, 200, msg=resp.text)
        names = {s["name"] for s in resp.json()["strategies"]}
        for expected in (
            "AutoResearchChampionBidder",
            "EntityTransformerBidder",
            "HybridEntityBidder",
            "CleanSignalsBidder",
            "RLAttentionBidder",
            "RLBidder",
            "ShadowPriceBidder",
            "SquadCompletionBidder",
            "AdaptiveRecoveryManager",
        ):
            self.assertIn(expected, names)

    def test_playbook_endpoints_for_champion_entity_rl_spb(self):
        for strat in (
            "AutoResearchChampionBidder",
            "EntityTransformerBidder",
            "HybridEntityBidder",
            "CleanSignalsBidder",
            "RLAttentionBidder",
            "RLBidder",
            "ShadowPriceBidder",
        ):
            resp = self.client.get(f"/api/playbook?strategy={strat}")
            self.assertEqual(resp.status_code, 200, msg=f"{strat}: {resp.text}")
            data = resp.json()
            self.assertEqual(data["strategy"], strat)
            self.assertTrue(data["phases"], msg=f"{strat} playbook phases empty")
            self.assertTrue(data["tips"], msg=f"{strat} playbook tips empty")

    def test_advice_champion_valid_bid_latency_and_injured_zero(self):
        # Pick a healthy top player for bidding check
        healthy_player = next(
            p for p in self.pool
            if p.get("tier") == 1 and intel_mult(p["player_name"]) > 0.5
        )
        # Pick an injured player (intel_mult == 0.0)
        injured_player = next(
            (p for p in self.pool if intel_mult(p["player_name"]) == 0.0),
            None,
        )
        self.assertIsNotNone(injured_player, msg="Expected at least one intel_mult=0 player in pool")

        opponents = [
            {"name": f"Opp_{i}", "purse": 95.0 - i * 3.0, "roster": [self.pool[10 + i]["player_name"]]}
            for i in range(5)
        ]
        payload = {
            "player_name": healthy_player["player_name"],
            "current_bid": 2.0,
            "my_purse": 108.0,
            "my_roster": [self.pool[5]["player_name"], self.pool[6]["player_name"]],
            "opponents": opponents,
            "strategy": "AutoResearchChampionBidder",
            "evolved": False,
            "field_size": 6,
        }

        # Warm up weights, schedule index, and FastAPI handler
        warm = self.client.post("/api/advice", json=payload)
        self.assertEqual(warm.status_code, 200, msg=warm.text)
        warm_data = warm.json()
        self.assertEqual(warm_data["strategy"], "AutoResearchChampionBidder")
        self.assertGreaterEqual(warm_data["recommended_bid"], 0.0)
        self.assertLessEqual(warm_data["recommended_bid"], round(payload["my_purse"] * 0.20, 2) + 1e-6)
        self.assertIsInstance(warm_data["should_bid"], bool)

        # Measure direct handler latency (< 5 ms target) and full Windows TestClient roundtrip (< 30 ms)
        req_obj = server.AdviceRequest(**payload)
        server.post_advice(req_obj)
        n_iters = 20
        t0 = time.perf_counter()
        for _ in range(n_iters):
            res_direct = server.post_advice(req_obj)
            self.assertEqual(res_direct["strategy"], "AutoResearchChampionBidder")
        direct_ms = (time.perf_counter() - t0) / n_iters * 1000.0
        self.assertLess(direct_ms, 5.0, msg=f"post_advice() avg latency {direct_ms:.2f} ms >= 5.0 ms")

        t1 = time.perf_counter()
        for _ in range(5):
            r = self.client.post("/api/advice", json=payload)
            self.assertEqual(r.status_code, 200)
        http_ms = (time.perf_counter() - t1) / 5.0 * 1000.0
        self.assertLess(http_ms, 30.0, msg=f"/api/advice TestClient roundtrip {http_ms:.2f} ms >= 30.0 ms")

        # Injured player (intel_mult == 0.0) -> 0.0 Cr
        inj_payload = dict(payload, player_name=injured_player["player_name"], current_bid=0.5)
        inj_resp = self.client.post("/api/advice", json=inj_payload)
        self.assertEqual(inj_resp.status_code, 200, msg=inj_resp.text)
        self.assertEqual(inj_resp.json()["recommended_bid"], 0.0)
        self.assertFalse(inj_resp.json()["should_bid"])

    def test_advice_populates_dynamic_vorp_keys(self):
        captured: dict = {}
        orig_wtp = AutoResearchChampionBidder.willingness_to_pay

        def _spy_wtp(self_agent, player: dict, state: dict, rnd: int) -> float:
            captured["keys"] = set(state.keys())
            captured["dynamic_rep_levels"] = dict(state.get("dynamic_rep_levels", {}))
            captured["dynamic_vorp_map"] = dict(state.get("dynamic_vorp_map", {}))
            captured["cr_per_vorp"] = state.get("cr_per_vorp")
            return orig_wtp(self_agent, player, state, rnd)

        rostered_name = self.pool[3]["player_name"]
        target_name = self.pool[0]["player_name"]
        with patch.object(AutoResearchChampionBidder, "willingness_to_pay", _spy_wtp):
            resp = self.client.post(
                "/api/advice",
                json={
                    "player_name": target_name,
                    "my_purse": 112.0,
                    "my_roster": [rostered_name],
                    "opponents": [
                        {"name": "Opp1", "purse": 100.0, "roster": [self.pool[4]["player_name"]]},
                    ],
                    "strategy": "AutoResearchChampionBidder",
                    "evolved": False,
                    "field_size": 8,
                },
            )
        self.assertEqual(resp.status_code, 200, msg=resp.text)
        self.assertIn("dynamic_rep_levels", captured["keys"])
        self.assertIn("dynamic_vorp_map", captured["keys"])
        self.assertEqual(set(captured["dynamic_rep_levels"].keys()), {"BAT", "BOWL", "AR", "WK"})
        self.assertIn(target_name, captured["dynamic_vorp_map"])
        self.assertNotIn(rostered_name, captured["dynamic_vorp_map"])
        self.assertGreater(captured["cr_per_vorp"], 0.0)

    def test_caddy_html_exposes_champion_and_preserves_scb(self):
        resp = self.client.get("/caddy")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("AutoResearchChampionBidder", resp.text)
        self.assertIn("SquadCompletionBidder", resp.text)


if __name__ == "__main__":
    unittest.main()
