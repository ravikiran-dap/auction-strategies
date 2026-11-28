"""
Phase 0 integrity and regression tests for the auction engine, scoring,
PTA strategies, and FastAPI advisor parity.
"""

from __future__ import annotations

import json
import random
import unittest
from pathlib import Path
from unittest.mock import patch

from engine.auction import run_auction
from engine.pta_strategies import (
    AdaptiveRecoveryManager,
    AdaptiveRecoveryManagerParams,
    PTAManager,
    SquadCompletionBidder,
    SquadCompletionBidderParams,
    register_pta_strategies,
)
from engine.simulation import _theoretical_max, run_monte_carlo
from engine.strategies import Manager, STRATEGY_REGISTRY, StrategyParams

register_pta_strategies()

ROOT = Path(__file__).resolve().parent.parent


def _make_player(
    name: str,
    role: str = "BAT",
    pts: float = 80.0,
    tier: int = 2,
    team: str = "MI",
    base: float = 2.0,
    aset: int = 1,
) -> dict:
    return {
        "player_name": name,
        "role": role,
        "projected_points": pts,
        "std_dev": 20.0,
        "vorp": max(0.0, pts - 45.0),
        "tier": tier,
        "base_price": base,
        "is_marquee": tier == 1,
        "matches": 14,
        "ipl_team": team,
        "auction_set": aset,
    }


class _SpyParams(StrategyParams):
    def get_bounds(self):
        return []


class _SpyManager(Manager):
    def __init__(self, name: str, **kwargs):
        super().__init__(name=name, params=_SpyParams(), **kwargs)
        self.observations: list[dict] = []

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        pool_names = [
            p["player_name"]
            for plist in state["pool_by_role"].values()
            for p in plist
        ]
        self.observations.append(
            {
                "lot_idx": state.get("lot_idx"),
                "round": state.get("round"),
                "players_remaining": state["players_remaining"],
                "player_name": player["player_name"],
                "role_pool_names": [
                    p["player_name"] for p in state["pool_by_role"][player["role"]]
                ],
                "all_pool_names": pool_names,
                "bought_names": [
                    p["player_name"]
                    for a_state in state["agent_states"].values()
                    for p in a_state["roster_players"]
                ],
            }
        )
        return min(self.max_bid, max(player.get("base_price", 0.5), 3.0))


class Phase0IntegrityTests(unittest.TestCase):
    def test_remaining_integrity_in_run_auction(self):
        random.seed(123)
        roles = ["BAT", "BOWL", "AR", "WK"]
        teams = ["MI", "CSK", "RCB", "KKR", "GT"]
        pool = [
            _make_player(
                f"Player_{i}",
                role=roles[i % 4],
                pts=110.0 - i * 2.5,
                tier=1 if i < 6 else 2,
                team=teams[i % 5],
                base=2.0 if i < 6 else 1.0,
                aset=1 + (i // 5),
            )
            for i in range(20)
        ]
        agents = [
            _SpyManager(name=f"Agent_{i}", total_purse=50.0, min_roster=3, max_roster=4)
            for i in range(4)
        ]
        run_auction(pool, agents, verbose=False)

        obs = agents[0].observations
        self.assertGreater(len(obs), 0)

        # lot_idx increments strictly by 1 across the entire auction
        lot_indices = [o["lot_idx"] for o in obs]
        self.assertEqual(lot_indices, list(range(1, len(obs) + 1)))

        # Round 1 players_remaining strictly decreases by 1 per lot (no sold/unsold inflation)
        r1_rem = [o["players_remaining"] for o in obs if o["round"] == 1]
        for prev, curr in zip(r1_rem, r1_rem[1:]):
            self.assertEqual(curr, prev - 1)

        # Active lot is in its role pool; no already-bought player appears in remaining
        for o in obs:
            self.assertIn(o["player_name"], o["role_pool_names"])
            overlap = set(o["all_pool_names"]) & set(o["bought_names"])
            self.assertEqual(overlap, set())

    def test_server_advice_remaining_parity(self):
        from fastapi.testclient import TestClient
        import server

        with open(ROOT / "player_pool.json") as f:
            pool = json.load(f)

        # Pick the top BAT in the pool so we can verify cliff/active lot inclusion
        top_bat = max(
            (p for p in pool if p["role"] == "BAT"),
            key=lambda p: p["projected_points"],
        )
        bat_name = top_bat["player_name"]
        # Pick another player as already rostered
        other_player = next(p["player_name"] for p in pool if p["player_name"] != bat_name)

        captured_state: dict = {}

        class _AdviceSpy(PTAManager):
            def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
                captured_state["player"] = player["player_name"]
                captured_state["bat_names"] = [
                    p["player_name"] for p in state["pool_by_role"]["BAT"]
                ]
                captured_state["all_names"] = {
                    p["player_name"]
                    for plist in state["pool_by_role"].values()
                    for p in plist
                }
                return 10.0

        with patch.dict(STRATEGY_REGISTRY, {"_AdviceSpy": (_AdviceSpy, _SpyParams)}):
            client = TestClient(server.app)
            resp = client.post(
                "/api/advice",
                json={
                    "player_name": bat_name,
                    "my_purse": 100.0,
                    "my_roster": [other_player],
                    "opponents": [],
                    "strategy": "_AdviceSpy",
                    "evolved": False,
                },
            )

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertGreaterEqual(data["recommended_bid"], 0.0)
        self.assertIn(bat_name, captured_state["bat_names"])
        self.assertNotIn(other_player, captured_state["all_names"])

    def test_season_score_all_eligible_plus_cvc(self):
        import engine.strategies as strat_mod

        fake_schedule = [
            {"match_id": "1", "team1": "MI", "team2": "CSK"},
            {"match_id": "2", "team1": "RCB", "team2": "KKR"},
        ]
        mgr = _SpyManager(name="Tester")
        mgr.buy(_make_player("M1", pts=100.0, team="MI"), 5.0)
        mgr.buy(_make_player("M2", pts=80.0, team="MI"), 4.0)
        mgr.buy(_make_player("M3", pts=60.0, team="MI"), 3.0)
        mgr.buy(_make_player("G1", pts=90.0, team="GT"), 4.0)

        with patch.object(strat_mod, "SCHEDULE", fake_schedule):
            score = mgr.season_score()

        # Match 1: MI vs CSK -> M1 (100*2) + M2 (80*1.5) + M3 (60*1) = 380.0
        # Match 2: RCB vs KKR -> 0.0
        self.assertAlmostEqual(score, 380.0)

    def test_theoretical_max_schedule_aware(self):
        with open(ROOT / "player_pool.json") as f:
            pool = json.load(f)

        t_max = _theoretical_max(pool)
        top_16 = sorted(pool, key=lambda p: p["projected_points"], reverse=True)[:16]
        mgr = _SpyManager(name="Top16")
        for p in top_16:
            mgr.buy(p, 1.0)

        self.assertAlmostEqual(t_max, mgr.season_score(), places=4)
        self.assertGreater(t_max, 5000.0)

    def test_scb_cliff_normalization(self):
        def _run_scb(pool_bats: list[dict], target: dict, cliff_thresh: float) -> float:
            params = SquadCompletionBidderParams(cliff_boost_threshold=cliff_thresh)
            agent = SquadCompletionBidder(name="SCB", params=params)
            state = {
                "players_remaining": 120,
                "cr_per_vorp": 0.3,
                "pool_by_role": {"BAT": pool_bats, "BOWL": [], "AR": [], "WK": []},
                "agent_states": {
                    "SCB": {
                        "purse": 120.0,
                        "slots": 16,
                        "mandatory": 13,
                        "name": "SCB",
                        "roster_players": [],
                    }
                },
            }
            return agent.willingness_to_pay(target, state, rnd=1)

        # Case A: small fractional cliff (5 / 100 = 0.05 < 0.15) on equal-match team -> NO boost
        b1 = _make_player("B1", role="BAT", pts=100.0, tier=1, team="MI")
        b2 = _make_player("B2", role="BAT", pts=95.0, tier=1, team="MI")
        wtp_default = _run_scb([b1, b2], b1, cliff_thresh=0.15)
        wtp_disabled = _run_scb([b1, b2], b1, cliff_thresh=0.99)
        self.assertAlmostEqual(wtp_default, wtp_disabled, places=6)

        # Case B: non-#1 player (B2) -> NO boost even if #1-#2 gap is large
        b1_big = _make_player("B1_big", role="BAT", pts=130.0, tier=1, team="MI")
        b2_small = _make_player("B2_small", role="BAT", pts=80.0, tier=2, team="CSK")
        wtp_non_top_def = _run_scb([b1_big, b2_small], b2_small, cliff_thresh=0.15)
        wtp_non_top_dis = _run_scb([b1_big, b2_small], b2_small, cliff_thresh=0.99)
        self.assertAlmostEqual(wtp_non_top_def, wtp_non_top_dis, places=6)

        # Case C: #1 player with large fractional cliff (30 / 100 = 0.30 > 0.15) -> boost triggers
        b2_low = _make_player("B2_low", role="BAT", pts=70.0, tier=2, team="CSK")
        wtp_cliff_on = _run_scb([b1, b2_low], b1, cliff_thresh=0.15)
        wtp_cliff_off = _run_scb([b1, b2_low], b1, cliff_thresh=0.99)
        self.assertGreater(wtp_cliff_on, wtp_cliff_off)

    def test_arm_substitute_lifecycle(self):
        arm = AdaptiveRecoveryManager(
            name="ARM",
            params=AdaptiveRecoveryManagerParams(recovery_threshold=0.99),
        )
        lost_bowl = _make_player("LostStarBowl", role="BOWL", pts=120.0, tier=1, team="MI")
        sub_bowl = _make_player("TopRemBowl", role="BOWL", pts=105.0, tier=1, team="GT")
        current_bat = _make_player("SomeBat", role="BAT", pts=90.0, tier=2, team="CSK")

        # Opponent buys lost_bowl when ARM has plenty of cash -> triggers lost target tracking
        arm.on_sale(lost_bowl, price=10.0, buyer="OtherTeam", cr_per_vorp=0.3)
        self.assertEqual(len(arm._lost_targets), 1)

        # Force recovery mode via _lost_pts_gap > 50 and query WTP on a BAT
        arm._lost_pts_gap = 60.0
        state = {
            "players_remaining": 10,
            "cr_per_vorp": 0.3,
            "pool_by_role": {
                "BAT": [current_bat],
                "BOWL": [sub_bowl],
                "AR": [],
                "WK": [],
            },
            "agent_states": {
                "ARM": {
                    "purse": 110.0,
                    "slots": 15,
                    "mandatory": 12,
                    "name": "ARM",
                    "roster_players": [],
                },
                "OtherTeam": {
                    "purse": 90.0,
                    "slots": 15,
                    "mandatory": 12,
                    "name": "OtherTeam",
                    "roster_players": [lost_bowl],
                },
            },
        }
        arm.willingness_to_pay(current_bat, state, rnd=1)
        self.assertEqual(arm._substitute_target, "TopRemBowl")

        # Once the substitute target is sold, _substitute_target must reset to None
        arm.on_sale(sub_bowl, price=8.0, buyer="OtherTeam", cr_per_vorp=0.3)
        self.assertIsNone(arm._substitute_target)

    def test_variable_field_size_monte_carlo(self):
        random.seed(42)
        with open(ROOT / "player_pool.json") as f:
            pool = json.load(f)

        subset_strats = list(STRATEGY_REGISTRY.keys())[:10]
        res = run_monte_carlo(
            pool,
            strategy_names=subset_strats,
            n=10,
            field_size=(6, 10),
            evolved=True,
            verbose=False,
        )
        total_share = sum(r.win_share for r in res.values())
        self.assertAlmostEqual(total_share, 1.0, places=6)
        total_games = sum(r.participations for r in res.values())
        self.assertGreaterEqual(total_games, 6 * 10)
        self.assertLessEqual(total_games, 10 * 10)


if __name__ == "__main__":
    unittest.main()
