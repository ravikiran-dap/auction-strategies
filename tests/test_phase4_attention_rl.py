"""
Phase 4 tests for Set-Attention observation extraction, NumPy/PyTorch
attention forward parity (including zero-opponent edge cases), and
RLAttentionBidder registration + FastAPI /api/advice integration.
"""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from engine.auction import run_auction
from engine.features import (
    ATTN_GLOBAL_DIM,
    MAX_OPPONENTS,
    OPP_FEATURE_DIM,
    extract_attention_obs,
)
from engine.pta_strategies import register_pta_strategies
from engine.rl_agent import (
    RLAttentionBidder,
    RLAttentionBidderParams,
    forward_attention_numpy,
    load_policy_weights,
)
from engine.rl_league_train import AttentionActorCritic, export_attn_policy_npz
from engine.strategies import STRATEGY_REGISTRY, instantiate

register_pta_strategies()

ROOT = Path(__file__).resolve().parent.parent


class Phase4AttentionRLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "player_pool.json") as f:
            cls.pool = json.load(f)

    def _build_state(self, n_opps: int) -> tuple[RLAttentionBidder, dict]:
        agent = RLAttentionBidder(name="__me__", params=RLAttentionBidderParams())
        agent.purse = 105.0
        agent.buy(self.pool[5], 8.0)

        agent_states = {
            "__me__": {
                "purse": agent.purse,
                "slots": agent.slots,
                "mandatory": agent.mandatory,
                "name": "__me__",
                "roster_players": [e["player"] for e in agent.roster],
            }
        }
        for i in range(n_opps):
            agent_states[f"Opp_{i}"] = {
                "purse": 110.0 - i * 4.0,
                "slots": 15,
                "mandatory": 12,
                "name": f"Opp_{i}",
                "roster_players": [self.pool[10 + i]],
            }

        state = {
            "players_remaining": len(self.pool) - 1,
            "cr_per_vorp": 0.3,
            "pool_by_role": {
                r: sorted(
                    [p for p in self.pool if p["role"] == r],
                    key=lambda x: x["projected_points"],
                    reverse=True,
                )
                for r in ["BAT", "BOWL", "AR", "WK"]
            },
            "agent_states": agent_states,
        }
        return agent, state

    def test_extract_attention_obs_shapes_and_mask(self):
        player = self.pool[0]
        for n_opps in (0, 5, 9):
            agent, state = self._build_state(n_opps)
            gv, om, mk = extract_attention_obs(agent, player, state, agent._market)
            self.assertEqual(gv.shape, (ATTN_GLOBAL_DIM,))
            self.assertEqual(om.shape, (MAX_OPPONENTS, OPP_FEATURE_DIM))
            self.assertEqual(mk.shape, (MAX_OPPONENTS,))
            self.assertTrue(np.all(np.isfinite(gv)))
            self.assertTrue(np.all(np.isfinite(om)))
            self.assertTrue(np.all(np.isfinite(mk)))
            self.assertEqual(int(mk.sum()), n_opps)
            if n_opps < MAX_OPPONENTS:
                self.assertTrue(np.all(om[n_opps:] == 0.0))

    def test_attention_numpy_torch_parity(self):
        torch.manual_seed(19)
        model = AttentionActorCritic()
        model.eval()
        g_mean = np.random.randn(ATTN_GLOBAL_DIM).astype(np.float32)
        g_std = (np.abs(np.random.randn(ATTN_GLOBAL_DIM)) + 0.2).astype(np.float32)
        o_mean = np.random.randn(OPP_FEATURE_DIM).astype(np.float32)
        o_std = (np.abs(np.random.randn(OPP_FEATURE_DIM)) + 0.2).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "attn_test.npz"
            export_attn_policy_npz(model, g_mean, g_std, o_mean, o_std, npz_path, obs_clip=10.0)
            weights = load_policy_weights(npz_path)
            self.assertIsNotNone(weights)

            for n_active in (0, 3, MAX_OPPONENTS):
                gv = np.random.randn(ATTN_GLOBAL_DIM).astype(np.float32)
                om = np.random.randn(MAX_OPPONENTS, OPP_FEATURE_DIM).astype(np.float32)
                mk = np.zeros((MAX_OPPONENTS,), dtype=np.float32)
                mk[:n_active] = 1.0

                np_out = forward_attention_numpy(gv, om, mk, weights)
                gx = np.clip((gv - g_mean) / (g_std + 1e-8), -10.0, 10.0).astype(np.float32)
                ox = np.clip((om - o_mean) / (o_std + 1e-8), -10.0, 10.0).astype(np.float32)
                with torch.no_grad():
                    t_out = float(
                        model.actor_mean(
                            torch.from_numpy(gx).unsqueeze(0),
                            torch.from_numpy(ox).unsqueeze(0),
                            torch.from_numpy(mk).unsqueeze(0),
                        ).item()
                    )
                self.assertTrue(np.isfinite(np_out))
                self.assertAlmostEqual(np_out, t_out, places=5)

    def test_rl_attention_bidder_registered_and_server_advice(self):
        self.assertIn("RLAttentionBidder", STRATEGY_REGISTRY)
        attn_agent = instantiate("RLAttentionBidder", evolved=False)
        self.assertIsInstance(attn_agent, RLAttentionBidder)

        random.seed(21)
        agents = [attn_agent] + [
            instantiate(nm, evolved=True)
            for nm in (
                "AdaptiveRecoveryManager",
                "ShadowPriceBidder",
                "DynamicMaximizer",
                "PositionalArbitrageur",
                "FieldAwareAdaptor",
            )
        ]
        run_auction([p.copy() for p in self.pool], agents, verbose=False)
        self.assertGreaterEqual(len(attn_agent.roster), 13)

        from fastapi.testclient import TestClient
        import server

        client = TestClient(server.app)
        for opps in (
            [],
            [{"name": "OppA", "purse": 95.0, "roster": [self.pool[2]["player_name"]]}],
        ):
            resp = client.post(
                "/api/advice",
                json={
                    "player_name": self.pool[0]["player_name"],
                    "my_purse": 110.0,
                    "my_roster": [self.pool[1]["player_name"]],
                    "opponents": opps,
                    "strategy": "RLAttentionBidder",
                    "evolved": False,
                },
            )
            self.assertEqual(resp.status_code, 200, msg=resp.text)
            self.assertGreaterEqual(resp.json()["recommended_bid"], 0.0)


if __name__ == "__main__":
    unittest.main()
