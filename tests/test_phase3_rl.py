"""
Phase 3 tests for Gymnasium AuctionEnv, pure-NumPy/PyTorch forward parity,
and RLBidder registration + FastAPI /api/advice integration.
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
from engine.features import FEATURE_NAMES
from engine.pta_strategies import register_pta_strategies
from engine.rl_agent import RLBidder, RLBidderParams, forward_numpy, load_policy_weights
from engine.rl_env import AuctionEnv
from engine.rl_train import ActorCritic, export_policy_npz
from engine.strategies import STRATEGY_REGISTRY, instantiate

register_pta_strategies()

ROOT = Path(__file__).resolve().parent.parent


class Phase3RLTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "player_pool.json") as f:
            cls.pool = json.load(f)

    def test_auction_env_gymnasium_loop(self):
        env = AuctionEnv(
            self.pool,
            field_size=(6, 8),
            marquee_pressure=(1.0, 1.3),
            proj_noise_std=0.02,
            evolved_opponents=True,
        )
        obs, info = env.reset(seed=42)
        self.assertEqual(obs.shape, (len(FEATURE_NAMES),))
        self.assertEqual(obs.dtype, np.float32)
        self.assertTrue(np.all(np.isfinite(obs)))
        self.assertIn("field_size", info)

        steps = 0
        done = False
        final_info: dict = {}
        while not done:
            action = np.array([0.1], dtype=np.float32)
            obs, reward, terminated, truncated, final_info = env.step(action)
            self.assertEqual(obs.shape, (len(FEATURE_NAMES),))
            self.assertTrue(np.all(np.isfinite(obs)))
            self.assertTrue(np.isfinite(reward))
            self.assertFalse(truncated)
            done = terminated or truncated
            steps += 1
            self.assertLess(steps, 400)

        self.assertGreater(steps, 5)
        for key in ("won", "my_score", "best_opp_score", "purse_remaining", "roster_size", "fire_sales", "field_size"):
            self.assertIn(key, final_info)

    def test_numpy_torch_forward_parity(self):
        torch.manual_seed(7)
        model = ActorCritic(obs_dim=len(FEATURE_NAMES), hidden_dim=128)
        model.eval()
        obs_mean = np.random.randn(len(FEATURE_NAMES)).astype(np.float32)
        obs_std = (np.abs(np.random.randn(len(FEATURE_NAMES))) + 0.2).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "test_policy.npz"
            export_policy_npz(model, obs_mean, obs_std, npz_path, obs_clip=10.0)
            weights = load_policy_weights(npz_path)
            self.assertIsNotNone(weights)

            for _ in range(10):
                obs = np.random.randn(len(FEATURE_NAMES)).astype(np.float32) * 2.0
                np_out = forward_numpy(obs, weights)
                x_norm = np.clip((obs - obs_mean) / (obs_std + 1e-8), -10.0, 10.0).astype(np.float32)
                with torch.no_grad():
                    t_out = float(model.actor_mean(torch.from_numpy(x_norm).unsqueeze(0)).item())
                self.assertAlmostEqual(np_out, t_out, places=5)

    def test_rl_bidder_registered_and_server_advice(self):
        self.assertIn("RLBidder", STRATEGY_REGISTRY)
        rl_agent = instantiate("RLBidder", evolved=False)
        self.assertIsInstance(rl_agent, RLBidder)

        # Runs cleanly in run_auction
        random.seed(11)
        agents = [rl_agent] + [
            instantiate(nm, evolved=True)
            for nm in ("DynamicMaximizer", "FieldAwareAdaptor", "PositionalArbitrageur", "ShadowPriceBidder", "TeamDiversifier")
        ]
        run_auction([p.copy() for p in self.pool], agents, verbose=False)
        self.assertGreaterEqual(len(rl_agent.roster), 13)

        # Works via FastAPI /api/advice
        from fastapi.testclient import TestClient
        import server

        client = TestClient(server.app)
        resp = client.post(
            "/api/advice",
            json={
                "player_name": self.pool[0]["player_name"],
                "my_purse": 110.0,
                "my_roster": [self.pool[1]["player_name"]],
                "opponents": [
                    {"name": "OppA", "purse": 95.0, "roster": [self.pool[2]["player_name"]]},
                ],
                "strategy": "RLBidder",
                "evolved": False,
            },
        )
        self.assertEqual(resp.status_code, 200, msg=resp.text)
        self.assertGreaterEqual(resp.json()["recommended_bid"], 0.0)


if __name__ == "__main__":
    unittest.main()
