"""
Unit tests for Track 3 (unbiased stochasticity) and Track 0 (OOD blackboxes
& leakage audit metrics).
"""

from __future__ import annotations

import copy
import json
import random
import unittest
from pathlib import Path

import numpy as np

from benchmarks.leakage_audit import (
    compute_nar,
    compute_robust_score,
    evaluate_suite,
    probe_exploitability,
    run_feature_leakage_audit,
)
from benchmarks.ood_blackboxes import (
    OOD_REGISTRY,
    FranchiseStacker,
    HumanAnchorJumpBidder,
    LateSetHoarder,
    StarsAndScrubsBarbell,
    ZICBidder,
    sample_ood_opponents,
)
from engine.auction import run_auction
from engine.pta_strategies import register_pta_strategies
from engine.simulation import run_monte_carlo
from engine.stochastic import perturb_pool_for_opponent, stochastic_season_scores
from engine.strategies import STRATEGY_REGISTRY, instantiate

register_pta_strategies()

ROOT = Path(__file__).resolve().parent.parent


class Track3StochasticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "player_pool.json") as f:
            cls.pool = json.load(f)

    def test_perturb_pool_mean_preservation_and_immutability(self):
        orig_snapshot = copy.deepcopy(self.pool)
        rng = np.random.default_rng(12345)
        n_draws = 500
        accum = np.zeros(len(self.pool), dtype=np.float64)

        for _ in range(n_draws):
            pert = perturb_pool_for_opponent(
                self.pool,
                rng,
                belief_sigma=0.18,
                team_affinity_sigma=0.10,
                role_affinity_sigma=0.08,
            )
            self.assertEqual(len(pert), len(self.pool))
            for idx, (orig, p) in enumerate(zip(self.pool, pert)):
                accum[idx] += p["projected_points"]
                self.assertEqual(p.get("matches"), orig.get("matches"))
                self.assertGreaterEqual(p["vorp"], 0.0)

        # Shared pool must remain strictly unmodified
        self.assertEqual(self.pool, orig_snapshot)

        # Empirical mean of mu_hat converges to true mu (mean-preserving lognormal)
        emp_means = accum / n_draws
        true_mus = np.array([p["projected_points"] for p in self.pool], dtype=np.float64)
        rel_mean_err = abs(float(emp_means.mean() - true_mus.mean())) / float(true_mus.mean())
        self.assertLess(rel_mean_err, 0.025)

    def test_stochastic_season_scores_unbiased_and_win_shares(self):
        random.seed(7)
        agents = [
            instantiate(nm, evolved=True)
            for nm in (
                "ShadowPriceBidder",
                "AdaptiveRecoveryManager",
                "DynamicMaximizer",
                "PositionalArbitrageur",
                "FieldAwareAdaptor",
                "VampireMaximizer",
            )
        ]
        run_auction([p.copy() for p in self.pool], agents, verbose=False)

        det_scores = {a.name: a.season_score() for a in agents}
        res = stochastic_season_scores(agents, n_seasons=2000, seed=99)

        self.assertEqual(res["n_seasons"], 2000)
        self.assertAlmostEqual(sum(res["win_shares"].values()), 1.0, places=9)
        for a in agents:
            self.assertAlmostEqual(res["deterministic_scores"][a.name], det_scores[a.name], places=5)
            rel_err = abs(res["expected_scores"][a.name] - det_scores[a.name]) / max(1.0, det_scores[a.name])
            self.assertLess(rel_err, 0.015)
            self.assertGreater(res["score_stds"][a.name], 0.0)

    def test_run_monte_carlo_stochastic_kwargs(self):
        orig_snapshot = copy.deepcopy(self.pool)
        names = [
            "ShadowPriceBidder",
            "AdaptiveRecoveryManager",
            "DynamicMaximizer",
            "PositionalArbitrageur",
            "FieldAwareAdaptor",
            "VampireMaximizer",
        ]
        random.seed(11)
        res = run_monte_carlo(
            self.pool,
            strategy_names=names,
            n=4,
            field_size=6,
            evolved=True,
            verbose=False,
            opponent_belief_sigma=0.18,
            stochastic_seasons=16,
        )
        self.assertEqual(self.pool, orig_snapshot)
        self.assertAlmostEqual(sum(r.win_share for r in res.values()), 1.0, places=6)
        for nm in names:
            self.assertGreater(res[nm].avg_score, 0.0)


class Track0OODAndLeakageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "player_pool.json") as f:
            cls.pool = json.load(f)

    def test_ood_blackboxes_held_out_and_valid_full_auction(self):
        # Strictly held out from STRATEGY_REGISTRY
        for ood_name in OOD_REGISTRY:
            self.assertNotIn(ood_name, STRATEGY_REGISTRY)

        random.seed(33)
        agents = [
            ZICBidder(name="OOD_ZIC"),
            StarsAndScrubsBarbell(name="OOD_Barbell"),
            LateSetHoarder(name="OOD_Hoarder"),
            FranchiseStacker(name="OOD_Stacker"),
            HumanAnchorJumpBidder(name="OOD_Anchor"),
            instantiate("ShadowPriceBidder", evolved=True),
        ]
        run_auction([p.copy() for p in self.pool], agents, verbose=False)

        for a in agents:
            self.assertGreaterEqual(len(a.roster), a.min_roster)
            self.assertLessEqual(len(a.roster), a.max_roster)
            self.assertGreaterEqual(a.purse, 0.0)
            self.assertGreater(a.season_score(), 0.0)

        # Verify LateSetHoarder deliberately passes non-bargain Sets 1-3 lots
        hoarder = LateSetHoarder(name="HoarderProbe")
        non_bargain = {
            "player_name": "TestMid",
            "role": "BAT",
            "projected_points": 75.0,
            "tier": 2,
            "base_price": 3.0,
            "auction_set": 2,
            "ipl_team": "MI",
        }
        self.assertEqual(hoarder.bid(non_bargain, {}, 1), 0.0)

        # Verify StarsAndScrubsBarbell bids base_price floor on scrubs after 3 stars
        barbell = StarsAndScrubsBarbell(name="BarbellProbe")
        for i in range(3):
            barbell.buy(
                {"player_name": f"Star{i}", "role": "BAT", "projected_points": 120.0, "tier": 1, "is_marquee": True, "ipl_team": "CSK"},
                28.0,
            )
        scrub = {
            "player_name": "Scrub1",
            "role": "BOWL",
            "projected_points": 45.0,
            "tier": 3,
            "base_price": 1.0,
            "is_marquee": False,
            "auction_set": 10,
            "ipl_team": "RCB",
        }
        self.assertAlmostEqual(barbell.bid(scrub, {}, 1), 1.0, places=6)

        # Verify sampler generates requested unique-named opponents
        sampled = sample_ood_opponents(8, random.Random(5))
        self.assertEqual(len(sampled), 8)
        self.assertEqual(len({a.name for a in sampled}), 8)

    def test_leakage_audit_metrics_and_probes(self):
        self.assertAlmostEqual(compute_nar(1.0 / 6.0, 6.0), 0.0, places=6)
        self.assertAlmostEqual(compute_nar(1.0, 6.0), 1.0, places=6)
        self.assertAlmostEqual(compute_robust_score(0.5, 0.2, 0.4), 0.30 * 0.5 + 0.45 * 0.2 + 0.25 * 0.2, places=6)

        factory = lambda: instantiate("ShadowPriceBidder", evolved=True)
        ood_res = evaluate_suite(
            factory,
            self.pool,
            mode="ood",
            n_auctions=3,
            field_range=(6, 8),
            belief_sigma=0.15,
            stochastic_seasons=16,
            seed=10,
        )
        self.assertEqual(ood_res["n_auctions"], 3)
        self.assertGreaterEqual(ood_res["pass_rate"], 0.0)
        self.assertLessEqual(ood_res["pass_rate"], 1.0)
        self.assertGreaterEqual(ood_res["suboptimal_t3_filler_rate"], 0.0)

        leak_res = run_feature_leakage_audit(
            self.pool,
            n_auctions=2,
            field_range=(6, 7),
            stochastic_seasons=8,
            seed=20,
        )
        self.assertIn("opp_wtp_heuristics", leak_res["groups"])
        self.assertIn("shadow_price", leak_res["groups"])

        exp_res = probe_exploitability(
            factory,
            self.pool,
            n_iters=1,
            pop_size=3,
            elite_k=2,
            eval_auctions=2,
            seed=30,
        )
        self.assertIn("target_nar_drop", exp_res)
        self.assertIn("adversarial_counter_win_rate", exp_res)


if __name__ == "__main__":
    unittest.main()
