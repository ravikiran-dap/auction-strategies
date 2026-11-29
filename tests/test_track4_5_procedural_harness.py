"""
Unit tests for Track 4 procedural opponent generator and Track 5 AutoResearch harness.
"""

from __future__ import annotations

import ast
import copy
import json
import random
import subprocess
import sys
import unittest
from pathlib import Path

from benchmarks.eval_autoresearch import (
    compare_candidates,
    evaluate_candidate,
)
from engine.auction import build_state, run_auction
from engine.procedural_opponents import (
    ProceduralUtilityBidder,
    ProceduralUtilityParams,
    sample_procedural_opponents,
)
from engine.pta_strategies import register_pta_strategies
from engine.strategies import STRATEGY_REGISTRY, instantiate

register_pta_strategies()

ROOT = Path(__file__).resolve().parent.parent


class ProceduralOpponentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "player_pool.json") as f:
            cls.pool = json.load(f)

    def test_zero_ood_blackbox_imports_in_engine(self):
        engine_dir = ROOT / "engine"
        for py_file in sorted(engine_dir.rglob("*.py")):
            src = py_file.read_text(encoding="utf-8")
            self.assertNotIn(
                "ood_blackboxes",
                src,
                f"Train/test firewall violation: 'ood_blackboxes' referenced in {py_file}",
            )
            tree = ast.parse(src, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        self.assertFalse(
                            alias.name.startswith("benchmarks"),
                            f"engine/ must not import benchmarks in {py_file}: {alias.name}",
                        )
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    self.assertFalse(
                        mod.startswith("benchmarks"),
                        f"engine/ must not import from benchmarks in {py_file}: {mod}",
                    )

    def test_procedural_opponents_complete_20_random_latent_draws_legally(self):
        orig_pool = copy.deepcopy(self.pool)
        rng = random.Random(2026)

        # Sample 20 continuous procedural opponents (plus corner extremes) across 4 auctions
        sampled = sample_procedural_opponents(rng, 20, pool=self.pool, belief_sigma=0.18)
        self.assertEqual(len(sampled), 20)
        self.assertEqual(self.pool, orig_pool)

        # Verify sampled latent parameters fall within declared bounds
        for ag in sampled:
            self.assertIsInstance(ag, ProceduralUtilityBidder)
            self.assertTrue(ag.allow_zero_pass)
            self.assertNotIn("ProceduralUtilityBidder", STRATEGY_REGISTRY)
            p = ag.params
            self.assertGreaterEqual(p.early_set_appetite, 0.25)
            self.assertLessEqual(p.early_set_appetite, 2.20)
            self.assertGreaterEqual(p.star_convexity, 0.80)
            self.assertLessEqual(p.star_convexity, 2.60)
            self.assertGreaterEqual(p.team_stack_weight, 0.00)
            self.assertLessEqual(p.team_stack_weight, 0.45)
            self.assertGreaterEqual(p.pace_aggressiveness, 0.65)
            self.assertLessEqual(p.pace_aggressiveness, 1.55)
            self.assertGreaterEqual(p.pass_hurdle_quantile, 0.00)
            self.assertLessEqual(p.pass_hurdle_quantile, 0.65)
            self.assertGreaterEqual(p.bid_jitter_sigma, 0.03)
            self.assertLessEqual(p.bid_jitter_sigma, 0.28)
            self.assertGreaterEqual(len(p.preferred_teams), 2)
            self.assertLessEqual(len(p.preferred_teams), 3)

        # Run 4 auctions of 5 procedural opponents + 1 standard strategy = 6 teams each
        for batch_idx in range(4):
            batch_opps = sampled[batch_idx * 5 : (batch_idx + 1) * 5]
            anchor = instantiate("DynamicMaximizer", evolved=True)
            agents = [anchor] + batch_opps
            random.seed(100 + batch_idx)
            run_auction([p.copy() for p in self.pool], agents, verbose=False)
            for a in agents:
                self.assertGreaterEqual(len(a.roster), a.min_roster, f"{a.name} below min_roster")
                self.assertLessEqual(len(a.roster), a.max_roster, f"{a.name} above max_roster")
                self.assertGreaterEqual(a.purse, -1e-6, f"{a.name} negative purse")

        # Also test explicit extreme corners (passive hoarder + strict hurdle vs aggressive star chaser)
        corners = [
            ProceduralUtilityBidder(
                name="Corner_PassiveHoarder",
                params=ProceduralUtilityParams(
                    early_set_appetite=0.25,
                    star_convexity=0.80,
                    team_stack_weight=0.0,
                    pace_aggressiveness=0.65,
                    pass_hurdle_quantile=0.65,
                    bid_jitter_sigma=0.03,
                    seed=1,
                ),
            ),
            ProceduralUtilityBidder(
                name="Corner_StarChaser",
                params=ProceduralUtilityParams(
                    early_set_appetite=2.20,
                    star_convexity=2.60,
                    team_stack_weight=0.45,
                    pace_aggressiveness=1.55,
                    pass_hurdle_quantile=0.0,
                    bid_jitter_sigma=0.28,
                    seed=2,
                ),
            ),
        ] + sample_procedural_opponents(random.Random(99), 4, pool=None)
        random.seed(555)
        run_auction([p.copy() for p in self.pool], corners, verbose=False)
        for a in corners:
            self.assertGreaterEqual(len(a.roster), a.min_roster)
            self.assertLessEqual(len(a.roster), a.max_roster)
            self.assertGreaterEqual(a.purse, -1e-6)

    def test_optional_slot_pass_hurdle_returns_zero(self):
        agent = ProceduralUtilityBidder(
            name="HurdleTest",
            params=ProceduralUtilityParams(pass_hurdle_quantile=0.60, seed=7),
        )
        # Fill min_roster=13 players so mandatory == 0 and optional slots remain
        for p in self.pool[:13]:
            agent.buy(p, 2.0)
        self.assertEqual(agent.mandatory, 0)
        self.assertGreater(agent.slots, 0)

        remaining = self.pool[13:]
        state = build_state([agent], remaining, lot_idx=40, rnd=1)
        worst_bat = state["pool_by_role"]["BAT"][-1]
        self.assertEqual(agent.bid(worst_bat, state, rnd=1), 0.0)


class AutoResearchHarnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "player_pool.json") as f:
            cls.pool = json.load(f)

    def test_eval_autoresearch_deterministic_paired_seeds_and_comparison(self):
        r1 = evaluate_candidate(
            "ShadowPriceBidder",
            self.pool,
            mode="fast",
            n_auctions=3,
            stochastic_seasons=8,
            seed=12345,
            latency_lots=50,
        )
        r2 = evaluate_candidate(
            ("ShadowPriceBidder", lambda: instantiate("ShadowPriceBidder", evolved=True)),
            self.pool,
            mode="fast",
            n_auctions=3,
            stochastic_seasons=8,
            seed=12345,
            latency_lots=50,
        )

        for key in (
            "NAR_OOD",
            "NAR_ID_Mixed",
            "NAR_Elite",
            "CompositeRobustScore",
            "score_se",
            "GR_OOD",
            "budget_utilization_ood",
            "suboptimal_t3_filler_rate",
            "illegal_roster_count",
            "passes_gates",
            "per_auction_scores",
        ):
            self.assertEqual(r1[key], r2[key], f"Determinism mismatch on {key}")

        self.assertEqual(len(r1["per_auction_scores"]), 3)
        self.assertEqual(r1["illegal_roster_count"], 0)
        self.assertLess(r1["latency_ms_mean"], 2.0)

        # Verify eval_autoresearch never imports torch in a fresh interpreter
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; from benchmarks.eval_autoresearch import evaluate_candidate; "
                    "res = evaluate_candidate('ShadowPriceBidder', mode='fast', n_auctions=1, "
                    "stochastic_seasons=2, seed=12345, latency_lots=10); "
                    "assert 'torch' not in sys.modules, 'torch unexpectedly imported'; "
                    "assert res['illegal_roster_count'] == 0"
                ),
            ],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(proc.returncode, 0)

        r_arm = evaluate_candidate(
            "AdaptiveRecoveryManager",
            self.pool,
            mode="fast",
            n_auctions=3,
            stochastic_seasons=8,
            seed=12345,
            latency_lots=50,
        )
        cmp_res = compare_candidates(r_arm, r1)
        self.assertTrue(cmp_res["paired"])
        self.assertAlmostEqual(
            cmp_res["delta_score"],
            r_arm["CompositeRobustScore"] - r1["CompositeRobustScore"],
            places=5,
        )
        self.assertGreaterEqual(cmp_res["delta_se"], 0.0)


if __name__ == "__main__":
    unittest.main()
