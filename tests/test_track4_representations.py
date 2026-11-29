"""
Track 4 & Track 5 unit tests:
  - PyTorch vs pure-NumPy forward-pass parity (max_abs_diff < 1e-5) for Options A, B, and C
  - Zero-torch pure-NumPy CPU latency < 2.0 ms/lot for Options A, B, and C
  - Full auction completion with 0 illegal squads for all 3 entity bidders
  - MarketAnalyzer.recent_events Last-12 Sales Tape recording
  - Valid non-empty autoresearch/ledger.tsv (once AutoResearch campaign runs)
"""

from __future__ import annotations

import csv
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from autoresearch.candidate_train import (
    OptionAActorCritic,
    OptionBActorCritic,
    OptionCActorCritic,
    empty_obs_for_arch,
    export_policy_npz,
    normalize_obs_batch,
)
from engine.auction import build_state, run_auction
from engine.entity_agent import (
    CleanSignalsBidder,
    CleanSignalsBidderParams,
    EntityTransformerBidder,
    EntityTransformerBidderParams,
    HybridEntityBidder,
    HybridEntityBidderParams,
    register_entity_strategies,
)
from engine.features import MAX_OPPONENTS, OPP_FEATURE_DIM
from engine.market import MarketAnalyzer
from engine.pta_strategies import register_pta_strategies
from engine.representations import (
    ENTITY_LOT_DIM,
    ENTITY_OPP_DIM,
    ENTITY_POOL_DIM,
    ENTITY_ROSTER_DIM,
    ENTITY_TAPE_DIM,
    OPTION_A_GLOBAL_DIM,
    POOL_TOKEN_COUNT,
    POOL_TOKEN_DIM,
    ROSTER_TOKEN_COUNT,
    TAPE_TOKEN_COUNT,
    TAPE_TOKEN_DIM,
    extract_option_a_obs,
    extract_option_b_obs,
    extract_option_c_obs,
    forward_option_a_numpy,
    forward_option_b_numpy,
    forward_option_c_numpy,
)
from engine.rl_agent import load_policy_weights
from engine.strategies import ValueInvestor, ValueInvestorParams, instantiate

register_pta_strategies()
register_entity_strategies()


def _unit_stats(arch: str) -> dict[str, np.ndarray]:
    if arch == "option_a":
        return {
            "g_mean": np.zeros(OPTION_A_GLOBAL_DIM, dtype=np.float32),
            "g_std": np.ones(OPTION_A_GLOBAL_DIM, dtype=np.float32),
            "o_mean": np.zeros(OPP_FEATURE_DIM, dtype=np.float32),
            "o_std": np.ones(OPP_FEATURE_DIM, dtype=np.float32),
        }
    if arch == "option_b":
        return {
            "g_mean": np.zeros(OPTION_A_GLOBAL_DIM, dtype=np.float32),
            "g_std": np.ones(OPTION_A_GLOBAL_DIM, dtype=np.float32),
            "p_mean": np.zeros(POOL_TOKEN_DIM, dtype=np.float32),
            "p_std": np.ones(POOL_TOKEN_DIM, dtype=np.float32),
            "o_mean": np.zeros(OPP_FEATURE_DIM, dtype=np.float32),
            "o_std": np.ones(OPP_FEATURE_DIM, dtype=np.float32),
            "t_mean": np.zeros(TAPE_TOKEN_DIM, dtype=np.float32),
            "t_std": np.ones(TAPE_TOKEN_DIM, dtype=np.float32),
        }
    return {
        "lot_mean": np.zeros(ENTITY_LOT_DIM, dtype=np.float32),
        "lot_std": np.ones(ENTITY_LOT_DIM, dtype=np.float32),
        "r_mean": np.zeros(ENTITY_ROSTER_DIM, dtype=np.float32),
        "r_std": np.ones(ENTITY_ROSTER_DIM, dtype=np.float32),
        "p_mean": np.zeros(ENTITY_POOL_DIM, dtype=np.float32),
        "p_std": np.ones(ENTITY_POOL_DIM, dtype=np.float32),
        "o_mean": np.zeros(ENTITY_OPP_DIM, dtype=np.float32),
        "o_std": np.ones(ENTITY_OPP_DIM, dtype=np.float32),
        "t_mean": np.zeros(ENTITY_TAPE_DIM, dtype=np.float32),
        "t_std": np.ones(ENTITY_TAPE_DIM, dtype=np.float32),
    }


def _random_stats(arch: str, rng: np.random.Generator) -> dict[str, np.ndarray]:
    st = _unit_stats(arch)
    for k in list(st.keys()):
        if k.endswith("_mean"):
            st[k] = rng.normal(0.0, 0.5, size=st[k].shape).astype(np.float32)
        else:
            st[k] = (np.abs(rng.normal(0.0, 0.5, size=st[k].shape)) + 0.3).astype(np.float32)
    return st


class Track4RepresentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "player_pool.json") as f:
            cls.pool = json.load(f)

    def test_market_recent_events_records_sales_and_unsolds(self):
        ma = MarketAnalyzer()
        for i in range(14):
            p = self.pool[i]
            if i % 4 == 0:
                ma.record_unsold(p)
            else:
                ma.record_sale(p, price=4.5 + i * 0.2, buyer=f"Opp_{i % 3}", cr_per_vorp=0.3)
        self.assertEqual(len(ma.recent_events), 12)
        self.assertTrue(all("sold" in ev and "hammer_to_dyn_vorp" in ev for ev in ma.recent_events))

    def test_pytorch_numpy_parity_all_options(self):
        rng = np.random.default_rng(123)
        torch.manual_seed(123)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # Option A
            stats_a = _random_stats("option_a", rng)
            mod_a = OptionAActorCritic().eval()
            npz_a = tmp_dir / "opt_a.npz"
            export_policy_npz("option_a", mod_a, stats_a, npz_a)
            w_a = load_policy_weights(npz_a)
            self.assertIsNotNone(w_a)
            for n_opp in (0, 4, MAX_OPPONENTS):
                obs = {
                    "global_vec": rng.normal(size=(OPTION_A_GLOBAL_DIM,)).astype(np.float32),
                    "opp_mat": rng.normal(size=(MAX_OPPONENTS, OPP_FEATURE_DIM)).astype(np.float32),
                    "opp_mask": np.array([1.0 if i < n_opp else 0.0 for i in range(MAX_OPPONENTS)], dtype=np.float32),
                }
                np_l, np_m = forward_option_a_numpy(obs["global_vec"], obs["opp_mat"], obs["opp_mask"], w_a)
                normed = normalize_obs_batch("option_a", obs, stats_a)
                with torch.no_grad():
                    t_l, t_m = mod_a.actor_heads({k: torch.from_numpy(v).unsqueeze(0) for k, v in normed.items()})
                self.assertLess(abs(np_l - float(t_l.item())), 1e-5)
                self.assertLess(abs(np_m - float(t_m.item())), 1e-5)

            # Option B
            stats_b = _random_stats("option_b", rng)
            mod_b = OptionBActorCritic(tape_temp=0.85).eval()
            npz_b = tmp_dir / "opt_b.npz"
            export_policy_npz("option_b", mod_b, stats_b, npz_b)
            w_b = load_policy_weights(npz_b)
            self.assertIsNotNone(w_b)
            for n_active in (0, 5, 9):
                obs = {
                    "global_vec": rng.normal(size=(OPTION_A_GLOBAL_DIM,)).astype(np.float32),
                    "pool_mat": rng.normal(size=(POOL_TOKEN_COUNT, POOL_TOKEN_DIM)).astype(np.float32),
                    "pool_mask": np.array([1.0 if i < n_active else 0.0 for i in range(POOL_TOKEN_COUNT)], dtype=np.float32),
                    "opp_mat": rng.normal(size=(MAX_OPPONENTS, OPP_FEATURE_DIM)).astype(np.float32),
                    "opp_mask": np.array([1.0 if i < min(n_active, MAX_OPPONENTS) else 0.0 for i in range(MAX_OPPONENTS)], dtype=np.float32),
                    "tape_mat": rng.normal(size=(TAPE_TOKEN_COUNT, TAPE_TOKEN_DIM)).astype(np.float32),
                    "tape_mask": np.array([1.0 if i < min(n_active, TAPE_TOKEN_COUNT) else 0.0 for i in range(TAPE_TOKEN_COUNT)], dtype=np.float32),
                }
                np_l, np_m = forward_option_b_numpy(obs, w_b)
                normed = normalize_obs_batch("option_b", obs, stats_b)
                with torch.no_grad():
                    t_l, t_m = mod_b.actor_heads({k: torch.from_numpy(v).unsqueeze(0) for k, v in normed.items()})
                self.assertLess(abs(np_l - float(t_l.item())), 1e-5)
                self.assertLess(abs(np_m - float(t_m.item())), 1e-5)

            # Option C
            stats_c = _random_stats("option_c", rng)
            mod_c = OptionCActorCritic().eval()
            npz_c = tmp_dir / "opt_c.npz"
            export_policy_npz("option_c", mod_c, stats_c, npz_c)
            w_c = load_policy_weights(npz_c)
            self.assertIsNotNone(w_c)
            for n_active in (0, 6, 9):
                obs = {
                    "lot_vec": rng.normal(size=(ENTITY_LOT_DIM,)).astype(np.float32),
                    "roster_mat": rng.normal(size=(ROSTER_TOKEN_COUNT, ENTITY_ROSTER_DIM)).astype(np.float32),
                    "roster_mask": np.array([1.0 if i < n_active else 0.0 for i in range(ROSTER_TOKEN_COUNT)], dtype=np.float32),
                    "pool_mat": rng.normal(size=(POOL_TOKEN_COUNT, ENTITY_POOL_DIM)).astype(np.float32),
                    "pool_mask": np.array([1.0 if i < max(1, n_active) else 0.0 for i in range(POOL_TOKEN_COUNT)], dtype=np.float32),
                    "opp_mat": rng.normal(size=(MAX_OPPONENTS, ENTITY_OPP_DIM)).astype(np.float32),
                    "opp_mask": np.array([1.0 if i < n_active else 0.0 for i in range(MAX_OPPONENTS)], dtype=np.float32),
                    "tape_mat": rng.normal(size=(TAPE_TOKEN_COUNT, ENTITY_TAPE_DIM)).astype(np.float32),
                    "tape_mask": np.array([1.0 if i < n_active else 0.0 for i in range(TAPE_TOKEN_COUNT)], dtype=np.float32),
                }
                np_l, np_m = forward_option_c_numpy(obs, w_c)
                normed = normalize_obs_batch("option_c", obs, stats_c)
                with torch.no_grad():
                    t_l, t_m = mod_c.actor_heads({k: torch.from_numpy(v).unsqueeze(0) for k, v in normed.items()})
                self.assertLess(abs(np_l - float(t_l.item())), 1e-5)
                self.assertLess(abs(np_m - float(t_m.item())), 1e-5)

    def test_pure_numpy_latency_and_full_auction_no_illegal_squads(self):
        torch.manual_seed(99)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            configs = [
                ("option_a", OptionAActorCritic(), CleanSignalsBidder, CleanSignalsBidderParams, tmp_dir / "a.npz"),
                ("option_b", OptionBActorCritic(), HybridEntityBidder, HybridEntityBidderParams, tmp_dir / "b.npz"),
                ("option_c", OptionCActorCritic(), EntityTransformerBidder, EntityTransformerBidderParams, tmp_dir / "c.npz"),
            ]
            for arch, model, cls, p_cls, npz_p in configs:
                export_policy_npz(arch, model.eval(), _unit_stats(arch), npz_p)

                # 1. Pure-NumPy CPU latency check (< 2.0 ms/lot, zero torch loaded)
                bench = (
                    "import json, sys, time; "
                    "from engine.auction import build_state; "
                    "from engine.entity_agent import register_entity_strategies, "
                    f"{cls.__name__}, {p_cls.__name__}; "
                    "from engine.pta_strategies import register_pta_strategies; "
                    "from engine.strategies import ValueInvestor, ValueInvestorParams; "
                    "register_pta_strategies(); register_entity_strategies(); "
                    "assert 'torch' not in sys.modules; "
                    "pool = json.load(open('player_pool.json')); "
                    f"a = {cls.__name__}(name='Cand', params={p_cls.__name__}(), policy_path=r'{str(npz_p)}'); "
                    "[a.buy(pool[i], 2.0) for i in range(6)]; "
                    "[a._market.record_sale(pool[i], 3.0, f'O{i%5}', 0.3) for i in range(10)]; "
                    "opps = [ValueInvestor(name=f'O{i}', params=ValueInvestorParams()) for i in range(6)]; "
                    "st = build_state([a] + opps, pool[10:], lot_idx=11, rnd=1); "
                    "lot = pool[12]; "
                    "a.bid(lot, st, 1); "
                    "t0 = time.perf_counter(); "
                    "[a.bid(lot, st, 1) for _ in range(150)]; "
                    "print((time.perf_counter() - t0) / 150.0 * 1000.0)"
                )
                res = subprocess.run(
                    [sys.executable, "-c", bench],
                    cwd=str(ROOT),
                    capture_output=True,
                    text=True,
                    check=True,
                )
                ms = float(res.stdout.strip().splitlines()[-1])
                self.assertLess(ms, 2.0, msg=f"{arch} latency {ms:.3f} ms >= 2.0 ms")

                # 2. Full auction completion with 0 illegal squads
                random.seed(42)
                cand = cls(name="Cand", params=p_cls(), policy_path=npz_p)
                opps = [
                    instantiate(nm, evolved=True)
                    for nm in (
                        "AdaptiveRecoveryManager",
                        "ShadowPriceBidder",
                        "DynamicMaximizer",
                        "PositionalArbitrageur",
                        "FieldAwareAdaptor",
                    )
                ]
                run_auction([p.copy() for p in self.pool], [cand] + opps, verbose=False)
                for ag in [cand] + opps:
                    self.assertGreaterEqual(len(ag.roster), ag.min_roster)
                    self.assertLessEqual(len(ag.roster), ag.max_roster)
                    self.assertGreaterEqual(ag.purse, -1e-6)

    def test_autoresearch_ledger_valid_when_present(self):
        ledger_p = ROOT / "autoresearch" / "ledger.tsv"
        self.assertTrue(ledger_p.exists(), msg="autoresearch/ledger.tsv must exist")
        with open(ledger_p, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f, delimiter="\t"))
        self.assertGreaterEqual(len(rows), 6, msg="Expected at least 6 AutoResearch experiments")
        for r in rows:
            self.assertIn("exp_id", r)
            self.assertIn("composite_score", r)
            float(r["composite_score"])


if __name__ == "__main__":
    unittest.main()
