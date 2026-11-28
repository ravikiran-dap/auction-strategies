"""
Track 1 & Track 2 tests:
  - Dynamic Remaining-Demand VORP in build_state() and MarketAnalyzer
  - Clean pass semantics (allow_zero_pass) & slot_reservation_delta hurdle
  - De-leakage (ablate_est_wtp=True) in extract_signals & extract_attention_obs
  - Two-Head Bid/Pass gate + legacy 1-head backward compatibility & <2.0 ms latency
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from engine.auction import build_state
from engine.features import (
    ATTN_GLOBAL_DIM,
    FEATURE_NAMES,
    MAX_OPPONENTS,
    OPP_FEATURE_DIM,
    extract_attention_obs,
    extract_signals,
)
from engine.market import MarketAnalyzer
from engine.pta_strategies import (
    ShadowPriceBidder,
    ShadowPriceBidderParams,
    register_pta_strategies,
)
from engine.rl_agent import (
    RLAttentionBidder,
    RLAttentionBidderParams,
    RLBidder,
    RLBidderParams,
    forward_attention_two_head_numpy,
    load_policy_weights,
)
from engine.strategies import Manager, StrategyParams, ValueInvestor, ValueInvestorParams

register_pta_strategies()

ROOT = Path(__file__).resolve().parent.parent


def _mk_player(
    name: str,
    role: str = "BAT",
    pts: float = 80.0,
    tier: int = 2,
    team: str = "MI",
    base: float = 2.0,
    vorp: float = 20.0,
) -> dict:
    return {
        "player_name": name,
        "role": role,
        "projected_points": pts,
        "std_dev": 20.0,
        "vorp": vorp,
        "tier": tier,
        "base_price": base,
        "matches": 14,
        "ipl_team": team,
        "auction_set": 1 if tier == 1 else 6,
    }


class _FixedWTPParams(StrategyParams):
    def get_bounds(self):
        return []


class _FixedWTPManager(Manager):
    def __init__(self, name: str, fixed_wtp: float, **kwargs):
        super().__init__(name=name, params=_FixedWTPParams(), **kwargs)
        self._fixed_wtp = fixed_wtp

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        return self._fixed_wtp


class Track1And2Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(ROOT / "player_pool.json") as f:
            cls.pool = json.load(f)

    def test_dynamic_vorp_shifts_when_role_dries_up(self):
        agents = [
            ValueInvestor(name=f"M{i}", params=ValueInvestorParams())
            for i in range(6)
        ]
        # Abundant WKs (16 WKs + 24 BATs + 20 BOWLs + 20 ARs): replacement level > 0
        wks_abundant = [
            _mk_player(f"WK_{i}", role="WK", pts=120.0 - i * 4.0, vorp=30.0)
            for i in range(16)
        ]
        bats = [
            _mk_player(f"BAT_{i}", role="BAT", pts=120.0 - i * 2.5, vorp=30.0)
            for i in range(24)
        ]
        bowls = [_mk_player(f"BOWL_{i}", role="BOWL", pts=95.0 - i * 2.0) for i in range(20)]
        ars = [_mk_player(f"AR_{i}", role="AR", pts=95.0 - i * 2.0) for i in range(20)]

        st_abundant = build_state(agents, wks_abundant + bats + bowls + ars, lot_idx=1, rnd=1)
        rep_wk_abundant = st_abundant["dynamic_rep_levels"]["WK"]
        vorp_wk0_abundant = st_abundant["dynamic_vorp_map"]["WK_0"]
        self.assertGreater(rep_wk_abundant, 0.0)

        # Now WK dries up: only 4 WKs remain while all 6 managers still need a mandatory WK
        wks_scarce = wks_abundant[:4]
        st_scarce = build_state(agents, wks_scarce + bats + bowls + ars, lot_idx=20, rnd=1)
        rep_wk_scarce = st_scarce["dynamic_rep_levels"]["WK"]
        vorp_wk0_scarce = st_scarce["dynamic_vorp_map"]["WK_0"]

        self.assertEqual(rep_wk_scarce, 0.0)
        self.assertGreater(vorp_wk0_scarce, vorp_wk0_abundant)

        # MarketAnalyzer uses dynamic VORP when state/dynamic_vorp is supplied,
        # and falls back cleanly to static player['vorp'] otherwise
        ma = MarketAnalyzer()
        wk0 = wks_scarce[0]
        static_fair = ma.vorp_fair_price(wk0, cr_per_vorp=0.3)
        dyn_fair = ma.vorp_fair_price(wk0, cr_per_vorp=0.3, state=st_scarce)
        self.assertAlmostEqual(static_fair, 0.5 + wk0["vorp"] * 0.3, places=6)
        self.assertAlmostEqual(dyn_fair, 0.5 + vorp_wk0_scarce * 0.3, places=6)
        self.assertGreater(dyn_fair, static_fair)

        ma.record_sale(wk0, price=dyn_fair * 1.5, buyer="M0", cr_per_vorp=0.3, state=st_scarce)
        self.assertAlmostEqual(ma._sales[-1].vorp, vorp_wk0_scarce, places=6)
        self.assertGreater(ma.buyer_pay_ratio("M0", tier=wk0["tier"]), 1.0)
        exp_dyn = ma.expected_clearing_price(wk0, cr_per_vorp=0.3, state=st_scarce)
        exp_static = ma.expected_clearing_price(wk0, cr_per_vorp=0.3)
        self.assertGreater(exp_dyn, exp_static)

    def test_allow_zero_pass_and_shadow_price_filler_discipline(self):
        self.assertTrue(ShadowPriceBidder(name="SPB", params=ShadowPriceBidderParams()).allow_zero_pass)
        self.assertTrue(RLBidder(name="RL", params=RLBidderParams()).allow_zero_pass)
        self.assertTrue(RLAttentionBidder(name="RLA", params=RLAttentionBidderParams()).allow_zero_pass)
        self.assertFalse(ValueInvestor(name="VI", params=ValueInvestorParams()).allow_zero_pass)

        # Fill 14 slots cheaply so mandatory == 0, slots == 2, and large cash_per_slot surplus
        filler_player = _mk_player("LowFiller", role="BAT", pts=38.0, tier=3, team="CSK", base=1.0, vorp=0.0)
        legacy_mgr = _FixedWTPManager(name="Legacy", fixed_wtp=0.4, allow_zero_pass=False)
        clean_mgr = _FixedWTPManager(name="Clean", fixed_wtp=0.4, allow_zero_pass=True)
        for mgr in (legacy_mgr, clean_mgr):
            for i in range(14):
                mgr.buy(_mk_player(f"R{i}", role=["BAT", "BOWL", "AR", "WK"][i % 4], pts=85.0), 3.0)

        state = build_state([legacy_mgr, clean_mgr], self.pool[:80] + [filler_player], lot_idx=50, rnd=1)
        self.assertEqual(legacy_mgr.mandatory, 0)
        self.assertGreater(legacy_mgr.cash_per_slot, legacy_mgr.total_purse / legacy_mgr.max_roster * 1.3)

        # Legacy forces 1.5x base_price; allow_zero_pass returns hard 0.0
        self.assertAlmostEqual(legacy_mgr.bid(filler_player, state, rnd=1), 1.5, places=6)
        self.assertEqual(clean_mgr.bid(filler_player, state, rnd=1), 0.0)

        # ShadowPriceBidder passes on early Round 1 sub-opportunity-cost T3 filler
        spb = ShadowPriceBidder(name="SPB", params=ShadowPriceBidderParams())
        for i, role in enumerate(("BAT", "BOWL", "AR", "WK")):
            spb.buy(_mk_player(f"Init_{i}", role=role, pts=95.0, tier=1, team="MI"), 6.0)
        opps = [ValueInvestor(name=f"O{k}", params=ValueInvestorParams()) for k in range(5)]
        full_state = build_state([spb] + opps, self.pool + [filler_player], lot_idx=15, rnd=1)
        sig = extract_signals(spb, filler_player, full_state, spb._market, compute_completion=False)
        self.assertGreater(sig.slot_reservation_delta, 0.0)
        self.assertEqual(spb.bid(filler_player, full_state, rnd=1), 0.0)

    def test_ablate_est_wtp_zeroes_only_heuristic_columns(self):
        spb = RLAttentionBidder(name="RLA", params=RLAttentionBidderParams())
        spb.buy(self.pool[0], 8.0)
        opps = [ValueInvestor(name=f"Opp{i}", params=ValueInvestorParams()) for i in range(5)]
        for i, o in enumerate(opps):
            o.buy(self.pool[5 + i], 5.0)
            spb._market.record_sale(self.pool[5 + i], price=8.0 + i, buyer=o.name, cr_per_vorp=0.3)

        state = build_state([spb] + opps, self.pool[20:], lot_idx=12, rnd=1)
        player = self.pool[20]

        gv_full, om_full, mk_full = extract_attention_obs(spb, player, state, spb._market, ablate_est_wtp=False)
        gv_abl, om_abl, mk_abl = extract_attention_obs(spb, player, state, spb._market, ablate_est_wtp=True)

        self.assertTrue(np.array_equal(mk_full, mk_abl))
        self.assertGreater(float(np.abs(om_full[:, 8]).sum()), 0.0)
        self.assertTrue(np.all(om_abl[:, 8] == 0.0))
        # Empirical buyer_pay_ratio (col 5), role_need (col 6), team_syn (col 7), score_diff (col 9) intact
        for col in (0, 1, 2, 3, 4, 5, 6, 7, 9):
            self.assertTrue(np.allclose(om_full[:, col], om_abl[:, col]))

        zeroed_names = (
            "max_opp_wtp_norm",
            "second_opp_wtp_norm",
            "max_opp_vs_my_cps",
            "contender_frac",
            "strong_contender_frac",
        )
        for nm in zeroed_names:
            idx = FEATURE_NAMES.index(nm)
            self.assertEqual(gv_abl[idx], 0.0, msg=f"{nm} should be 0 when ablated")

        kept_names = ("role_needy_opp_frac", "cvc_synergy_opp_frac", "my_cps_vs_field_avg", "table_mandatory_demand_ratio")
        for nm in kept_names:
            idx = FEATURE_NAMES.index(nm)
            self.assertAlmostEqual(float(gv_full[idx]), float(gv_abl[idx]), places=5)

    def test_two_head_parity_legacy_compat_and_latency(self):
        import torch
        from engine.rl_league_train import AttentionActorCritic, export_attn_policy_npz

        torch.manual_seed(7)
        model = AttentionActorCritic()
        model.eval()
        g_mean = np.zeros(ATTN_GLOBAL_DIM, dtype=np.float32)
        g_std = np.ones(ATTN_GLOBAL_DIM, dtype=np.float32)
        o_mean = np.zeros(OPP_FEATURE_DIM, dtype=np.float32)
        o_std = np.ones(OPP_FEATURE_DIM, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            npz_path = Path(tmp) / "two_head.npz"
            export_attn_policy_npz(model, g_mean, g_std, o_mean, o_std, npz_path, ablate_est_wtp=True)
            weights = load_policy_weights(npz_path)
            self.assertIsNotNone(weights)
            self.assertIn("bid_head_w", weights)
            self.assertEqual(float(weights["ablate_est_wtp"].item()), 1.0)

            gv = np.random.randn(ATTN_GLOBAL_DIM).astype(np.float32)
            om = np.random.randn(MAX_OPPONENTS, OPP_FEATURE_DIM).astype(np.float32)
            mk = np.array([1, 1, 1, 0, 0, 0, 0, 0, 0], dtype=np.float32)
            np_logit, np_mu = forward_attention_two_head_numpy(gv, om, mk, weights)
            with torch.no_grad():
                t_logit, t_mu = model.actor_heads(
                    torch.from_numpy(gv).unsqueeze(0),
                    torch.from_numpy(om).unsqueeze(0),
                    torch.from_numpy(mk).unsqueeze(0),
                )
            self.assertAlmostEqual(np_logit, float(t_logit.item()), places=5)
            self.assertAlmostEqual(np_mu, float(t_mu.item()), places=5)

            # Force pass gate (< 0) -> 0.0 hard pass; force bid gate (> 0) -> >= base_price
            with torch.no_grad():
                model.bid_head.weight.zero_()
                model.bid_head.bias.fill_(-5.0)
            pass_npz = Path(tmp) / "force_pass.npz"
            export_attn_policy_npz(model, g_mean, g_std, o_mean, o_std, pass_npz, ablate_est_wtp=True)
            agent_pass = RLAttentionBidder(name="P", params=RLAttentionBidderParams(), policy_path=pass_npz)
            opps = [ValueInvestor(name=f"O{i}", params=ValueInvestorParams()) for i in range(5)]
            state = build_state([agent_pass] + opps, self.pool, lot_idx=1, rnd=1)
            self.assertEqual(agent_pass.bid(self.pool[0], state, rnd=1), 0.0)

            with torch.no_grad():
                model.bid_head.bias.fill_(5.0)
                model.wtp_head.weight.zero_()
                model.wtp_head.bias.fill_(-5.0)  # small positive WTP -> floored at base_price
            bid_npz = Path(tmp) / "force_bid.npz"
            export_attn_policy_npz(model, g_mean, g_std, o_mean, o_std, bid_npz, ablate_est_wtp=True)
            agent_bid = RLAttentionBidder(name="B", params=RLAttentionBidderParams(), policy_path=bid_npz)
            lot = next(p for p in self.pool if p.get("base_price", 0.5) >= 2.0)
            val = agent_bid.bid(lot, state, rnd=1)
            self.assertGreaterEqual(val, lot["base_price"])

            # Measure pure-NumPy runtime latency in a clean process without torch loaded
            bench_code = (
                "import json, sys, time; "
                "from engine.auction import build_state; "
                "from engine.pta_strategies import register_pta_strategies; "
                "from engine.rl_agent import RLAttentionBidder, RLAttentionBidderParams; "
                "from engine.strategies import ValueInvestor, ValueInvestorParams; "
                "register_pta_strategies(); "
                "assert 'torch' not in sys.modules; "
                "pool = json.load(open('player_pool.json')); "
                f"a = RLAttentionBidder(name='B', params=RLAttentionBidderParams(), policy_path=r'{str(bid_npz)}'); "
                "opps = [ValueInvestor(name=f'O{i}', params=ValueInvestorParams()) for i in range(5)]; "
                "st = build_state([a] + opps, pool, lot_idx=1, rnd=1); "
                "lot = next(p for p in pool if p.get('base_price', 0.5) >= 2.0); "
                "a.bid(lot, st, 1); "
                "t0 = time.perf_counter(); "
                "[a.bid(lot, st, 1) for _ in range(150)]; "
                "print((time.perf_counter() - t0) / 150.0 * 1000.0)"
            )
            res = subprocess.run(
                [sys.executable, "-c", bench_code],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                check=True,
            )
            elapsed_ms = float(res.stdout.strip().splitlines()[-1])
            self.assertLess(elapsed_ms, 2.0)

        # Legacy 1-head baseline checkpoint still runs cleanly
        v2_base = ROOT / "models" / "rl_attn_v2_baseline.npz"
        if v2_base.exists():
            legacy_agent = RLAttentionBidder(name="V2Base", params=RLAttentionBidderParams(), policy_path=v2_base)
            opps = [ValueInvestor(name=f"O{i}", params=ValueInvestorParams()) for i in range(5)]
            state = build_state([legacy_agent] + opps, self.pool, lot_idx=1, rnd=1)
            self.assertGreaterEqual(legacy_agent.bid(self.pool[0], state, rnd=1), 0.0)


if __name__ == "__main__":
    unittest.main()
