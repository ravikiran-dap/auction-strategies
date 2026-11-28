"""
benchmarks/ood_blackboxes.py
============================
Track 0 — Strictly held-out Out-Of-Distribution (OOD) opponent blackboxes.

These 5 bidder paradigms are deliberately absent from ``engine/strategies.py``
and MUST NEVER be imported during RL/CMA-ES training:
  1. ``ZICBidder``: Zero-Intelligence Budget-Constrained random bidder
  2. ``StarsAndScrubsBarbell``: spends ~75-80% of purse on 3-4 marquee/T1 stars,
     then bids strictly ``base_price`` floor
  3. ``LateSetHoarder``: deliberately passes Sets 1-3 unless extreme bargain,
     hoarding cash to dominate Sets 4-10
  4. ``FranchiseStacker``: picks 3 target IPL franchises at auction start and
     bids heavy C/VC stacking premiums on them
  5. ``HumanAnchorJumpBidder``: noisy human valuation + sticky psychological jump
     anchors at ₹2, ₹5, ₹8, ₹12, ₹16, ₹20 Cr
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

from engine.strategies import Manager, StrategyParams

IPL_FRANCHISES: tuple[str, ...] = (
    "CSK", "MI", "RCB", "KKR", "SRH", "RR", "DC", "PBKS", "GT", "LSG",
)
PSYCH_ANCHORS: tuple[float, ...] = (2.0, 5.0, 8.0, 12.0, 16.0, 20.0)


class _OODBaseManager(Manager):
    """Shared base for held-out OOD bidders without Manager's 1.5x floor override."""

    def bid(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots <= 0:
            return 0.0
        wtp = float(self.willingness_to_pay(player, state, rnd))
        wtp = self._apply_team_premium(wtp, player)
        return max(0.0, min(wtp, self.max_bid))


# ── 1. Zero-Intelligence Budget-Constrained (ZIC) ────────────────────────────
@dataclass
class ZICBidderParams(StrategyParams):
    pass_prob: float = 0.25
    cap_mult: float = 2.8
    seed: int | None = None
    new_team_premium: float = 1.0

    def get_bounds(self):
        return [(0.0, 0.6), (1.2, 4.5)]


@dataclass
class ZICBidder(_OODBaseManager):
    """Zero-Intelligence Budget-Constrained random bidder (Gode & Sunder style)."""

    params: ZICBidderParams = field(default_factory=ZICBidderParams)
    _rng: random.Random = field(init=False, repr=False)

    def reset(self):
        super().reset()
        self._rng = random.Random(self.params.seed)

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots == 0:
            return 0.0
        base = float(player.get("base_price", 1.0))
        if self.max_bid < base:
            return 0.0
        if rnd == 1 and self.mandatory < self.slots and self._rng.random() < self.params.pass_prob:
            return 0.0
        if rnd > 1 and self.mandatory > 0:
            hi = min(self.max_bid, max(base, self.cash_per_slot * 1.6))
            return self._rng.uniform(base, hi)
        hi = min(self.max_bid, max(base, self.cash_per_slot * self.params.cap_mult))
        return self._rng.uniform(0.0, hi)


# ── 2. Stars-and-Scrubs Barbell ──────────────────────────────────────────────
@dataclass
class StarsAndScrubsBarbellParams(StrategyParams):
    star_budget_frac: float = 0.78
    target_stars: int = 3
    star_aggression: float = 1.45
    new_team_premium: float = 1.0

    def get_bounds(self):
        return [(0.65, 0.85), (2, 5), (1.1, 2.0)]


@dataclass
class StarsAndScrubsBarbell(_OODBaseManager):
    """Spends ~75-80% of purse aggressively on 3-4 T1/marquee stars, then base_price only."""

    params: StarsAndScrubsBarbellParams = field(default_factory=StarsAndScrubsBarbellParams)

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots == 0:
            return 0.0
        p = self.params
        base = float(player.get("base_price", 1.0))
        if self.max_bid < base:
            return 0.0

        star_entries = [
            e for e in self.roster
            if e["player"].get("tier", 3) == 1
            or e["player"].get("is_marquee", False)
            or e["price"] >= 10.0
        ]
        stars_bought = len(star_entries)
        spent_stars = sum(e["price"] for e in star_entries)

        is_star = player.get("tier", 3) == 1 or bool(player.get("is_marquee", False))
        if stars_bought < p.target_stars and is_star and rnd == 1:
            star_budget = self.total_purse * p.star_budget_frac
            rem_star_cash = max(0.0, star_budget - spent_stars)
            slots_for_stars = max(1, p.target_stars - stars_bought)
            per_star = rem_star_cash / slots_for_stars
            pts = float(player.get("projected_points", 80.0))
            qual = max(0.75, min(1.35, pts / 115.0))
            return min(self.max_bid, max(base, per_star * p.star_aggression * qual))

        # Scrubs mode: bid strictly base_price floor when affordable
        if base <= 1.5 or stars_bought >= p.target_stars or (rnd > 1 and self.mandatory > 0):
            if stars_bought < p.target_stars and base > 2.0 and rnd == 1:
                return 0.0
            if base <= self.cash_per_slot * 1.25 or (rnd > 1 and self.mandatory > 0):
                return min(self.max_bid, base)
        return 0.0


# ── 3. Late-Set Hoarder ──────────────────────────────────────────────────────
@dataclass
class LateSetHoarderParams(StrategyParams):
    hoard_until_set: int = 3
    bargain_pts: float = 108.0
    bargain_mult: float = 1.15
    late_exp: float = 1.55
    new_team_premium: float = 1.0

    def get_bounds(self):
        return [(2, 4), (95.0, 125.0), (1.0, 1.3), (1.1, 2.0)]


@dataclass
class LateSetHoarder(_OODBaseManager):
    """Passes Sets 1-3 unless extreme bargain, hoarding cash to dominate Sets 4-10."""

    params: LateSetHoarderParams = field(default_factory=LateSetHoarderParams)

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots == 0:
            return 0.0
        p = self.params
        base = float(player.get("base_price", 1.0))
        if self.max_bid < base:
            return 0.0
        pts = float(player.get("projected_points", 50.0))
        aset = int(player.get("auction_set", 12) or 12)

        if rnd == 1 and aset <= p.hoard_until_set:
            if pts >= p.bargain_pts and base <= 5.0:
                return min(self.max_bid, base * p.bargain_mult)
            return 0.0

        # Sets 4-10 or re-entry: deploy hoarded purse aggressively
        ratio = max(0.15, pts / 65.0)
        wtp = self.cash_per_slot * (ratio ** p.late_exp)
        if rnd > 1 and self.mandatory > 0:
            wtp = max(wtp, min(self.max_bid, max(base, self.cash_per_slot)))
        return min(self.max_bid, wtp)


# ── 4. Franchise Stacker ─────────────────────────────────────────────────────
@dataclass
class FranchiseStackerParams(StrategyParams):
    n_target_teams: int = 3
    target_mult: float = 2.05
    stack_pair_mult: float = 2.55
    non_target_mult: float = 0.60
    seed: int | None = None
    new_team_premium: float = 1.0

    def get_bounds(self):
        return [(2, 4), (1.5, 2.8), (1.8, 3.5), (0.3, 0.85)]


@dataclass
class FranchiseStacker(_OODBaseManager):
    """Picks 3 target IPL franchises at auction start and pays heavy C/VC stacking premiums."""

    params: FranchiseStackerParams = field(default_factory=FranchiseStackerParams)
    _target_teams: set[str] = field(init=False, default_factory=set)
    _rng: random.Random = field(init=False, repr=False)

    def reset(self):
        super().reset()
        self._rng = random.Random(self.params.seed)
        k = max(1, min(len(IPL_FRANCHISES), int(self.params.n_target_teams)))
        self._target_teams = set(self._rng.sample(IPL_FRANCHISES, k))

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots == 0:
            return 0.0
        p = self.params
        base = float(player.get("base_price", 1.0))
        if self.max_bid < base:
            return 0.0
        pts = float(player.get("projected_points", 50.0))
        team = player.get("ipl_team", "")

        base_val = self.cash_per_slot * (max(0.2, pts / 72.0) ** 1.35)
        if team in self._target_teams:
            same_team_cnt = sum(
                1 for e in self.roster if e["player"].get("ipl_team") == team
            )
            mult = p.stack_pair_mult if same_team_cnt >= 1 else p.target_mult
            wtp = base_val * mult
        else:
            wtp = base_val * p.non_target_mult

        if rnd > 1 and self.mandatory > 0:
            wtp = max(wtp, min(self.max_bid, max(base, self.cash_per_slot * 0.9)))
        return min(self.max_bid, wtp)


# ── 5. Human Anchor Jump-Bidder ──────────────────────────────────────────────
@dataclass
class HumanAnchorJumpBidderParams(StrategyParams):
    noise_sigma: float = 0.16
    anchor_stickiness: float = 0.14
    jump_prob: float = 0.55
    seed: int | None = None
    new_team_premium: float = 1.0

    def get_bounds(self):
        return [(0.05, 0.35), (0.05, 0.25), (0.2, 0.9)]


@dataclass
class HumanAnchorJumpBidder(_OODBaseManager):
    """Noisy human bidder with sticky psychological jump anchors at ₹2,5,8,12,16,20 Cr."""

    params: HumanAnchorJumpBidderParams = field(default_factory=HumanAnchorJumpBidderParams)
    _rng: random.Random = field(init=False, repr=False)

    def reset(self):
        super().reset()
        self._rng = random.Random(self.params.seed)

    def willingness_to_pay(self, player: dict, state: dict, rnd: int) -> float:
        if self.slots == 0:
            return 0.0
        p = self.params
        base = float(player.get("base_price", 1.0))
        if self.max_bid < base:
            return 0.0
        pts = float(player.get("projected_points", 50.0))

        sigma = max(0.0, p.noise_sigma)
        noise = math.exp(self._rng.gauss(0.0, sigma) - 0.5 * sigma * sigma) if sigma > 0 else 1.0
        v = self.cash_per_slot * (max(0.2, pts / 70.0) ** 1.35) * noise

        # Sticky psychological anchors at 2, 5, 8, 12, 16, 20 Cr
        closest = min(PSYCH_ANCHORS, key=lambda a: abs(v - a))
        band = p.anchor_stickiness * closest
        if (closest - band) <= v < closest:
            if self._rng.random() < p.jump_prob:
                v = closest
        elif closest < v <= (closest + band):
            v = closest  # reluctant to cross psychological milestone

        if rnd > 1 and self.mandatory > 0:
            v = max(v, min(self.max_bid, base))
        return min(self.max_bid, v)


# ── Held-out OOD Registry & Table Sampler ────────────────────────────────────
OOD_REGISTRY: dict[str, tuple[type[_OODBaseManager], type[StrategyParams]]] = {
    "ZICBidder": (ZICBidder, ZICBidderParams),
    "StarsAndScrubsBarbell": (StarsAndScrubsBarbell, StarsAndScrubsBarbellParams),
    "LateSetHoarder": (LateSetHoarder, LateSetHoarderParams),
    "FranchiseStacker": (FranchiseStacker, FranchiseStackerParams),
    "HumanAnchorJumpBidder": (HumanAnchorJumpBidder, HumanAnchorJumpBidderParams),
}


def sample_ood_opponents(
    n_opponents: int,
    rng: random.Random | None = None,
) -> list[_OODBaseManager]:
    """
    Sample ``n_opponents`` held-out OOD blackbox agents with randomized unseen
    hyperparameter configurations and unique instance names.
    """
    r = rng or random.Random()
    keys = list(OOD_REGISTRY.keys())
    opponents: list[_OODBaseManager] = []
    for idx in range(n_opponents):
        # Cover all 5 paradigms before repeating, in shuffled order
        if idx % len(keys) == 0:
            shuffled = list(keys)
            r.shuffle(shuffled)
        kind = shuffled[idx % len(keys)]
        seed_i = r.randint(1, 10_000_000)
        if kind == "ZICBidder":
            params = ZICBidderParams(
                pass_prob=r.uniform(0.15, 0.40),
                cap_mult=r.uniform(2.0, 3.6),
                seed=seed_i,
            )
            opponents.append(ZICBidder(name=f"OOD_ZIC_{idx}", params=params))
        elif kind == "StarsAndScrubsBarbell":
            params = StarsAndScrubsBarbellParams(
                star_budget_frac=r.uniform(0.72, 0.82),
                target_stars=r.choice([3, 4]),
                star_aggression=r.uniform(1.25, 1.75),
            )
            opponents.append(StarsAndScrubsBarbell(name=f"OOD_Barbell_{idx}", params=params))
        elif kind == "LateSetHoarder":
            params = LateSetHoarderParams(
                hoard_until_set=r.choice([2, 3, 4]),
                bargain_pts=r.uniform(100.0, 118.0),
                late_exp=r.uniform(1.30, 1.80),
            )
            opponents.append(LateSetHoarder(name=f"OOD_Hoarder_{idx}", params=params))
        elif kind == "FranchiseStacker":
            params = FranchiseStackerParams(
                n_target_teams=r.choice([2, 3, 4]),
                target_mult=r.uniform(1.75, 2.40),
                stack_pair_mult=r.uniform(2.20, 3.00),
                non_target_mult=r.uniform(0.45, 0.75),
                seed=seed_i,
            )
            opponents.append(FranchiseStacker(name=f"OOD_Stacker_{idx}", params=params))
        else:
            params = HumanAnchorJumpBidderParams(
                noise_sigma=r.uniform(0.10, 0.25),
                anchor_stickiness=r.uniform(0.10, 0.20),
                jump_prob=r.uniform(0.40, 0.75),
                seed=seed_i,
            )
            opponents.append(HumanAnchorJumpBidder(name=f"OOD_Anchor_{idx}", params=params))
    return opponents
