"""
engine/auction.py
==================
Clean ascending-bid auction engine — single source of truth.
Replaces both `LiveIPLAuction` in baseline.ipynb and `run_auction` in full_simulation_claude.py.

Faithful to full_simulation_claude.py contract:
  - build_state() produces the exact state dict every strategy expects
  - Noise: uniform(-0.25, +0.5) per WTP, only when raw WTP > 0.5
  - Bid loop: randomised agent order each pass; increment = ₹0.25
  - Bid starts at ₹0.5 minimum
  - Fire-sale: triggered after each sale; 75% recovery
  - Unsold pool re-entered in subsequent rounds
  - Stops when zero players bought in a round

Public API:
  build_state(agents, remaining) → dict
  run_auction(pool, agents, verbose) → list[dict]  (unsold players)
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .strategies import Manager

from .pool import order_pool

BID_INCREMENT = 0.25
MIN_BID = 0.5
NOISE_LO = -0.25
NOISE_HI = 0.50


def build_state(
    agents: list["Manager"],
    remaining: list[dict],
    *,
    lot_idx: int = 0,
    rnd: int = 1,
) -> dict:
    """
    Compute the auction state dict delivered to every strategy's willingness_to_pay().

    Keys:
      players_remaining  int
      cr_per_vorp        float  (available spendable cash / sum of remaining dynamic VORP)
      pool_by_role       dict[role, list[player]]  sorted by projected_points desc
      dynamic_rep_levels dict[role, float]         remaining-demand replacement pts per role
      dynamic_vorp_map   dict[player_name, float]  dynamic VORP for each remaining player
      agent_states       dict[name, {purse, slots, mandatory, name}]
      lot_idx            int    1-based global lot counter within the auction
      round              int    current auction round (1 = main, 2+ = re-entry)
    """
    roles = ("BAT", "BOWL", "AR", "WK")
    role_req = {"BAT": 1, "BOWL": 1, "AR": 1, "WK": 1}

    avail = sum(
        max(0.0, a.purse - 1.0 * max(0, a.mandatory - 1)) for a in agents
    )
    pool_by_role = {
        role: sorted(
            [p for p in remaining if p["role"] == role],
            key=lambda x: x["projected_points"],
            reverse=True,
        )
        for role in roles
    }

    # Track 2: Dynamic Remaining-Demand VORP
    active_agents = [a for a in agents if a.slots > 0]
    mand_demand = {r: 0 for r in roles}
    non_mand_starter_slots = 0.0
    for a in active_agents:
        a_mand_role = 0
        for r in roles:
            need = max(0, role_req[r] - a.role_counts.get(r, 0))
            mand_demand[r] += need
            a_mand_role += need
        starter_rem = max(0, min(a.slots, max(0, 11 - len(a.roster))) - a_mand_role)
        non_mand_starter_slots += starter_rem

    total_rem = len(remaining)
    dynamic_rep_levels: dict[str, float] = {}
    for r in roles:
        r_pool = pool_by_role[r]
        share = (len(r_pool) / total_rem) if total_rem > 0 else 0.25
        d_r = mand_demand[r] + int(round(non_mand_starter_slots * share))
        if not r_pool:
            dynamic_rep_levels[r] = 0.0
        elif d_r <= 0:
            dynamic_rep_levels[r] = float(r_pool[0]["projected_points"])
        elif d_r <= len(r_pool):
            dynamic_rep_levels[r] = float(r_pool[d_r - 1]["projected_points"])
        elif len(r_pool) < mand_demand[r]:
            dynamic_rep_levels[r] = 0.0
        else:
            dynamic_rep_levels[r] = float(r_pool[-1]["projected_points"]) * 0.5

    dynamic_vorp_map: dict[str, float] = {}
    rem_dyn_vorp = 0.0
    for p in remaining:
        r = p.get("role", "BAT")
        rep = dynamic_rep_levels.get(r, 0.0)
        dv = max(0.0, float(p["projected_points"]) - rep)
        dynamic_vorp_map[p["player_name"]] = dv
        rem_dyn_vorp += dv

    static_rem_vorp = sum(p.get("vorp", 0.0) for p in remaining)
    rem_vorp = rem_dyn_vorp if rem_dyn_vorp > 1e-6 else static_rem_vorp

    return {
        "players_remaining": total_rem,
        "cr_per_vorp": avail / rem_vorp if rem_vorp > 0 else 0.0,
        "pool_by_role": pool_by_role,
        "dynamic_rep_levels": dynamic_rep_levels,
        "dynamic_vorp_map": dynamic_vorp_map,
        "agent_states": {
            a.name: {
                "purse": a.purse,
                "slots": a.slots,
                "mandatory": a.mandatory,
                "name": a.name,
                # roster_players used by SquadBuilder.relative_standing()
                "roster_players": [e["player"] for e in a.roster],
            }
            for a in agents
        },
        "lot_idx": lot_idx,
        "round": rnd,
    }


def resolve_lot(
    player: dict,
    agents: list["Manager"],
    state: dict,
    rnd: int,
    *,
    verbose: bool = False,
    purchase_log: list[dict] | None = None,
    wtp_overrides: dict[str, float] | None = None,
) -> tuple[bool, list[dict], list[str]]:
    """
    Resolve a single lot via the ascending-bid loop.

    Returns:
        (sold, fire_sold_players, fire_sale_agent_names)
    """
    floor = player.get("base_price", MIN_BID)  # tier-based bid floor
    active = [a for a in agents if a.slots > 0 and a.max_bid >= floor]

    # Compute WTP for each active agent (with noise, unless explicitly overridden)
    wtp: dict[str, float] = {}
    for a in active:
        if wtp_overrides is not None and a.name in wtp_overrides:
            wtp[a.name] = min(float(wtp_overrides[a.name]), a.max_bid)
        else:
            raw = a.bid(player, state, rnd)
            noise = random.uniform(NOISE_LO, NOISE_HI) if raw > MIN_BID else 0.0
            wtp[a.name] = min(raw + noise, a.max_bid)

    if not any(v >= floor for v in wtp.values()):
        for a in agents:
            if hasattr(a, "on_unsold"):
                a.on_unsold(player)
        if verbose:
            print(f"  ⛔ UNSOLD  {player['player_name']:<22} ({player['role']})")
        return False, [], []

    # Ascending bid loop — starts at tier base price
    bid = 0.0
    winner: str | None = None
    going = True
    while going:
        going = False
        for a in random.sample(active, len(active)):
            if a.name == winner:
                continue
            ask = bid + BID_INCREMENT if winner else floor
            if wtp[a.name] >= ask and ask <= a.max_bid:
                bid, winner, going = ask, a.name, True
                break

    assert winner is not None
    winning_agent = next(a for a in agents if a.name == winner)
    winning_agent.buy(player, bid)

    # Notify all agents of this sale (PTAManager subclasses use this
    # to update live market state; base Manager has a no-op default)
    dyn_map = state.get("dynamic_vorp_map")
    dyn_vorp = dyn_map.get(player["player_name"]) if dyn_map is not None else None
    for a in agents:
        if hasattr(a, "on_sale"):
            if dyn_vorp is not None:
                try:
                    a.on_sale(player, bid, winner, state["cr_per_vorp"], dynamic_vorp=dyn_vorp)
                except TypeError:
                    a.on_sale(player, bid, winner, state["cr_per_vorp"])
            else:
                a.on_sale(player, bid, winner, state["cr_per_vorp"])
    if purchase_log is not None:
        purchase_log.append({
            "strategy": winner,
            "player": player["player_name"],
            "role": player["role"],
            "tier": player.get("tier", 3),
            "price": bid,
            "base_price": player.get("base_price", 1.0),
            "projected_points": player["projected_points"],
        })

    if verbose:
        tier_label = f"T{player.get('tier', '?')}"
        print(
            f"  🏏 {player['player_name']:<22} {player['role']:<4} {tier_label}"
            f" → {winner:<30} ₹{bid:.2f}Cr  [{player['projected_points']:.0f}pts]"
        )

    # Fire-sale check
    fire_sold: list[dict] = []
    fire_sale_names: list[str] = []
    for a in agents:
        returned = a.fire_sale()
        if returned:
            fire_sold.append(returned)
            fire_sale_names.append(a.name)
            if verbose:
                print(f"  🔥 {a.name} fire-sales {returned['player_name']}")

    return True, fire_sold, fire_sale_names


def run_auction(
    pool: list[dict],
    agents: list["Manager"],
    verbose: bool = True,
    purchase_log: list[dict] | None = None,
) -> list[dict]:
    """
    Run a full ascending-bid auction.

    Args:
        pool:    list of player dicts (will be shuffled in-place copy)
        agents:  list of Manager instances (will be reset at start)
        verbose: whether to print lot-by-lot results

    Returns:
        list of unsold player dicts
    """
    for agent in agents:
        agent.reset()

    # Round 1: IPL-realistic set ordering (BAT→AR→WK→BOWL, capped first,
    # randomised within each base-price bracket of ~4 players).
    # Re-entry rounds (2+) use a simple shuffle — the real IPL accelerated auction.
    lot_pool = order_pool(list(pool))
    unsold: list[dict] = []
    rnd = 1
    global_lot_idx = 0

    while lot_pool:
        if verbose and rnd > 1:
            print(f"\n{'─' * 64}\n  ♻  ROUND {rnd} — {len(lot_pool)} lots re-entered\n{'─' * 64}")

        current_lots = list(lot_pool)
        lot_pool = []
        bought = 0

        for idx, player in enumerate(current_lots):
            global_lot_idx += 1
            remaining = current_lots[idx:] + unsold + lot_pool
            state = build_state(agents, remaining, lot_idx=global_lot_idx, rnd=rnd)
            sold, returned_players, _ = resolve_lot(
                player, agents, state, rnd, verbose=verbose, purchase_log=purchase_log
            )
            if sold:
                bought += 1
                lot_pool.extend(returned_players)
            else:
                unsold.append(player)

        if bought == 0:
            break
        # If any agent is still short of min_roster and there are unsold players, re-run.
        # Round 2+ = accelerated auction: randomise unsold order (real IPL practice).
        if any(a.mandatory > 0 for a in agents) and unsold:
            random.shuffle(unsold)
            lot_pool.extend(unsold)
            unsold = []
            rnd += 1
        else:
            break

    return unsold


def print_results(agents: list["Manager"], unsold: list[dict]) -> None:
    """Pretty-print final standings."""
    print("\n" + "═" * 72)
    print("  🏆  FINAL RESULTS")
    print("═" * 72)
    ranked = sorted(agents, key=lambda a: a.season_score(), reverse=True)
    medals = ["🥇", "🥈", "🥉"]
    for i, a in enumerate(ranked):
        m = medals[i] if i < 3 else "  "
        spent = a.total_purse - a.purse
        eff = a.season_score() / spent if spent > 0 else 0
        print(
            f"  {m} {a.name:<30} Score:{a.season_score():>6.0f}  "
            f"Spent:₹{spent:>5.1f}  Eff:{eff:.1f}pts/Cr  {len(a.roster)}p"
        )

    w = ranked[0]
    print(f"\n  {'─' * 70}\n  🏆 WINNER: {w.name}\n  {'─' * 70}")
    for i, e in enumerate(
        sorted(w.roster, key=lambda x: x["player"]["projected_points"], reverse=True), 1
    ):
        p = e["player"]
        marker = "✅" if i <= 11 else "  "
        print(
            f"  {marker}{i:>2}. {p['player_name']:<22} {p['role']:<4}"
            f" {p['projected_points']:>6.1f}pts  ₹{e['price']:>5.2f}Cr"
        )
    if unsold:
        print(f"\n  ⛔ {len(unsold)} unsold")
    print("═" * 72)
