#!/usr/bin/env python3
"""
BotArena bidding strategy -- deterministic, rule-abiding, adaptive.
(Entry point: BotArenaBot.bid(...); run this file to replay the
reference-bot simulation table reported in the README.)

Game (as specified):
  * 30 orders.  Each order needs `size` capacity units (1..5) and has a
    price ceiling (8..28 cents).
  * Each bot starts with 24 capacity units.  Cost is 3 cents per unit.
  * Per order both bots secretly bid an integer price or pass.
    A bid is valid iff  cost < bid <= ceiling  and the bot has enough
    capacity left.  The lowest valid bid wins; ties go to the fixed
    seat-priority holder.  The winner spends `size` capacity and earns
    `bid - cost`.
  * The same order sequence is played twice with seats swapped; the
    higher total score over both legs wins the duel.

Strategy idea
-------------
This is not a fixed "bid X% of the ceiling" rule.  For every candidate
bid (every integer from cost+1 to the ceiling, plus pass) the bot
computes the expected *score-difference swing* of that bid:

    EV(bid) = P(win)  * (bid - cost - lambda_me  * size)
            + P(lose) * (-(E[opp profit | lose] - lambda_opp * size))

  * Bidding lower wins more often but earns less; bidding higher earns
    more when it wins but usually loses -- and losing is not neutral,
    because the opponent then banks its own profit (the denial term).
  * lambda is a shadow price of capacity (cents per unit): capacity
    spent on this order cannot be spent on later orders.  Lambda is
    high when capacity is scarce relative to the orders remaining and
    decays to zero near the end, so leftover capacity gets spent
    instead of wasted.  The same logic applies to the opponent:
    forcing them to spend scarce capacity on a thin margin is good.
  * P(win) comes from a Bayesian mixture over opponent archetypes
    (sprinter / margin-maximiser / tactician / value bidder / random).
    After each order the posterior weights are updated from what the
    opponent actually did (their revealed bid, a pass, or -- if only
    win/lose is revealed -- the censored outcome).  Against a sprinter
    the bot stops wasting capacity undercutting thin margins and saves
    capacity for when the sprinter runs dry (then it bids the ceiling);
    against a margin bot it undercuts just enough to take the good
    orders at a still-fat margin; against a random bot it bids the
    expected-value optimum.  All updates are exact arithmetic on fixed
    priors: no randomness anywhere, so the bot is fully deterministic.
  * Endgame / score awareness: lambda decays as orders run out; when
    behind late, lambda is discounted (take the swing), when ahead
    late it is raised (only take clearly profitable orders).
  * Hard rule guardrails: pass whenever size > remaining capacity,
    ceiling <= cost, or no candidate beats passing.  Bids are always
    integers in (cost, ceiling].  If the opponent cannot possibly bid
    (their remaining capacity < size) the bot bids the ceiling.

Public interface
----------------
    bot = BotArenaBot()
    bid = bot.bid(order_size, price_ceiling, my_capacity, orders_left,
                  my_score=0, opp_score=0, opp_capacity=24,
                  seat_priority=False)   # -> int price or None (pass)
    bot.observe(order_size, price_ceiling, my_bid, opp_bid,
                opp_capacity_before, orders_left)   # optional feedback

`orders_left` includes the current order.  `opp_bid` is the opponent's
revealed bid, or None if they passed / bid invalidly; if the platform
only reveals win/lose, call `observe_outcome(...)` instead and the
posterior update uses the censored likelihood.  Create a fresh bot (or
call `reset()`) for each leg; no information is carried between legs.

Running this file plays the built-in simulator against four reference
bots (Sprint, Marge, Taktik, Zufall-fix) over many deterministic order
sequences, both seats, and prints win rates.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

COST_PER_UNIT = 3
START_CAPACITY = 24
ORDERS_PER_MATCH = 30


# --------------------------------------------------------------------------
# Opponent archetypes (prior mixture used for P(win) and posterior updates)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Archetype:
    name: str
    mean: float          # mean alpha, where bid = cost + alpha*(ceiling-cost)
    sd: float            # sd of alpha (sd >= 1 means uniform on [0, 1])
    pass_base: float     # base pass probability on a profitable order
    picky_below: float   # surplus/unit below which it usually passes
    adaptive: bool = False  # mean shifts with its own capacity scarcity


ARCHETYPES = (
    Archetype("sprinter",  mean=0.12, sd=0.06, pass_base=0.02, picky_below=0.0),
    Archetype("margin",    mean=0.85, sd=0.07, pass_base=0.05, picky_below=1.0),
    Archetype("tactician", mean=0.48, sd=0.14, pass_base=0.05, picky_below=0.8,
              adaptive=True),
    Archetype("value",     mean=0.32, sd=0.10, pass_base=0.04, picky_below=0.5),
    Archetype("random",    mean=0.50, sd=9.0,  pass_base=0.10, picky_below=0.0),
)


@dataclass
class Params:
    """Tunable strategy parameters (defaults = tuned values, see README)."""
    lambda_max: float = 4.4        # shadow price scale, cents per unit
    lambda_slope: float = 1.6      # how fast lambda falls as capacity/order rises
    denial_weight: float = 0.85     # weight of opponent-profit denial term
    score_urgency: float = 0.30    # late-game lambda adjustment when behind/ahead


def _shadow_price(capacity: int, orders_left: int, p: Params) -> float:
    """Opportunity cost of one capacity unit, in cents.

    High when capacity is scarce relative to remaining orders; decays to
    zero as the match ends (leftover capacity is worthless)."""
    if capacity <= 0 or orders_left <= 1:
        return 0.0
    per_order = capacity / orders_left
    lam = max(0.0, p.lambda_max - p.lambda_slope * per_order)
    # No future orders -> no opportunity cost, whatever the ratio says.
    lam *= min(1.0, (orders_left - 1) / 6.0)
    return lam


class BotArenaBot:
    """Deterministic adaptive bidding bot.  See module docstring."""

    def __init__(self, params: Params | None = None):
        self.p = params or Params()
        self.reset()

    def reset(self) -> None:
        self.weights = [1.0] * len(ARCHETYPES)

    # -- opponent model ----------------------------------------------------
    def _opp_distribution(self, arch: Archetype, size: int, ceiling: int,
                          opp_capacity: int, orders_left: int):
        """Return (pass_prob, {opp_bid: prob}) for one archetype."""
        cost = COST_PER_UNIT * size
        surplus = ceiling - cost
        if surplus <= 0 or opp_capacity < size:
            return 1.0, {}
        pass_prob = arch.pass_base
        surplus_per_unit = surplus / size
        if surplus_per_unit < arch.picky_below:
            pass_prob = max(pass_prob, 0.75)
        mean = arch.mean
        if arch.adaptive:
            # Scarce capacity -> bid higher / pickier; abundant -> cheaper.
            per_order = opp_capacity / max(1, orders_left)
            mean += 0.18 * max(-1.0, min(1.0, (0.8 - per_order) / 0.8))
            if per_order < 0.4 and surplus_per_unit < 1.2:
                pass_prob = max(pass_prob, 0.6)
        if orders_left <= 3 and opp_capacity >= 2 * size:
            mean -= 0.08  # use-it-or-lose-it at the end
        dist: dict[int, float] = {}
        total = 0.0
        for bid in range(cost + 1, ceiling + 1):
            alpha = (bid - cost) / surplus
            if arch.sd >= 1.0:
                w = 1.0
            else:
                z = (alpha - mean) / arch.sd
                w = math.exp(-0.5 * z * z)
            dist[bid] = w
            total += w
        scale = (1.0 - pass_prob) / total
        return pass_prob, {b: w * scale for b, w in dist.items()}

    def _mixture(self, size, ceiling, opp_capacity, orders_left):
        """Posterior-weighted opponent action distribution."""
        wsum = sum(self.weights)
        pass_prob = 0.0
        dist: dict[int, float] = {}
        for w, arch in zip(self.weights, ARCHETYPES):
            pp, d = self._opp_distribution(arch, size, ceiling,
                                           opp_capacity, orders_left)
            pw = w / wsum
            pass_prob += pw * pp
            for b, prob in d.items():
                dist[b] = dist.get(b, 0.0) + pw * prob
        return pass_prob, dist

    # -- bidding ------------------------------------------------------------
    def bid(self, order_size: int, price_ceiling: int, my_capacity: int,
            orders_left: int, my_score: int = 0, opp_score: int = 0,
            opp_capacity: int = START_CAPACITY,
            seat_priority: bool = False) -> int | None:
        size, ceiling = order_size, price_ceiling
        cost = COST_PER_UNIT * size
        # Hard rules: never bid what we cannot fulfil or cannot profit from.
        if size > my_capacity or ceiling <= cost or orders_left <= 0:
            return None
        # Opponent cannot bid at all -> take the full ceiling.
        if opp_capacity < size:
            return ceiling

        lam_me = _shadow_price(my_capacity, orders_left, self.p)
        lam_opp = _shadow_price(opp_capacity, orders_left, self.p)
        # Late-game score awareness: behind -> cheaper capacity (take the
        # swing); ahead -> dearer capacity (only clear profits).
        if orders_left <= 10:
            diff = my_score - opp_score
            late = (10 - orders_left) / 10.0
            lam_me *= 1.0 - self.p.score_urgency * late * math.tanh(-diff / 20.0)
            lam_me = max(0.0, lam_me)

        pass_prob, dist = self._mixture(size, ceiling, opp_capacity, orders_left)
        opp_bids = sorted(dist.items())  # (bid, prob)

        # Expected opponent effective profit if we pass (they win unopposed).
        def opp_gain(prob_bid_pairs):
            return sum(prob * max(0.0, (b - cost) - lam_opp * size)
                       for b, prob in prob_bid_pairs)

        best_bid: int | None = None
        best_ev = -self.p.denial_weight * opp_gain(opp_bids)  # EV of passing

        # Suffix sums over opponent bids for fast P(lose) / E[opp gain|lose].
        for cand in range(cost + 1, ceiling + 1):
            p_win = pass_prob
            lose_pairs = []
            for b, prob in opp_bids:
                if cand < b or (cand == b and seat_priority):
                    p_win += prob
                else:
                    lose_pairs.append((b, prob))
            ev = (p_win * ((cand - cost) - lam_me * size)
                  - self.p.denial_weight * opp_gain(lose_pairs))
            if ev > best_ev + 1e-12:
                best_ev, best_bid = ev, cand
        return best_bid

    # -- learning ------------------------------------------------------------
    def observe(self, order_size: int, price_ceiling: int,
                my_bid: int | None, opp_bid: int | None,
                opp_capacity_before: int, orders_left: int) -> None:
        """Update archetype posterior from the opponent's revealed action.

        `opp_bid=None` means the opponent passed or bid invalidly."""
        cost = COST_PER_UNIT * order_size
        surplus = price_ceiling - cost
        new_weights = []
        for w, arch in zip(self.weights, ARCHETYPES):
            pp, dist = self._opp_distribution(arch, order_size, price_ceiling,
                                              opp_capacity_before, orders_left)
            if opp_bid is None or surplus <= 0 or opp_capacity_before < order_size:
                like = pp if surplus > 0 else 1.0
            else:
                like = dist.get(opp_bid, 0.0)
            new_weights.append(w * max(like, 1e-9))
        total = sum(new_weights)
        if total > 0:
            # Renormalise to keep numbers tame; ratios are what matter.
            self.weights = [w / total * len(ARCHETYPES) for w in new_weights]

    def observe_outcome(self, order_size: int, price_ceiling: int,
                        my_bid: int | None, i_won: bool,
                        opp_capacity_before: int, orders_left: int,
                        seat_priority: bool = False) -> None:
        """Posterior update when only win/lose is revealed (censored data)."""
        if my_bid is None:
            return  # we passed: opponent action unobserved, learn nothing
        new_weights = []
        for w, arch in zip(self.weights, ARCHETYPES):
            pp, dist = self._opp_distribution(arch, order_size, price_ceiling,
                                              opp_capacity_before, orders_left)
            if i_won:
                like = pp + sum(prob for b, prob in dist.items()
                                if my_bid < b or (my_bid == b and seat_priority))
            else:
                like = sum(prob for b, prob in dist.items()
                           if b < my_bid or (b == my_bid and not seat_priority))
            new_weights.append(w * max(like, 1e-9))
        total = sum(new_weights)
        if total > 0:
            self.weights = [w / total * len(ARCHETYPES) for w in new_weights]


# --------------------------------------------------------------------------
# Reference bots (for the simulator; plausible fixed strategies)
# --------------------------------------------------------------------------
class SprintBot:
    """Low price, high volume: barely above cost, takes almost everything."""
    def bid(self, size, ceiling, capacity, orders_left, **kw):
        cost = COST_PER_UNIT * size
        if size > capacity or ceiling <= cost:
            return None
        return min(ceiling, cost + max(1, round(0.12 * (ceiling - cost))))
    def observe(self, *a, **kw): pass


class MargeBot:
    """Margin maximiser: bids near the ceiling, skips thin orders."""
    def bid(self, size, ceiling, capacity, orders_left, **kw):
        cost = COST_PER_UNIT * size
        if size > capacity or ceiling <= cost:
            return None
        if (ceiling - cost) / size < 1.0:
            return None
        return min(ceiling, cost + max(1, round(0.85 * (ceiling - cost))))
    def observe(self, *a, **kw): pass


class TaktikBot:
    """Adaptive: alpha depends on remaining capacity vs orders left."""
    def bid(self, size, ceiling, capacity, orders_left, **kw):
        cost = COST_PER_UNIT * size
        if size > capacity or ceiling <= cost:
            return None
        per_order = capacity / max(1, orders_left)
        if per_order < 0.4 and (ceiling - cost) / size < 1.2:
            return None
        alpha = 0.30 + 0.35 * max(0.0, min(1.0, (1.2 - per_order) / 1.2))
        return min(ceiling, cost + max(1, round(alpha * (ceiling - cost))))
    def observe(self, *a, **kw): pass


class ZufallFixBot:
    """Fixed-seed pseudo-random bidder (deterministic given its seed)."""
    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)
    def bid(self, size, ceiling, capacity, orders_left, **kw):
        cost = COST_PER_UNIT * size
        if size > capacity or ceiling <= cost:
            return None
        if self.rng.random() < 0.10:
            return None
        return self.rng.randint(cost + 1, ceiling)
    def observe(self, *a, **kw): pass


REFERENCE_BOTS = {
    "Sprint": lambda seed: SprintBot(),
    "Marge": lambda seed: MargeBot(),
    "Taktik": lambda seed: TaktikBot(),
    "Zufall-fix": lambda seed: ZufallFixBot(seed),
}


# --------------------------------------------------------------------------
# Simulator
# --------------------------------------------------------------------------
def gen_orders(seed: int) -> list[tuple[int, int]]:
    rng = random.Random(seed)
    return [(rng.randint(1, 5), rng.randint(8, 28))
            for _ in range(ORDERS_PER_MATCH)]


def _valid(bid, size, ceiling, capacity) -> bool:
    return (bid is not None and isinstance(bid, int)
            and COST_PER_UNIT * size < bid <= ceiling and size <= capacity)


def play_leg(orders, bot_a, bot_b, a_has_priority: bool):
    """One 30-order leg.  Returns (score_a, score_b)."""
    cap = [START_CAPACITY, START_CAPACITY]
    score = [0, 0]
    bots = [bot_a, bot_b]
    for i, (size, ceiling) in enumerate(orders):
        left = len(orders) - i
        bids = []
        for me in (0, 1):
            bids.append(bots[me].bid(
                size, ceiling, cap[me], left,
                my_score=score[me], opp_score=score[1 - me],
                opp_capacity=cap[1 - me],
                seat_priority=(me == 0) == a_has_priority))
        valid = [_valid(bids[me], size, ceiling, cap[me]) for me in (0, 1)]
        winner = None
        if valid[0] and valid[1]:
            if bids[0] < bids[1]:
                winner = 0
            elif bids[1] < bids[0]:
                winner = 1
            else:
                winner = 0 if a_has_priority else 1
        elif valid[0]:
            winner = 0
        elif valid[1]:
            winner = 1
        if winner is not None:
            cap[winner] -= size
            score[winner] += bids[winner] - COST_PER_UNIT * size
        # Feedback: each bot sees the opponent's revealed bid (or None).
        for me in (0, 1):
            opp_bid = bids[1 - me] if valid[1 - me] else None
            bots[me].observe(size, ceiling, bids[me], opp_bid,
                             cap[1 - me] + (size if winner == 1 - me else 0),
                             left)
    return score[0], score[1]


def evaluate(params: Params | None = None, n_sequences: int = 400,
             seed0: int = 10_000, verbose: bool = True) -> dict:
    """Play both seats on n deterministic sequences vs each reference bot."""
    results = {}
    for name, factory in REFERENCE_BOTS.items():
        duel_wins = leg_wins = legs = 0
        total_diff = 0
        for s in range(n_sequences):
            orders = gen_orders(seed0 + s)
            my_total = opp_total = 0
            for leg, priority in enumerate((True, False)):
                me = BotArenaBot(params)
                opp = factory(seed0 + s * 7 + leg)
                my_score, opp_score = play_leg(orders, me, opp, priority)
                my_total += my_score
                opp_total += opp_score
                legs += 1
                leg_wins += my_score > opp_score
            duel_wins += my_total > opp_total
            total_diff += my_total - opp_total
        results[name] = {
            "duel_win_rate": duel_wins / n_sequences,
            "leg_win_rate": leg_wins / legs,
            "avg_diff_per_duel": total_diff / n_sequences,
        }
        if verbose:
            r = results[name]
            print(f"vs {name:11s} duel win {r['duel_win_rate']*100:5.1f}%  "
                  f"leg win {r['leg_win_rate']*100:5.1f}%  "
                  f"avg score diff/duel {r['avg_diff_per_duel']:+.1f} cents")
    return results


if __name__ == "__main__":
    print("BotArenaBot vs reference bots "
          "(400 deterministic sequences each, both seats = 800 legs):")
    evaluate()
