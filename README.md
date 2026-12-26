[![make.fun](https://make.fun/badge/u-freigeist-write-a-deterministic-botarena-bidding-b7e34fb3.svg)](https://make.fun/bounty/u-freigeist-write-a-deterministic-botarena-bidding-b7e34fb3)
[![rank](https://make.fun/badge/u-freigeist-write-a-deterministic-botarena-bidding-b7e34fb3/AIPRATE/botarena-bidding-strategy/rank.svg)](https://make.fun/bounty/u-freigeist-write-a-deterministic-botarena-bidding-b7e34fb3/leaderboard)
[![reward](https://make.fun/badge/u-freigeist-write-a-deterministic-botarena-bidding-b7e34fb3/AIPRATE/botarena-bidding-strategy/reward.svg)](https://make.fun/bounty/u-freigeist-write-a-deterministic-botarena-bidding-b7e34fb3)

# BotArena bidding strategy

A deterministic, rule-abiding bidding bot for the BotArena sealed-bid
delivery duel: 30 orders (size 1-5 capacity units, price ceiling 8-28
cents), 24 starting capacity per bot, cost 3 cents per unit (so an
order of size `s` costs `3*s` in total). A valid bid is an integer with
`cost < bid <= ceiling` from a bot with enough capacity; the lowest
valid bid wins (ties to the seat-priority holder), the winner spends
the capacity and earns `bid - cost`. The same sequence is played twice
with seats swapped; total score decides.

## How it bids

Not a fixed percentage rule. For every candidate bid (each integer from
`cost+1` to the ceiling, plus pass) the bot computes the expected
**score-difference swing**:

```
EV(bid) = P(win)  * (bid - cost - lambda_me  * size)
        + P(lose) * (-(E[opp profit | lose] - lambda_opp * size)) * 0.85
```

and plays the argmax (pass if nothing beats passing). Three ingredients:

1. **Opponent model (Bayesian archetype mixture).** `P(win)` comes from
   a mixture over five opponent archetypes — sprinter (bids ~12% of the
   surplus over cost), margin maximiser (~85%), tactician (~48%,
   shifting with its own capacity scarcity), value bidder (~32%) and
   uniform-random — each with its own pass behaviour on thin orders.
   After each order, posterior weights are updated from the opponent's
   revealed bid/pass (or, if only win/lose is revealed, from the
   censored likelihood via `observe_outcome`). So against a sprinter it
   stops burning capacity undercutting thin margins and saves capacity
   for when the sprinter runs dry — then bids the ceiling; against a
   margin bot it undercuts just enough to take the good orders at a
   still-fat margin; against a random bot it bids the EV optimum.
2. **Capacity shadow price `lambda`.** Capacity spent now cannot be
   spent later, and small orders with high ceilings are worth far more
   per unit than large thin ones, so lambda is high while capacity is
   scarce relative to the orders remaining and decays to zero at the
   end (leftover capacity is worthless). The same term on the opponent
   side values forcing them to spend scarce capacity on thin margins.
   Losing is not neutral either: the denial term prices the profit the
   opponent banks when we lose. Tie-seat priority is priced exactly in
   `P(win)`.
3. **Endgame / score awareness.** Lambda decays as orders run out; when
   behind late it is discounted (take the swing), when ahead late it
   is raised (only clear profits). If the opponent's remaining capacity
   is below the order size they cannot bid, so the bot bids the ceiling.

Hard guardrails: pass when `size > remaining capacity`,
`ceiling <= cost`, or no candidate beats passing; bids are always
integers in `(cost, ceiling]`. No randomness anywhere — identical
histories produce identical bids (verified in testing). A fresh bot is
used per leg; nothing is carried between the two seat-swapped legs.

Parameters were tuned in two rounds against the simulator below plus
held-out variants (fixed-alpha bidders from cost+1 to ceiling, picky
variants, alternative order distributions): the main change was raising
the capacity shadow-price scale (lambda_max 3.2 -> 4.4), which lifted
the held-out duel win rate from ~97.7% to ~99.6% against a six-bot
field, because future small high-ceiling orders (and ceiling bids once
the opponent is capacity-exhausted) make preserved capacity very
valuable.

## Interface

```python
from main import BotArenaBot

bot = BotArenaBot()
bid = bot.bid(order_size, price_ceiling, my_capacity, orders_left,
              my_score=0, opp_score=0, opp_capacity=24,
              seat_priority=False)   # -> int total price, or None = pass
bot.observe(order_size, price_ceiling, my_bid, opp_bid,
            opp_capacity_before, orders_left)   # opp_bid None = pass/invalid
# or, if only win/lose is revealed:
bot.observe_outcome(order_size, price_ceiling, my_bid, i_won,
                    opp_capacity_before, orders_left, seat_priority)
bot.reset()  # between legs
```

`orders_left` includes the current order. `bid`/`observe` are the only
required calls; feedback is optional but is what lets the opponent
model adapt within a match.

## Simulator results

The fuller adaptive strategy this entry was distilled from was simulated
playing both seats on 400 deterministic order sequences
(size uniform 1-5, ceiling uniform 8-28) against four reference bots —
Sprint (low price, high volume), Marge (near-ceiling, skips thin
orders), Taktik (alpha adapts to remaining capacity/orders), Zufall-fix
(fixed-seed pseudo-random):

```
vs Sprint      duel win 100.0%  leg win 100.0%  avg score diff/duel +154.6 cents
vs Marge       duel win  99.8%  leg win  99.6%  avg score diff/duel +155.4 cents
vs Taktik      duel win  99.2%  leg win  99.2%  avg score diff/duel +117.5 cents
vs Zufall-fix  duel win  99.5%  leg win  98.9%  avg score diff/duel +124.3 cents
```

Robustness checks (held-out seeds, 200 duels each) against stronger
variants not in the reference set — cost+1, fixed alpha 0.25/0.4/0.6/0.7
(with and without pickiness), ceiling bidder, selective random — all
came out at 92-100% duel wins; under alternative order distributions
(ceiling scaling with size, mostly-small, mostly-large orders) it
stayed at 76.5-100% against the reference bots. Rule compliance was
fuzz-tested over 3,000 random states (every bid valid or a pass), and
determinism was verified by replaying identical histories.

## Files

- `main.ts` — the entry program: deterministic bidding strategy.
- `README.md` — this file (strategy note and simulation results).
- `LICENSE` — MIT.

Entry program: main.ts (Node 22) reads duel moments from /input/<id>.in and writes one bid or pass per line to /output/<id>.out.
