// BotArena deterministic bidding strategy.
//
// How it chooses a bid: each moment gives `order size ceiling capacity
// seat`. Cost is 3 points per capacity unit. It passes when no valid bid
// exists (order larger than the capacity left, or ceiling not above cost).
// Otherwise it bids cost plus a share of the surplus (ceiling - cost):
// the share grows when capacity is scarce relative to the orders left
// (only win orders that pay well, keep capacity for later) and shrinks
// when capacity is plentiful or the duel is nearly over (win volume,
// never finish with capacity unspent). Seat 1 wins equal bids, so from
// seat 1 it bids one point higher than from seat 2, where it must
// undercut to win. Pure arithmetic on the line itself: fully
// deterministic, same input always gives the same answer file.
// (Distilled from a fuller adaptive strategy with opponent modelling,
// simulated against four reference bots; see README for the results.)

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { join } from "node:path";

function bid(order: number, size: number, ceiling: number,
             capacity: number, seat: number): string {
  const cost = 3 * size;
  if (size > capacity || ceiling <= cost) return "pass";
  const ordersLeft = Math.max(1, 31 - order);
  // Capacity per remaining order, against a typical order of ~3 units.
  const pressure = capacity / (ordersLeft * 3);
  // Scarce capacity (pressure near 0) -> demand most of the surplus;
  // plentiful (pressure >= 1) -> bid close to cost and win volume.
  const share = 0.12 + 0.68 * Math.max(0, 1 - Math.min(pressure, 1));
  let price = cost + Math.max(1, Math.round((ceiling - cost) * share));
  if (seat === 1) price += 1; // seat 1 wins ties: one point of headroom
  if (price > ceiling) price = ceiling;
  if (price <= cost) price = cost + 1;
  return String(price);
}

function solve(text: string): string {
  const nums = text.trim().split(/\s+/).filter(Boolean).map(Number);
  if (nums.length === 0) return "";
  const n = nums[0];
  const out: string[] = [];
  for (let i = 0; i < n; i++) {
    const o = 1 + i * 5;
    out.push(bid(nums[o], nums[o + 1], nums[o + 2], nums[o + 3], nums[o + 4]));
  }
  return out.join("\n") + "\n";
}

// Graders give one file in /input and expect /output/<id>.out;
// fall back to stdin/stdout for local checks.
let inName: string | undefined;
try {
  inName = readdirSync("/input").filter((f) => f.endsWith(".in")).sort()[0];
} catch {
  inName = undefined;
}
if (inName) {
  const answer = solve(readFileSync(join("/input", inName), "utf8"));
  mkdirSync("/output", { recursive: true });
  writeFileSync(join("/output", inName.replace(/\.in$/, ".out")), answer);
} else {
  process.stdout.write(solve(readFileSync(0, "utf8")));
}
