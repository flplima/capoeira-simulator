import { clip, ENTRY_CENTRE } from "./choreography";
import { wrap } from "./math";
import type { Choices, Maneuver, Move, Side } from "./types";
import type { LiveGinga } from "./simulation";

/** Whether a move can be asked for: a network plays it and the reference holds it. */
export function available(g: LiveGinga, move: Move) {
  return !!g.files.policy.moveNetworks[move] && !!clip(g, move, "r");
}

/** Request a standing maneuver (giro-de-base). */
export function requestManeuver(g: LiveGinga, type: Maneuver) {
  if (g.busy) return null;
  const side: Side = wrap(g.phase) < 0.5 ? "r" : "l";
  g.maneuver = { type, t: 0, duration: 1.6, side, startYaw: g.placement[2] };
  g.notify();
  return g.maneuver;
}

/** A table's row for the body's tempo, and the stretch of the ginga cycle the body is in. */
function at<T>(g: LiveGinga, choices: Choices, table: T[][]) {
  const t = choices.tempos.reduce((best, x, i) => (Math.abs(x - g.bpm) < Math.abs(choices.tempos[best] - g.bpm) ? i : best), 0);
  return { row: table[t], bin: Math.floor(wrap(g.phase) * choices.bins) % choices.bins };
}

/** Dodges that do not start to the side the body is stepping: a right cocorinha started as the body stepped that way
 * (stepping > 0) fell 25 times in 134 at 120 bpm, standing 0 in 135, stepping the other way 0 in 137
 * (exp/trouble.ts); the dodge network practised from a ginga that stays where it is. */
const NOT_STEPPING: Move[] = ["cocorinha"];

/** How near (share of the cycle) a dodge's moment may be to one where ml/choose.py found it falling: half of one of
 * its stretches. The 8 esquivas that toppled a body in 720 jogos started 0.01 to 0.02 of the cycle from such a
 * moment, and all 8 stood when the body ducked there instead. */
const EDGE = 1 / 32;

/** Ask for a dodge that starts at once: the first of `moves` that ml/choose.py found standing when started at this
 * moment of the ginga, to the side asked for if one stands there, else to either. Null when none does, or while
 * another move is under way. */
export function requestNow(g: LiveGinga, moves: Move[], toward?: Side) {
  const choices = g.files.reference.choices;
  if (g.busy || !choices?.now) return null;
  const either: Side[] = ["r", "l"];
  const stepping: Side | null = g.stepping > 0 ? "r" : g.stepping < 0 ? "l" : null;
  for (const wanted of toward ? [[toward], either] : [either]) {
    for (const move of moves) {
      const table = choices.now[move];
      const sides = NOT_STEPPING.includes(move) ? wanted.filter((side) => side !== stepping) : wanted;
      if (!table || !sides.length || !g.available(move)) continue;
      const { row } = at(g, choices, table);
      const near: Record<Side, number>[] = [-EDGE, EDGE].map((d) => row[Math.floor(wrap(g.phase + d) * choices.bins) % choices.bins]);
      const stands = (side: Side) => Math.min(...near.map((bin) => bin[side]));
      const side = sides.reduce((best: Side, other: Side) => (stands(other) > stands(best) ? other : best));
      if (stands(side)) {
        g.pending = { move, side, entry: wrap(g.phase) };
        g.notify();
        return g.pending;
      }
    }
  }
  return null;
}

/**
 * Ask for a kick. The leg and the moment come from ml/choose.py, which tried
 * every leg and entry in simulation for this tempo and point of the cycle;
 * without that table, the leg whose base comes first is used. Ignored while
 * another move is under way.
 */
export function request(g: LiveGinga, move: Move) {
  if (g.busy || !g.available(move)) return null;
  const choices = g.files.reference.choices;
  const table = choices?.moves[move];
  let choice: { side: Side; entry: number };
  if (choices && table) {
    const { row, bin } = at(g, choices, table);
    choice = row[bin];
  } else {
    const side = (["r", "l"] as Side[]).reduce((a, b) => (wrap(ENTRY_CENTRE[a] - g.phase) <= wrap(ENTRY_CENTRE[b] - g.phase) ? a : b));
    choice = { side, entry: ENTRY_CENTRE[side] };
  }
  g.pending = { move, side: choice.side, entry: wrap(choice.entry) };
  g.notify();
  return g.pending;
}
