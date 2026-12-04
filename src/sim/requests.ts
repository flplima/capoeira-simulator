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

/** Ask for a dodge as soon as one stands: the first of `moves` that ml/choose.py found standing when started at
 * this moment of the ginga, else at the next moment one does, at most `ahead` cycles from now. Null when none
 * does, or while another move is under way. */
export function requestSoon(g: LiveGinga, moves: Move[], ahead: number) {
  const choices = g.files.reference.choices;
  if (g.busy || !choices?.now) return null;
  for (let later = 0; later / choices.bins <= ahead; later++) {
    for (const move of moves) {
      const table = choices.now[move];
      if (!table || !g.available(move)) continue;
      const { row, bin } = at(g, choices, table);
      const choice = row[(bin + later) % choices.bins];
      if (choice.quality) {
        g.pending = { move, side: choice.side, entry: later ? ((bin + later) % choices.bins) / choices.bins : wrap(g.phase) };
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
