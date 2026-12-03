import { PER_POINT, SENSED, Sense } from "./sense";
import type { LiveGinga } from "./simulation";
import type { Move, Side } from "./types";

// A player with a few rules instead of a trained network: it keeps its distance and faces the other, throws a
// kick now and then, and when it sees a foot of the other come up within reach it asks for an esquiva to that
// leg's side (ml/clears.py: the side that clears the straight kicks). It reads the other only through its
// sense, so a trained player can take its place with the same inputs.

/** m between the two players' hips that the player keeps. */
export const APART = 1.3;
/** A foot of the other this high (m) and this near (m, on the floor, from the player's hips) is a kick coming. */
const FOOT_UP = 0.5;
const NEAR = 1.5;
/** s between two kicks: at least, and up to this much more. */
const KICK_EVERY = [3, 4];

const HIPS = SENSED.indexOf("hips") * PER_POINT;
const FEET: [number, Side][] = [
  [SENSED.indexOf("foot_l") * PER_POINT, "l"],
  [SENSED.indexOf("foot_r") * PER_POINT, "r"],
];
const clamp = (x: number) => Math.min(Math.max(x, -1), 1);

export class ScriptedPlayer {
  readonly sense: Sense;
  private nextKick: number;
  /** What the player asked for, for whoever counts the jogo. */
  kicks = 0;
  dodges = 0;

  constructor(
    readonly me: LiveGinga,
    other: LiveGinga,
    readonly random: () => number,
    readonly moves: { kicks: Move[]; dodge: Move },
  ) {
    this.sense = new Sense(me, other);
    this.nextKick = me.time + KICK_EVERY[0] * random();
  }

  /** Once per control step: look, then walk, dodge or kick. */
  think() {
    const { me } = this;
    const s = this.sense.observe();
    Object.assign(me.nav, { forward: 0, turn: 0 });
    if (me.mode !== "ginga" || !s[HIPS + 6]) return;
    const hips = (me.data.qpos as Float64Array)[1];
    const threat = FEET.find(([o]) => s[o + 6] && s[o + 1] + hips > FOOT_UP && Math.hypot(s[o], s[o + 2]) < NEAR);
    if (threat) {
      if (me.request(this.moves.dodge, threat[1])) this.dodges++;
      return;
    }
    const distance = Math.hypot(s[HIPS], s[HIPS + 2]);
    const bearing = Math.atan2(s[HIPS], s[HIPS + 2]);
    const placed = Math.abs(distance - APART) < 0.15 && Math.abs(bearing) < 0.15;
    if (!placed) {
      Object.assign(me.nav, { forward: clamp(2 * (distance - APART)), turn: clamp(2 * bearing) });
    } else if (me.time >= this.nextKick) {
      const kick = this.moves.kicks[Math.floor(this.random() * this.moves.kicks.length)];
      if (me.request(kick)) this.kicks++;
      this.nextKick = me.time + KICK_EVERY[0] + KICK_EVERY[1] * this.random();
    }
  }
}
