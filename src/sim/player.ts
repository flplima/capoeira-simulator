import { wrap } from "./math";
import { duck } from "./duck";
import { requestNow } from "./requests";
import { type Tell, told } from "./tell";
import { PER_POINT, SENSED, Sense } from "./sense";
import type { LiveGinga } from "./simulation";
import type { Move, Side } from "./types";

// A player with a few rules instead of a trained network. It keeps its distance and faces the other, goes around
// it between kicks, and throws a kick now and then, once it has stood still in the ginga for a moment. When it
// sees a foot of the other leave the floor it gives the other its turn, and when the foot comes up within reach
// it dodges at once: an esquiva where one stands, else a duck. It reads the other only through its sense, so a
// trained player can take its place with the same inputs.

/** m between the two players' hips that the player keeps: most kicks pass in front of the other, some graze it. */
export const APART = 1.8;
/** The player walks to within the first of APART and of facing the other (m, rad), and stays until the second. */
const PLACED = [0.15, 0.35];
/** s standing still on its triangle before a kick: walking into a kick topples the body. */
const STILL = 0.6;
/** The other's hips this low (m) are on the floor: no kick until it is up. */
const DOWN = 0.55;
/** A foot of the other this high (m) and this near (m, on the floor, from the player's hips) is a kick coming. */
const FOOT_UP = 0.5;
/** A foot this high (m) has left the ginga: the other is starting a kick. */
const FOOT_LEAVES = 0.3;
const NEAR = 1.5;
/** s between two kicks: at least, and up to this much more. */
const KICK_EVERY = [6, 5];

/** s after the other's kick before the player's own: at least, and up to this much more. */
const TURN = [1.5, 2];
/** s after its own kick that a player waits to see one of the other's before it kicks again anyway (the other may be
 * down, or only dodging): at least, and up to this much more, so the two players' waits do not run out together. */
const TAKE_TURN = [15, 5];

/** How hard the player walks and turns for each m and rad it is off, up to PACE of the ginga's fastest: moves
 * started from a faster walk topple the body (24 falls in 12 minutes of jogo at full speed, 7 at half). */
const PACE = 0.5;
const WALK = 4;
const TURN_GAIN = 1;

/** How hard the player steps sideways around the other (0 to 1), and the s before its next kick when it stops to stand still. */
const CIRCLE = PACE;
const SETTLE = 1.5;
/** s the roda turns one way before it turns the other: both players step to their own left, then to their right. */
const VOLTA = 60;

/** s of ginga after a move or a fall before the next move: one started on the way back topples the body. */
const REST = 2;

const HIPS = SENSED.indexOf("hips") * PER_POINT;
const SIDES: Side[] = ["l", "r"];
const FEET = SIDES.map((side) => SENSED.indexOf(`foot_${side}`) * PER_POINT);
const clamp = (x: number) => PACE * Math.min(Math.max(x, -1), 1);

export class ScriptedPlayer {
  readonly sense: Sense;
  /** m between the two players' hips that this player keeps (APART unless a measurement asks for another). */
  apart = APART;
  private nextKick: number;
  private placed = false;
  private still = 0;
  /** The players take turns: one kicks, the other answers. Whether the other has kicked since this player's last
   * kick, and when that was. Two kicks waiting for their bases started on the same step (the two gingas run half a
   * cycle apart, so one's right base is the other's left), met in the air and toppled both bodies: 26 of 42 kicks
   * that fell in 120 jogos at 72 bpm. */
  private answered: boolean;
  private waitUntil: number;
  /** What the player asked for, for whoever counts the jogo. */
  kicks = 0;
  dodges = 0;

  constructor(
    readonly me: LiveGinga,
    other: LiveGinga,
    readonly random: () => number,
    readonly moves: { kicks: Move[]; dodges: Move[] },
    readonly tell?: Tell,
    first = true,
  ) {
    this.sense = new Sense(me, other);
    this.nextKick = me.time + KICK_EVERY[0] * random();
    this.answered = first;
    this.waitUntil = me.time + TAKE_TURN[0] + TAKE_TURN[1] * random();
  }

  /** Back in the ginga long enough since the last move or fall to start another. */
  private get rested() {
    return Math.min(this.me.sinceKick, this.me.sinceRecover) > REST;
  }

  /** Once per control step: look, then walk, dodge or kick. */
  think() {
    const { me } = this;
    const s = this.sense.observe();
    Object.assign(me.nav, { forward: 0, side: 0, turn: 0 });
    this.still += me.controlDt;
    if (!s[HIPS + 6] || (me.mode !== "ginga" && me.mode !== "waiting")) return;
    const hips = (me.data.qpos as Float64Array)[1];
    const raised = (height: number, near = NEAR) => SIDES.find((_, i) => s[FEET[i] + 6] && s[FEET[i] + 1] + hips > height && Math.hypot(s[FEET[i]], s[FEET[i] + 2]) < near);
    // Any kick of the other gives the player its turn, near or not (a joelhada's foot stays away); a foot this high
    // is a kick's, not a ginga step's.
    if (raised(FOOT_UP, Infinity)) this.answered = true;
    // With a tell (tell.ts), a kick of the other is seen in its wind-up, before its foot leaves the floor: two kicks
    // started together met in the air and toppled both bodies (6 of the 9 kicks that fell in 30 jogos at 120 bpm).
    if (raised(FOOT_LEAVES) || (this.tell && told(this.tell, s))) {
      // The other kicks: it is its turn. A kick of the player's own still waiting for its moment is given up.
      this.nextKick = Math.max(this.nextKick, me.time + TURN[0] + TURN[1] * this.random());
      if (me.pending && !this.moves.dodges.includes(me.pending.move)) {
        me.pending = null;
        me.notify();
      }
    }
    const foot = raised(FOOT_UP);
    if (foot) {
      // The player dodges at once: with an esquiva where one stands from this moment of the ginga, to the side of
      // the leg that kicks if it can (the kick passes over it there), else by ducking where it is.
      if (me.mode === "ginga" && this.rested && (requestNow(me, this.moves.dodges, foot) || duck(me))) this.dodges++;
      return;
    }
    if (me.mode !== "ginga") return;
    const distance = Math.hypot(s[HIPS], s[HIPS + 2]);
    // Where the other is from the way the player's triangle points: the hips swing with the ginga.
    const q = me.data.qpos as Float64Array;
    const swing = Math.atan2(2 * (q[4] * q[6] + q[3] * q[5]), 1 - 2 * (q[4] * q[4] + q[5] * q[5])) - me.placement[2];
    const bearing = wrap((Math.atan2(s[HIPS], s[HIPS + 2]) + swing) / (2 * Math.PI) + 0.5) * 2 * Math.PI - Math.PI;
    const off = Math.max(Math.abs(distance - this.apart), Math.abs(bearing));
    this.placed = off < PLACED[this.placed ? 1 : 0];
    if (this.rested && me.time < this.nextKick - SETTLE) {
      // Between kicks the players go around each other, facing: each to its own left, or each to its own right.
      const way = Math.floor(me.time / VOLTA) % 2 ? -1 : 1;
      Object.assign(me.nav, { forward: clamp(WALK * (distance - this.apart)), side: way * CIRCLE, turn: clamp(TURN_GAIN * bearing) });
      this.still = 0;
    } else if (!this.placed) {
      if (this.rested) Object.assign(me.nav, { forward: clamp(WALK * (distance - this.apart)), turn: clamp(TURN_GAIN * bearing) });
      this.still = 0;
    } else if (me.time >= this.nextKick && this.still >= STILL && this.rested && s[HIPS + 1] + hips > DOWN && (this.answered || me.time > this.waitUntil)) {
      const kick = this.moves.kicks[Math.floor(this.random() * this.moves.kicks.length)];
      if (me.request(kick)) {
        this.kicks++;
        this.answered = false;
        this.waitUntil = me.time + TAKE_TURN[0] + TAKE_TURN[1] * this.random();
      }
      this.nextKick = me.time + KICK_EVERY[0] + KICK_EVERY[1] * this.random();
    }
  }
}
