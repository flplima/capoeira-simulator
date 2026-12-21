import { PER_POINT, SENSED } from "./sense";

// The players take turns: one kicks, the other answers. Two kicks waiting for their bases started on the same step
// (the two gingas run half a cycle apart, so one's right base is the other's left), met in the air and toppled both
// bodies: 26 of 42 kicks that fell in 120 jogos at 72 bpm with scripted players, 5 of 9 falls at 120 bpm with
// learned ones.

/** s after its own kick that a player waits to see one of the other's before it kicks again anyway (the other may be
 * down, or only dodging): at least, and up to this much more, so the two players' waits do not run out together. */
const TAKE_TURN = [22, 6];
/** A foot of the other this high (m) is a kick's, near or not (a joelhada's foot stays away), not a ginga step's. */
export const FOOT_UP = 0.5;

const FEET = (["foot_l", "foot_r"] as const).map((foot) => SENSED.indexOf(foot) * PER_POINT);

export class Turns {
  /** Whether the other has kicked since this player's last kick, and when this player kicks again anyway. */
  private answered: boolean;
  private waitUntil: number;

  constructor(
    readonly random: () => number,
    now: number,
    first: boolean,
  ) {
    this.answered = first;
    this.waitUntil = now + TAKE_TURN[0] + TAKE_TURN[1] * random();
  }

  /** Every control step, with what the player senses and its hips' height: a foot of the other up is its kick. */
  watch(s: Float64Array, hips: number) {
    if (FEET.some((at) => s[at + 6] && s[at + 1] + hips > FOOT_UP)) this.answered = true;
  }

  /** Whether it is the player's turn to kick. */
  mine(now: number) {
    return this.answered || now > this.waitUntil;
  }

  /** The player kicked: now it waits for the other's. */
  kicked(now: number) {
    this.answered = false;
    this.waitUntil = now + TAKE_TURN[0] + TAKE_TURN[1] * this.random();
  }
}
