import { duck } from "./duck";
import { wrap } from "./math";
import { requestNow } from "./requests";
import { PER_POINT, SENSED, Sense } from "./sense";
import type { LiveGinga } from "./simulation";
import { forward, type Layer, type Tell, told } from "./tell";
import { Turns } from "./turns";
import type { Move, Side } from "./types";

// A player that is a trained network (ml/teach_player.py, ml/train_player.py) in the place of the scripted one:
// the same sense of the other, then what its own body is doing, go in; a choice (go on in the ginga, duck, an
// esquiva to a side, a kick) and where the ginga walks come out. The body's rules are the jogo's the network
// learned in (ml/jogo_env.py), with its numbers (PlayerNet.rules).

export interface PlayerNet {
  /** What the network chooses from: "ginga", "duck", "esquiva:l", "esquiva:r", then the kicks. */
  choices: string[];
  kicks: string[];
  mean: number[];
  std: number[];
  clip: number;
  layers: Layer[];
  /** Control steps between two decisions; s of ginga before a move; s still before a kick; m a foot of the other is
   * off the floor at; s the other's turn lasts after its foot was up, and after the player's own kick; the share of the
   * ginga's fastest walk the player uses. */
  rules: { decide: number; rest: number; still: number; lifted: number; turn: number; again: number; pace: number };
  /** A network that reads a kick of the other in its wind-up (ml/tell.py), from the sense alone: that one is coming,
   * and with the right leg. The player dodges on its word, before the foot is up. */
  tell?: Tell;
}

const HIPS = SENSED.indexOf("hips") * PER_POINT;
const FEET = (["l", "r"] as Side[]).map((side) => SENSED.indexOf(`foot_${side}`) * PER_POINT);
/** The other's hips this low (m) are on the floor: no dodge or kick until it is up. */
const DOWN = 0.55;
/** Closest distance (m) the learned player walks forward to (matches ScriptedPlayer.apart and jogo_env.KEEP[0]). */
const CLOSE = 1.84;
/** Early AI dodges in the wind-up (sometimes falling back to a stationary duck), so it keeps a little more room. */
const CLOSE_EARLY = 1.94;
const STEP_BACK = 1.88;

export class LearnedPlayer {
  readonly sense: Sense;
  kicks = 0;
  dodges = 0;
  private since: number;
  private turn: number;
  private wind: { move: Move; left: number } | null = null;
  private wasKicking = false;
  private steps = 0;
  private walk = [0, 0, 0];
  private readonly turns: Turns;

  constructor(
    readonly me: LiveGinga,
    other: LiveGinga,
    readonly random: () => number,
    readonly moves: { kicks: Move[]; dodges: Move[] },
    readonly net: PlayerNet,
    first = true,
  ) {
    this.sense = new Sense(me, other);
    this.since = net.rules.rest;
    this.turn = net.rules.turn - net.rules.again * random();
    this.turns = new Turns(random, me.time, first);
  }

  private isKick(move: string | null | undefined) {
    return !!move && this.net.kicks.includes(move);
  }

  /** Once per control step: look, remember whose turn it is, decide every few steps, then stand still or walk. */
  think() {
    const { me } = this;
    const { rules } = this.net;
    const s = this.sense.observe();
    const waiting = this.isKick(me.pending?.move);
    const kicking = this.isKick(me.move);
    this.since = me.busy && !waiting ? 0 : this.since + me.controlDt;
    const hips = (me.data.qpos as Float64Array)[1];
    this.turn = FEET.some((at) => s[at + 6] && s[at + 1] + hips > rules.lifted) ? 0 : this.turn + me.controlDt;
    if (this.wasKicking && !kicking) this.turn = rules.turn - rules.again;
    this.turns.watch(s, hips);
    this.wasKicking = kicking;
    if (this.steps++ % rules.decide === 0) this.decide(s, kicking, waiting);
    Object.assign(me.nav, { forward: 0, side: 0, turn: 0 });
    if (this.wind) {
      this.wind.left -= me.controlDt;
      if (this.wind.left > 0) return;
      const { move } = this.wind;
      this.wind = null;
      if (me.request(move)) {
        this.kicks++;
        this.turns.kicked(me.time);
      }
    } else if (!me.busy && this.since >= rules.rest && me.network === "ginga") {
      // Walking on the way back from a move (before handback to ginga) topples the body.
      let [forward, side, turn] = this.walk;
      if (s[HIPS + 6]) {
        const apart = Math.hypot(s[HIPS], s[HIPS + 2]);
        const limit = this.net.tell ? CLOSE_EARLY : CLOSE;
        if (apart < limit) forward = Math.min(forward, 0);
        if (this.net.tell && apart < STEP_BACK) forward = Math.min(forward, -rules.pace * 0.6);
      }
      Object.assign(me.nav, { forward, side, turn });
    }
  }

  /** The network's choice for this moment, and what the body's rules make of it. */
  private decide(s: Float64Array, kicking: boolean, waiting: boolean) {
    const { me, net } = this;
    const { rules } = net;
    const dodging = me.duck !== null || (me.move !== null && this.moves.dodges.includes(me.move));
    const angle = 2 * Math.PI * wrap(me.phase);
    const own = [+kicking, +dodging, +waiting, +(this.wind !== null), Math.min(this.since, rules.rest) / rules.rest, Math.min(this.turn, rules.turn) / rules.turn, Math.sin(angle), Math.cos(angle)];
    const x = forward(
      net.layers,
      [...s, ...own].map((v, i) => Math.min(Math.max((v - net.mean[i]) / net.std[i], -net.clip), net.clip)),
    );
    const n = net.choices.length;
    this.walk = x.slice(n).map((v) => rules.pace * Math.min(Math.max(v, -1), 1));
    const top = Math.max(...x.slice(0, n));
    const odds = x.slice(0, n).map((v) => Math.exp(v - top));
    let draw = this.random() * odds.reduce((a, b) => a + b);
    const hips = (me.data.qpos as Float64Array)[1];
    const otherUp = !!s[HIPS + 6] && s[HIPS + 1] + hips > DOWN;
    const coming = dodging || !otherUp ? null : this.told(s);
    const choice = coming ? `esquiva:${coming}` : (net.choices[odds.findIndex((p) => (draw -= p) < 0)] ?? net.choices[0]);
    let held = this.wind !== null || waiting;
    if (held && !this.isKick(choice)) {
      // A kick is held until it starts: any other choice gives it up.
      this.wind = null;
      if (waiting) {
        me.pending = null;
        me.notify();
      }
      held = false;
    }
    if (choice === "ginga" || this.since < rules.rest || held || me.busy) return;
    // A kick waits for the player's turn (turns.ts): the network chooses its kicks without one.
    if (this.isKick(choice)) {
      if (otherUp && this.turns.mine(me.time)) this.wind = { move: choice as Move, left: rules.still };
    } else if (otherUp && ((choice !== "duck" && requestNow(me, this.moves.dodges, choice.slice(-1) as Side)) || duck(me))) this.dodges++;
  }

  /** The leg a kick of the other is coming with, as the tell network reads it in what the player senses. */
  private told(s: Float64Array): Side | null {
    return this.net.tell ? told(this.net.tell, s) : null;
  }
}
