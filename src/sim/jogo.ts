import { OFFERED } from "../offered";
import { APART, ScriptedPlayer } from "./player";
import { wrap } from "./math";
import type { LiveGinga } from "./simulation";
import type { Move } from "./types";

// The jogo: two bodies face to face in the roda, each simulated on its own (they don't push each other yet)
// and each played by a ScriptedPlayer that sees the other.

const DODGE: Move = "esquiva";
/** The second player's ginga runs half a cycle from the first's: one is the other's mirror image. */
const MIRROR = 0.5;

export class Jogo {
  readonly scripts: [ScriptedPlayer, ScriptedPlayer];

  constructor(
    readonly players: [LiveGinga, LiveGinga],
    random: () => number = Math.random,
  ) {
    const kicks = OFFERED.flatMap((o) => (o.kind === "move" && o.id !== DODGE && o.id !== "cocorinha" && players[0].available(o.id) ? [o.id as Move] : []));
    players.forEach((g, p) => {
      g.home = [0, (p - 0.5) * APART, p * Math.PI];
      g.reset(wrap(players[0].phase + p * MIRROR));
    });
    this.scripts = [new ScriptedPlayer(players[0], players[1], random, { kicks, dodge: DODGE }), new ScriptedPlayer(players[1], players[0], random, { kicks, dodge: DODGE })];
  }

  /** One control step of both bodies while paused. */
  stepOnce() {
    for (const g of this.players) g.stepOnce();
    for (const script of this.scripts) script.think();
  }

  /** The second player leaves and is freed; the first goes back to the middle of the roda (unless it is gone too). */
  end(restore: boolean) {
    const [first, second] = this.players;
    if (restore) {
      Object.assign(first.nav, { forward: 0, turn: 0 });
      first.home = [0, 0, 0];
      first.reset(first.phase);
    }
    second.dispose();
  }

  /** Advance both bodies by real time, then let each player look and decide. */
  update(dt: number, bpm: number, barPhase: number | null) {
    const before = this.players[0].time;
    this.players.forEach((g, p) => g.update(dt, bpm, barPhase === null ? null : wrap(barPhase + p * MIRROR)));
    if (this.players[0].time !== before) for (const script of this.scripts) script.think();
  }
}
