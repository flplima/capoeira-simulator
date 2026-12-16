import { OFFERED } from "../offered";
import { LearnedPlayer, type PlayerNet } from "./learned";
import { APART, ScriptedPlayer } from "./player";
import { settle } from "./balance";
import { reanchor } from "./choreography";
import { wrap } from "./math";
import type { Tell } from "./tell";
import { Together } from "./together";
import type { LiveGinga } from "./simulation";
import type { Move } from "./types";

// The jogo: two bodies face to face in the roda, solid to each other (together.ts), each played by a
// ScriptedPlayer that sees the other, or by a trained network (LearnedPlayer) when one is given.

/** How a player answers a kick, the first that fits the moment. */
const DODGES: Move[] = ["esquiva", "cocorinha"];
/** The second player's ginga runs half a cycle from the first's: one is the other's mirror image. */
const MIRROR = 0.5;
/** s after the bodies touch during which a player's ginga goes on from where the push left it (ml/env_reset.py roam). */
const FOLLOW = 0.5;

export class Jogo {
  readonly scripts: (ScriptedPlayer | LearnedPlayer)[];
  readonly physics: Together;
  private follow = 0;

  constructor(
    readonly players: [LiveGinga, LiveGinga],
    random: () => number = Math.random,
    net?: PlayerNet,
    tell?: Tell,
  ) {
    const kicks = OFFERED.flatMap((o) => (o.kind === "move" && !DODGES.includes(o.id as Move) && players[0].available(o.id) ? [o.id as Move] : []));
    players.forEach((g, p) => {
      g.home = [0, (p - 0.5) * APART, p * Math.PI];
      g.reset(wrap(players[0].phase + p * MIRROR));
    });
    this.physics = new Together(players);
    const moves = { kicks, dodges: DODGES };
    this.scripts = players.map((g, p) => (net ? new LearnedPlayer(g, players[1 - p], random, moves, net, p === 0) : new ScriptedPlayer(g, players[1 - p], random, moves, tell, p === 0)));
  }

  /** One control step of both bodies while paused. */
  stepOnce(barPhase: number | null = null) {
    this.players.forEach((g, p) => g.fallen && this.clear(g, this.players[1 - p]));
    for (const g of this.players) g.aim();
    this.physics.step();
    this.follow = this.physics.touching ? FOLLOW : this.follow - this.players[0].controlDt;
    this.players.forEach((g, p) => {
      if (this.follow > 0 && !g.busy) g.placement = reanchor(g);
      g.moveOn();
      settle(g, barPhase === null ? null : wrap(barPhase + p * MIRROR));
    });
    for (const script of this.scripts) script.think();
  }

  /** A body on the floor is stood up where it fell, a kick's reach from the other and facing it. */
  private clear(g: LiveGinga, other: LiveGinga) {
    const [mine, theirs] = [g.data.qpos as Float64Array, other.data.qpos as Float64Array];
    const away = [mine[0] - theirs[0], mine[2] - theirs[2]];
    const far = Math.hypot(...away) || 1;
    g.home = [theirs[0] + (away[0] / far) * APART, theirs[2] + (away[1] / far) * APART, Math.atan2(-away[0], -away[1])];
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
    this.physics.dispose();
  }

  /** Advance both bodies by real time, then let each player look and decide. */
  update(dt: number, bpm: number, barPhase: number | null) {
    const [steps] = this.players.map((g) => g.due(dt, bpm));
    for (let n = steps; n > 0; n--) this.stepOnce(barPhase);
  }
}
