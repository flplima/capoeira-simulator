import { sinking } from "./floor";
import { smoothstep, yawOf } from "./math";
import type { LiveGinga } from "./simulation";

// A duck in the ginga (ml/env_choreo.py: Choreography.duck and ducked): the body folds where it is and comes back
// up, knees first and arms towards the face, while the feet keep stepping, so unlike an esquiva it can start at any moment of the ginga.

/** How deep a player ducks under a kick, as a share of the whole duck (training practises 0.5 to 1): 9 of the 9
 * whole ducks that toppled a body in 720 jogos stood at this depth, and fell again at 0.8 in 2 of 9. */
const DODGE = 0.7;

/** Duck now (depth: how far, 1 the whole duck). False while another move is under way, or without the duck's numbers. */
export function duck(g: LiveGinga, depth = DODGE) {
  if (g.busy || !g.files.reference.duck) return false;
  g.duck = { t: 0, depth };
  g.notify();
  return true;
}

/** Fold a ginga pose, in place, as far as the duck is t seconds in: the hips drop until the lowest foot is on the floor. */
export function ducked(g: LiveGinga, q: number[], t: number) {
  const { fold, trunk, chest, drop, back, guard, guarded, times, legs, spine, arms } = g.files.reference.duck!;
  const [down, hold, up] = times;
  const w = g.duck!.depth * smoothstep(t / down) * smoothstep((down + hold + up - t) / up);
  const yaw = yawOf(q[3], q[4], q[5], q[6]);
  q[0] -= back * w * Math.sin(yaw);
  q[2] -= back * w * Math.cos(yaw);
  for (const [hip, knee, ankle] of legs) {
    q[hip] += fold * w;
    q[knee] += 2 * fold * w;
    q[ankle] -= fold * w;
  }
  q[spine[0]] += trunk * w * w;
  q[spine[1]] += chest * w * w;
  q[spine[2]] -= chest * w * w;
  for (const arm of arms) arm.forEach((joint, i) => (q[joint] += guarded * w * (guard[i] - q[joint])));
  q[1] -= drop * w;
  q[1] += sinking(g, q);
}

/** Move the duck on by dt; it ends once the body is back up. */
export function advanceDuck(g: LiveGinga, dt: number) {
  if (!g.duck) return;
  g.duck.t += dt;
  const [down, hold, up] = g.files.reference.duck!.times;
  if (g.duck.t >= down + hold + up) {
    g.duck = null;
    g.notify();
  }
}
