import { tempoInput } from "./observation";
import type { LiveGinga } from "./simulation";
import { look } from "./views";

// What a player perceives of the other, as a person in the roda would (port of ml/sense.py, without its noise):
// where the other's head, hands, hips and feet are and how they move, from its own body, only what its eyes
// can see, a moment late. The move the other chose is never told: it has to be read from the body.

export const SENSED = ["head", "hand_l", "hand_r", "hips", "foot_l", "foot_r"] as const;
/** Per point: position (3) and velocity (3) as the player's hips face (x left, y up, z forward), then whether it is seen. */
export const PER_POINT = 7;
/** s from the other moving to the player perceiving it. */
const DELAY = 0.2;
/** The eyes' field of view (rad), around the way the face points. */
const FIELD = (200 * Math.PI) / 180;

export class Sense {
  /** The points, then the tempo and the berimbau's beat (sine, cosine). */
  readonly out = new Float64Array(SENSED.length * PER_POINT + 3);
  private readonly theirs: number[];
  private readonly eye: number;
  private readonly lag: number;
  private seen: Float64Array[] = [];

  constructor(
    readonly me: LiveGinga,
    readonly other: LiveGinga,
  ) {
    this.theirs = SENSED.map((name) => look(other.model.geom(name), "id"));
    this.eye = look(me.model.geom("head"), "id");
    this.lag = Math.max(Math.round(DELAY / me.controlDt), 1);
  }

  reset() {
    this.seen = [];
  }

  /** Call once per control step. Points outside the field of view read zero, with their seen flag off. */
  observe() {
    const { me, other, out } = this;
    const world = other.data.geom_xpos as Float64Array;
    const now = new Float64Array(SENSED.length * 3);
    this.theirs.forEach((id, i) => now.set(world.subarray(3 * id, 3 * id + 3), 3 * i));
    this.seen.push(now);
    if (this.seen.length > this.lag + 1) this.seen.shift();
    const then = this.seen[0];
    const after = this.seen[Math.min(1, this.seen.length - 1)];
    const mine = me.data.geom_xpos as Float64Array;
    const [ex, ey, ez] = mine.subarray(3 * this.eye, 3 * this.eye + 3);
    const face = (me.data.xmat as Float64Array).subarray(9 * me.headId, 9 * me.headId + 9);
    const q = me.data.qpos as Float64Array;
    const yaw = Math.atan2(2 * (q[4] * q[6] + q[3] * q[5]), 1 - 2 * (q[4] * q[4] + q[5] * q[5]));
    const c = Math.cos(yaw);
    const s = Math.sin(yaw);
    const edge = Math.cos(FIELD / 2);
    for (let i = 0; i < SENSED.length; i++) {
      const [x, y, z] = after.subarray(3 * i, 3 * i + 3);
      const to = [x - ex, y - ey, z - ez];
      const cos = (to[0] * face[2] + to[1] * face[5] + to[2] * face[8]) / Math.max(Math.hypot(...to), 1e-9);
      const o = i * PER_POINT;
      if (cos < edge) {
        out.fill(0, o, o + PER_POINT);
        continue;
      }
      const [dx, dy, dz] = [x - q[0], y - q[1], z - q[2]];
      const [vx, vy, vz] = [0, 1, 2].map((k) => (after[3 * i + k] - then[3 * i + k]) / me.controlDt);
      out.set([c * dx - s * dz, dy, s * dx + c * dz, c * vx - s * vz, vy, s * vx + c * vz, 1], o);
    }
    const beat = (2 * Math.PI * me.time * me.bpm) / 60;
    out.set([tempoInput(me.bpm), Math.sin(beat), Math.cos(beat)], SENSED.length * PER_POINT);
    return out;
  }
}
