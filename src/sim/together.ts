import type { MainModule, MjData, MjModel } from "@mujoco/mujoco";
import type { LiveGinga } from "./simulation";

// Two bodies in one physics: each LiveGinga keeps its own model, in which it looks, decides and finds its feet on
// the floor exactly as it was trained, alone. The simulation step itself runs here, in one model that holds both
// bodies, so they are solid to each other: a kick that lands pushes the other, and the kicker feels it. Every
// control step the two states and joint targets are copied in, the physics steps, and the states are copied back.

/** What the second body's parts are called in the shared model. */
const PREFIX = "b_";

/** The body's model with a second body beside it (ml/roda.py: two_bodies). */
export function twoBodies(xml: string) {
  const prefixed = (part: string) => part.replace(/\b(name|joint)="/g, `$1="${PREFIX}`);
  const body = xml.slice(xml.indexOf('<body name="hips"'), xml.indexOf("</worldbody>"));
  const actuators = xml.slice(xml.indexOf("<actuator>") + "<actuator>".length, xml.indexOf("</actuator>"));
  return xml.replace("</worldbody>", `${prefixed(body)}</worldbody>`).replace("</actuator>", `${prefixed(actuators)}</actuator>`);
}

export class Together {
  readonly model: MjModel;
  readonly data: MjData;
  private readonly mujoco: MainModule;
  /** Whether the two bodies touched each other during the last step. */
  touching = false;

  constructor(readonly players: [LiveGinga, LiveGinga]) {
    this.mujoco = players[0].mujoco;
    this.model = this.mujoco.MjModel.from_xml_string(twoBodies(players[0].files.xml));
    this.data = new this.mujoco.MjData(this.model);
  }

  dispose() {
    this.data.delete();
    this.model.delete();
  }

  /** One control step of both bodies, from the joint targets each has set in its own simulation. */
  step() {
    const { mujoco, model: m, data: d, players } = this;
    players.forEach((g, p) => {
      const own = g.model;
      (d.qpos as Float64Array).set(g.data.qpos as Float64Array, p * own.nq);
      (d.qvel as Float64Array).set(g.data.qvel as Float64Array, p * own.nv);
      (d.ctrl as Float64Array).set(g.data.ctrl as Float64Array, p * own.nu);
      // Pushes on the body, and the arms' strength (floor.brace changes it in the body's own model).
      (d.xfrc_applied as Float64Array).set((g.data.xfrc_applied as Float64Array).subarray(6), 6 * (1 + p * (own.nbody - 1)));
      for (const key of ["actuator_gainprm", "actuator_biasprm", "actuator_forcerange"] as const) {
        const from = own[key] as Float64Array;
        (m[key] as Float64Array).set(from, p * from.length);
      }
    });
    this.touching = false;
    const steps = players[0].files.policy.frameSkip;
    let before: [Float64Array, Float64Array] = [d.qpos as Float64Array, d.qvel as Float64Array];
    for (let k = 0; k < steps; k++) {
      if (k === steps - 1) before = [(d.qpos as Float64Array).slice(), (d.qvel as Float64Array).slice()];
      mujoco.mj_step(m, d);
      this.touching ||= this.touch();
    }
    // Each body's own data ends as mj_step leaves it, as in training (ml/env.py): the new state, with the positions,
    // contacts and the rest worked out at the state before the last substep. Worked out at the new state instead,
    // what the networks saw was a substep ahead of what they learned on, and bodies fell in the jogo where alone they
    // stood (three falls in 360 jogos, replayed alone from the same state: exp/fork-fall.ts).
    players.forEach((g, p) => {
      const own = g.model;
      const [q, v] = [[p * own.nq, (p + 1) * own.nq], [p * own.nv, (p + 1) * own.nv]];
      (g.data.qpos as Float64Array).set(before[0].subarray(q[0], q[1]));
      (g.data.qvel as Float64Array).set(before[1].subarray(v[0], v[1]));
      mujoco.mj_forward(own, g.data);
      (g.data.qpos as Float64Array).set((d.qpos as Float64Array).subarray(q[0], q[1]));
      (g.data.qvel as Float64Array).set((d.qvel as Float64Array).subarray(v[0], v[1]));
    });
  }

  /** Whether a part of one body is against a part of the other. The floor is geom 0, then the first body's geoms,
   * then the second's. */
  private touch() {
    const second = this.players[0].model.ngeom;
    const list = this.data.contact;
    let found = false;
    for (let i = 0; i < this.data.ncon; i++) {
      const c = list.get(i)!;
      const [a, b] = [Math.min(c.geom1, c.geom2), Math.max(c.geom1, c.geom2)];
      c.delete();
      if (a > 0 && a < second && b >= second) found = true;
    }
    list.delete();
    return found;
  }
}
