import { describe, expect, it, vi } from "vitest";
import { ScriptedPlayer } from "../src/sim/player";
import { PER_POINT, SENSED } from "../src/sim/sense";
import type { LiveGinga } from "../src/sim/simulation";
import type { Move } from "../src/sim/types";

const HIPS = SENSED.indexOf("hips") * PER_POINT;
const FOOT_R = SENSED.indexOf("foot_r") * PER_POINT;

function fakeBody(network: string, overrides: Partial<LiveGinga> = {}) {
  const qpos = new Float64Array(40);
  qpos[1] = 0.85;
  qpos[3] = 1;
  return {
    time: 20,
    phase: 0.25,
    mode: "ginga",
    controlDt: 0.03,
    busy: false,
    move: null,
    pending: null,
    duck: null,
    sinceKick: 2.1,
    sinceRecover: 10,
    placement: [0, 0, 0],
    network,
    nav: { forward: 0, side: 0, turn: 0, orbit: false },
    model: { geom: () => ({ id: 0, delete: () => {} }) },
    data: { qpos },
    files: { reference: { duck: { times: [0.45, 0.4, 0.7] } } },
    request: vi.fn(() => true),
    notify: vi.fn(),
    ...overrides,
  } as unknown as LiveGinga;
}

function withSense(player: ScriptedPlayer, hips: [number, number, number], footR?: [number, number, number]) {
  const s = new Float64Array(SENSED.length * PER_POINT);
  s[HIPS] = hips[0];
  s[HIPS + 1] = hips[1];
  s[HIPS + 2] = hips[2];
  s[HIPS + 6] = 1;
  if (footR) {
    s[FOOT_R] = footR[0];
    s[FOOT_R + 1] = footR[1];
    s[FOOT_R + 2] = footR[2];
    s[FOOT_R + 6] = 1;
  }
  vi.spyOn(player.sense, "observe").mockReturnValue(s);
}

describe("ScriptedPlayer safety guards", () => {
  const moves = { kicks: ["ponteira"] as Move[], dodges: ["esquiva", "cocorinha"] as Move[] };

  it("does not walk or request a kick while a move network is still handing back to ginga", () => {
    const me = fakeBody("esquiva", { time: 20, sinceKick: 2.1 });
    const other = fakeBody("ginga");
    const player = new ScriptedPlayer(me, other, () => 0, moves, undefined, true);
    withSense(player, [0, 0, 1.84]);

    // Step 2 s during esquiva handback: neither walks nor accumulates settle time for a kick.
    for (let i = 0; i < 70; i++) {
      me.time += me.controlDt;
      player.think();
    }
    expect(me.nav).toMatchObject({ forward: 0, side: 0, turn: 0 });
    expect(me.request).not.toHaveBeenCalled();

    // Hand back to ginga: must still stand still for STILL (1.5 s) before requesting a kick.
    (me as unknown as { network: string }).network = "ginga";
    for (let i = 0; i < 20; i++) {
      me.time += me.controlDt;
      player.think();
    }
    expect(me.request).not.toHaveBeenCalled();

    for (let i = 0; i < 40; i++) {
      me.time += me.controlDt;
      player.think();
    }
    expect(me.request).toHaveBeenCalledWith("ponteira");
  });

  it("does not dodge when the partner is down on the floor", () => {
    const me = fakeBody("ginga", { time: 20, sinceKick: 5 });
    const other = fakeBody("ginga");
    const player = new ScriptedPlayer(me, other, () => 0.5, moves, undefined, true);
    // Partner hips at 0.25 m (< DOWN 0.55), even if their foot flicks up to 0.70 m.
    withSense(player, [0, -0.6, 1.4], [0, -0.15, 1.2]);

    player.think();
    expect(player.dodges).toBe(0);
    expect(me.duck).toBeNull();
  });
});
