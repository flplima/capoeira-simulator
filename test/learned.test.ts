import { describe, expect, it, vi } from "vitest";
import { LearnedPlayer, type PlayerNet } from "../src/sim/learned";
import { PER_POINT, SENSED } from "../src/sim/sense";
import type { LiveGinga } from "../src/sim/simulation";
import type { Move } from "../src/sim/types";

const HIPS = SENSED.indexOf("hips") * PER_POINT;

function fakeBody(network: string, overrides: Partial<LiveGinga> = {}) {
  const qpos = new Float64Array(40);
  qpos[1] = 0.85;
  qpos[3] = 1;
  return {
    time: 10,
    phase: 0.25,
    mode: "ginga",
    controlDt: 0.03,
    busy: false,
    move: null,
    pending: null,
    duck: null,
    sinceKick: 10,
    sinceRecover: 10,
    placement: [0, 0, 0],
    network,
    nav: { forward: 0, side: 0, turn: 0, orbit: false },
    model: { geom: () => ({ id: 0, delete: () => {} }) },
    data: { qpos },
    request: vi.fn(() => true),
    notify: vi.fn(),
    ...overrides,
  } as unknown as LiveGinga;
}

/** A minimal PlayerNet that always outputs a fixed choice logit and walk vector. */
function fixedNet(choiceIdx: number, walk: [number, number, number], alwaysTell = false): PlayerNet {
  const choices = ["ginga", "duck", "esquiva:l", "esquiva:r", "martelo"];
  const n = choices.length + 3;
  const obsSize = SENSED.length * PER_POINT + 8;
  const bias = Array.from({ length: n }, (_, i) => {
    if (i < choices.length) return i === choiceIdx ? 10 : -10;
    return walk[i - choices.length];
  });
  return {
    choices,
    kicks: ["martelo"],
    mean: new Array(obsSize).fill(0),
    std: new Array(obsSize).fill(1),
    clip: 10,
    layers: [{ weight: Array.from({ length: n }, () => new Array(obsSize).fill(0)), bias }],
    rules: { decide: 1, rest: 2, still: 1.5, lifted: 0.45, turn: 3.5, again: 7, pace: 0.35 },
    tell: alwaysTell ? { mean: new Array(SENSED.length * PER_POINT).fill(0), std: new Array(SENSED.length * PER_POINT).fill(1), threshold: 0.5, layers: [{ weight: [new Array(SENSED.length * PER_POINT).fill(0), new Array(SENSED.length * PER_POINT).fill(0)], bias: [10, 1] }] } : undefined,
  };
}

function withSense(player: LearnedPlayer, otherHips: [number, number, number], seen = 1) {
  const s = new Float64Array(SENSED.length * PER_POINT);
  s[HIPS] = otherHips[0];
  s[HIPS + 1] = otherHips[1];
  s[HIPS + 2] = otherHips[2];
  s[HIPS + 6] = seen;
  vi.spyOn(player.sense, "observe").mockReturnValue(s);
}

describe("LearnedPlayer safety guards", () => {
  const moves = { kicks: ["martelo"] as Move[], dodges: ["esquiva", "cocorinha"] as Move[] };

  it("waits until the ginga network is back in charge before walking", () => {
    const me = fakeBody("kicks");
    const other = fakeBody("ginga");
    const player = new LearnedPlayer(me, other, () => 0.5, moves, fixedNet(0, [1, 0.5, 0.2]));
    withSense(player, [0, 0, 2.2]);

    player.think();
    expect(me.nav).toMatchObject({ forward: 0, side: 0, turn: 0 });

    (me as unknown as { network: string }).network = "ginga";
    player.think();
    expect(me.nav.forward).toBeGreaterThan(0);
    expect(me.nav.side).toBeGreaterThan(0);
  });

  it("clamps forward walk to <= 0 when already within close range (< 1.84 m)", () => {
    const me = fakeBody("ginga");
    const other = fakeBody("ginga");
    const player = new LearnedPlayer(me, other, () => 0.5, moves, fixedNet(0, [1, 0.8, 0.3]));
    withSense(player, [0, 0, 1.6]);

    player.think();
    expect(me.nav.forward).toBe(0);
    expect(me.nav.side).toBeGreaterThan(0);
  });

  it("keeps extra room and steps gently back when Early AI is within close kick range", () => {
    const me = fakeBody("ginga");
    const other = fakeBody("ginga");
    const net = fixedNet(0, [1, 0.2, 0], true);
    // Tell network is installed (Early AI) but not currently firing on a kick.
    net.tell!.layers[0].bias = [-10, 1];
    const player = new LearnedPlayer(me, other, () => 0.5, moves, net);
    // Between STEP_BACK (1.88) and CLOSE_EARLY (1.94): forward clamped to 0.
    withSense(player, [0, 0, 1.9]);
    player.think();
    expect(me.nav.forward).toBe(0);

    // Below STEP_BACK (1.88): steps gently backward.
    withSense(player, [0, 0, 1.8]);
    player.think();
    expect(me.nav.forward).toBeLessThan(0);
  });

  it("does not trigger a tell-based dodge or kick while the partner is down on the floor", () => {
    const me = fakeBody("ginga");
    const other = fakeBody("ginga");
    const player = new LearnedPlayer(me, other, () => 0.5, moves, fixedNet(4, [0, 0, 0], true));
    // Partner's hips are 0.65 m below mine -> 0.85 - 0.65 = 0.20 m (< DOWN 0.55 m).
    withSense(player, [0, -0.65, 1.9]);

    player.think();
    expect(player.dodges).toBe(0);
    expect(me.duck).toBeNull();
    expect(me.request).not.toHaveBeenCalled();
  });
});
