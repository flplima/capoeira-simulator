import { readFile } from "node:fs/promises";
import { describe, expect, it } from "vitest";
import load from "@mujoco/mujoco";
import { Jogo } from "../src/sim/jogo";
import { APART } from "../src/sim/player";
import { requestNow } from "../src/sim/requests";
import { LiveGinga } from "../src/sim/simulation";
import type { Tell } from "../src/sim/tell";
import type { LiveFiles } from "../src/sim/types";

// Two bodies in the roda, each played by a scripted player that sees the other, or by the trained player network
// (src/sim/jogo.ts).

const dir = new URL("../public/data/sim/ginga/", import.meta.url);
const read = (name: string) => readFile(new URL(name, dir));

/** A jogo of two scripted players (reading a wind-up with `tell`, if given), or of two played by a trained network
 * (a file of the app's). */
async function jogo(bpm: number, player?: string, tell?: Tell) {
  const files: LiveFiles = {
    xml: (await read("humanoid.xml")).toString(),
    policy: JSON.parse((await read("policy.json")).toString()),
    weights: new Float32Array(new Uint8Array(await read("policy.bin")).buffer),
    reference: JSON.parse((await read("reference.json")).toString()),
  };
  const mujoco = await load();
  const players: [LiveGinga, LiveGinga] = [new LiveGinga(mujoco, files), new LiveGinga(mujoco, files)];
  for (const g of players) g.bpm = bpm;
  let seed = 3;
  const random = () => (seed = (seed * 16807) % 2147483647) / 2147483647;
  return new Jogo(players, random, player ? JSON.parse((await read(player)).toString()) : undefined, tell);
}

const hips = (g: LiveGinga) => Array.from((g.data.qpos as Float64Array).subarray(0, 3));
/** The way the hips face on the floor (x, z). */
const facing = (g: LiveGinga) => {
  const [w, x, y, z] = (g.data.qpos as Float64Array).subarray(3, 7);
  return [2 * (x * z + w * y), 1 - 2 * (x * x + y * y)];
};

describe("the jogo", () => {
  it("starts with the two players standing face to face, a kick's reach apart", async () => {
    const { players } = await jogo(90);
    const [a, b] = players.map(hips);
    const between = [b[0] - a[0], b[2] - a[2]];
    expect(Math.hypot(...between)).toBeGreaterThan(APART - 0.4);
    expect(Math.hypot(...between)).toBeLessThan(APART + 0.4);
    expect(a[1]).toBeGreaterThan(0.7);
    expect(b[1]).toBeGreaterThan(0.7);
    // Each one's hips point at the other, give or take the ginga's turn.
    const [fa, fb] = players.map(facing);
    expect(fa[0] * between[0] + fa[1] * between[1]).toBeGreaterThan(0);
    expect(fb[0] * between[0] + fb[1] * between[1]).toBeLessThan(0);
  });

  it("has both players kick, and a player who sees a kick coming ask for an esquiva", async () => {
    const game = await jogo(90);
    const dt = game.players[0].controlDt;
    for (let t = 0; t < 60; t += dt) game.update(dt, 90, null);
    const [first, second] = game.scripts;
    expect(first.kicks).toBeGreaterThan(0);
    expect(second.kicks).toBeGreaterThan(0);
    expect(first.dodges + second.dodges).toBeGreaterThan(0);
  }, 120_000);

  it.each([
    ["scripted", undefined],
    ["trained", "player.json"],
  ])("has the %s players take turns: both kick, and never start together", async (_, player) => {
    // Two kicks started together met in the air and toppled both bodies; one answers the other once it has seen it.
    const game = await jogo(120, player);
    const dt = game.players[0].controlDt;
    const DODGES = ["esquiva", "esquiva-baixa", "cocorinha"];
    const kicking = (g: LiveGinga) => g.move !== null && !DODGES.includes(g.move);
    const starts: number[][] = [[], []];
    const was = [false, false];
    for (let t = 0; t < 90; t += dt) {
      game.update(dt, 120, null);
      game.players.forEach((g, p) => {
        if (kicking(g) && !was[p]) starts[p].push(t);
        was[p] = kicking(g);
      });
    }
    expect(starts[0].length).toBeGreaterThan(0);
    expect(starts[1].length).toBeGreaterThan(0);
    const closest = Math.min(...starts[0].flatMap((a) => starts[1].map((b) => Math.abs(a - b))));
    expect(closest).toBeGreaterThan(1);
  }, 120_000);

  it("has a scripted player hold its own kick while it reads one of the other's coming in its wind-up", async () => {
    // A tell that reads a kick coming at every moment (its one layer has no weights, only the bias): neither
    // player ever gets its turn, so neither kicks.
    const always: Tell = { mean: [], std: [], threshold: 0.5, layers: [{ weight: [[], []], bias: [10, 1] }] };
    const game = await jogo(90, undefined, always);
    const dt = game.players[0].controlDt;
    for (let t = 0; t < 30; t += dt) game.update(dt, 90, null);
    expect(game.scripts[0].kicks + game.scripts[1].kicks).toBe(0);
    expect(game.players.every((g) => !g.fallen)).toBe(true);
  }, 120_000);

  it("is played by the trained network too: both kick, and a kick coming is answered with a dodge", async () => {
    const game = await jogo(90, "player.json");
    const dt = game.players[0].controlDt;
    for (let t = 0; t < 90; t += dt) game.update(dt, 90, null);
    const [first, second] = game.scripts;
    expect(first.kicks).toBeGreaterThan(0);
    expect(second.kicks).toBeGreaterThan(0);
    expect(first.dodges + second.dodges).toBeGreaterThan(0);
  }, 180_000);

  it("reads a kick in its wind-up with the early player: most dodges start before the other's foot is up", async () => {
    const game = await jogo(90, "player-early.json");
    const dt = game.players[0].controlDt;
    const DODGES = ["esquiva", "esquiva-baixa", "cocorinha"];
    const low = (g: LiveGinga) => g.duck !== null || (g.move !== null && DODGES.includes(g.move));
    /** The higher of a body's feet (m). */
    const foot = (g: LiveGinga) => Math.max(...["foot_l", "foot_r"].map((name) => (g.data.geom_xpos as Float64Array)[g.model.geom(name).id * 3 + 1]));
    const was = [false, false];
    let dodges = 0;
    let early = 0;
    for (let t = 0; t < 90; t += dt) {
      game.update(dt, 90, null);
      game.players.forEach((g, p) => {
        const now = low(g);
        if (now && !was[p]) {
          dodges++;
          // The scripted rule waits for a foot 0.5 m up; a dodge that starts under that read the kick coming.
          if (foot(game.players[1 - p]) < 0.5) early++;
        }
        was[p] = now;
      });
    }
    expect(dodges).toBeGreaterThan(3);
    expect(early / dodges).toBeGreaterThan(0.6);
  }, 180_000);

  it("dodges with a cocorinha away from the side the body is stepping to", async () => {
    const [g] = (await jogo(120)).players;
    const sides = (stepping: number) =>
      Array.from({ length: 32 }, (_, k) => {
        g.reset(k / 32);
        g.stepping = stepping;
        const side = requestNow(g, ["cocorinha"], "r")?.side;
        g.pending = null;
        return side;
      });
    expect(sides(0)).toContain("r");
    expect(sides(1)).not.toContain("r");
    expect(sides(1)).toContain("l");
  });

  it("moves a body in the shared physics as it moves alone, while the other is far", async () => {
    const game = await jogo(72);
    const [g, far] = game.players;
    const alone = new LiveGinga(g.mujoco, g.files);
    alone.bpm = g.bpm = far.bpm = 72;
    for (const [body, home] of [[g, [0, 0, 0]], [alone, [0, 0, 0]], [far, [10, 0, 0]]] as const) {
      body.home = [...home];
      body.reset(0.3);
    }
    let apart = 0;
    for (let k = 0; k < 150; k++) {
      alone.control();
      for (const body of game.players) body.aim();
      game.physics.step();
      for (const body of game.players) body.moveOn();
      const [a, b] = [alone.data.qpos as Float64Array, g.data.qpos as Float64Array];
      apart = Math.max(apart, ...a.map((x, i) => Math.abs(x - b[i])));
    }
    alone.dispose();
    expect(apart).toBeLessThan(1e-6);
  });

  it("has solid bodies: a bênção thrown from close lands on the other and moves it", async () => {
    const game = await jogo(90);
    const [kicker, other] = game.players;
    other.home = [0, 1.0 - APART / 2, Math.PI];
    other.reset(0.5);
    const start = hips(other);
    kicker.request("bencao");
    let touched = false;
    let moved = 0;
    for (let t = 0; t < 4; t += kicker.controlDt) {
      for (const g of game.players) g.aim();
      game.physics.step();
      for (const g of game.players) g.moveOn();
      touched ||= game.physics.touching;
      const now = hips(other);
      moved = Math.max(moved, Math.hypot(now[0] - start[0], now[2] - start[2]));
    }
    expect(touched).toBe(true);
    expect(moved).toBeGreaterThan(0.3);
  });
});
