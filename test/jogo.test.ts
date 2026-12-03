import { readFile } from "node:fs/promises";
import { describe, expect, it } from "vitest";
import load from "@mujoco/mujoco";
import { Jogo } from "../src/sim/jogo";
import { APART } from "../src/sim/player";
import { LiveGinga } from "../src/sim/simulation";
import type { LiveFiles } from "../src/sim/types";

// Two bodies in the roda, each played by a scripted player that sees the other (src/sim/jogo.ts).

const dir = new URL("../public/data/sim/ginga/", import.meta.url);
const read = (name: string) => readFile(new URL(name, dir));

async function jogo(bpm: number) {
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
  return new Jogo(players, random);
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
