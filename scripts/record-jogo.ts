// Record a jogo's bodies for an offline render (ml/viz_jogo.py): the same LiveGinga bodies and players the browser
// runs, without the rendering. Both bodies' poses go to a JSON file, 15 times a second.
//
//   npx --yes tsx@4.19.2 scripts/record-jogo.ts out.json                                  # 60 s at 90 bpm, scripted players
//   npx --yes tsx@4.19.2 scripts/record-jogo.ts out.json --seconds 120 --bpm 72 --seed 3 --player public/data/sim/ginga/player.json
import { readFile, writeFile } from "node:fs/promises";
import load from "@mujoco/mujoco";
import { Jogo } from "../src/sim/jogo";
import type { PlayerNet } from "../src/sim/learned";
import { LiveGinga } from "../src/sim/simulation";
import type { LiveFiles } from "../src/sim/types";

const option = (name: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i < 0 ? undefined : process.argv[i + 1];
};
const SECONDS = Number(option("seconds")) || 60;
const BPM = Number(option("bpm")) || 90;
/** Control steps between two recorded frames (0.03 s each: 15 frames a second). */
const EVERY = 2;

const dir = new URL("../public/data/sim/ginga/", import.meta.url);
const read = (name: string) => readFile(new URL(name, dir));
const files: LiveFiles = {
  xml: (await read("humanoid.xml")).toString(),
  policy: JSON.parse((await read("policy.json")).toString()),
  weights: new Float32Array(new Uint8Array(await read("policy.bin")).buffer),
  reference: JSON.parse((await read("reference.json")).toString()),
};
const net: PlayerNet | undefined = option("player") ? JSON.parse((await readFile(option("player")!)).toString()) : undefined;
const mujoco = await load();
let seed = Number(option("seed")) || 7;
/** A small seeded generator (mulberry32), so a recording can be made again. */
const random = () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};
const players: [LiveGinga, LiveGinga] = [new LiveGinga(mujoco, files), new LiveGinga(mujoco, files)];
for (const g of players) g.bpm = BPM;
const jogo = new Jogo(players, random, net);
const dt = players[0].controlDt;
const frames: number[][] = [];
for (let step = 0; step * dt < SECONDS; step++) {
  jogo.update(dt, BPM, null);
  if (step % EVERY === 0) frames.push(players.flatMap((g) => Array.from(g.data.qpos as Float64Array, (x) => Math.round(x * 1e4) / 1e4)));
}
await writeFile(process.argv[2], JSON.stringify({ fps: 1 / (dt * EVERY), bpm: BPM, frames }));
console.error(`${frames.length} frames → ${process.argv[2]}`);
