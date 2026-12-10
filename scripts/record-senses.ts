// Record what each player senses of the other through jogos in physics, with what the other was really doing, for
// ml/tell.py to learn to read a kick in its wind-up from the bodies the app runs (the clips alone are cleaner than
// those, and a network taught on them sees kicks everywhere in a physics ginga).
//
//   npx --yes tsx@4.19.2 scripts/record-senses.ts out.bin --jogos 120 --player public/data/sim/ginga/player.json
//
// out.bin holds rows of 32-bit floats, one per decision (every third control step) and player: the jogo and player
// (jogo × 2 + player), whether the other is in a kick, the height of the other's left and right foot (m), then the
// player's sense of the other (src/sim/sense.ts).
import { readFile, writeFile } from "node:fs/promises";
import load from "@mujoco/mujoco";
import { Jogo } from "../src/sim/jogo";
import type { PlayerNet } from "../src/sim/learned";
import { Sense } from "../src/sim/sense";
import { LiveGinga } from "../src/sim/simulation";
import type { LiveFiles } from "../src/sim/types";

const option = (name: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i < 0 ? undefined : process.argv[i + 1];
};
const JOGOS = Number(option("jogos")) || 120;
const SECONDS = Number(option("seconds")) || 60;
/** The toques a jogo is drawn from, as ml/jogo_env.py TEMPOS. */
const TEMPOS = [66, 125];
/** Control steps between two rows, as the players decide (ml/jogo_env.py DECIDE). */
const EVERY = 3;
const DODGES = ["esquiva", "esquiva-baixa", "cocorinha"];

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
let seed = Number(option("seed")) || 11;
/** A small seeded generator (mulberry32), so a recording can be made again. */
const random = () => {
  seed = (seed + 0x6d2b79f5) | 0;
  let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
};

const rows: number[] = [];
let width = 0;
for (let n = 0; n < JOGOS; n++) {
  const bpm = TEMPOS[0] + (TEMPOS[1] - TEMPOS[0]) * random();
  const players: [LiveGinga, LiveGinga] = [new LiveGinga(mujoco, files), new LiveGinga(mujoco, files)];
  for (const g of players) g.bpm = bpm;
  const jogo = new Jogo(players, random, net);
  const senses = players.map((g, p) => new Sense(g, players[1 - p]));
  const feet = players.map((g) => ["foot_l", "foot_r"].map((name) => g.model.geom(name).id));
  const dt = players[0].controlDt;
  for (let step = 0; step * dt < SECONDS; step++) {
    jogo.update(dt, bpm, null);
    senses.forEach((sense, p) => {
      const seen = sense.observe();
      if (step % EVERY) return;
      const other = players[1 - p];
      const at = other.data.geom_xpos as Float64Array;
      const row = [n * 2 + p, +(other.move !== null && !DODGES.includes(other.move)), ...feet[1 - p].map((id) => at[id * 3 + 1]), ...seen];
      width = row.length;
      rows.push(...row);
    });
  }
  jogo.end(false);
  players[0].dispose();
  if ((n + 1) % 10 === 0) console.error(`${n + 1} jogos`);
}
await writeFile(process.argv[2], Buffer.from(new Float32Array(rows).buffer));
console.error(`${rows.length / width} rows of ${width} → ${process.argv[2]}`);
