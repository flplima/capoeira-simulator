// How a jogo between two scripted players goes: the same LiveGinga bodies and players the browser runs
// (src/sim/jogo.ts), without the rendering. Per toque, over several jogos: how often a body falls or loses its
// balance, how many kicks are thrown, and for each kick whether the kicking leg reached the other's head or
// trunk, whether the other was in an esquiva, and how near the leg came; and for each fall what the body was doing
// and whether the other had just touched it.
//
//   npx --yes tsx@4.19.2 scripts/measure-jogo.ts                       # 5 jogos of 60 s at 72, 90 and 120 bpm
//   npx --yes tsx@4.19.2 scripts/measure-jogo.ts --jogos 10 --seconds 60 --bpm 90
//
// The table goes to stderr and the counts, as JSON, to stdout.
import { readFile } from "node:fs/promises";
import load from "@mujoco/mujoco";
import { Jogo } from "../src/sim/jogo";
import { LiveGinga } from "../src/sim/simulation";
import type { LiveFiles } from "../src/sim/types";

const option = (name: string) => {
  const i = process.argv.indexOf(`--${name}`);
  return i < 0 ? undefined : process.argv[i + 1];
};
const JOGOS = Number(option("jogos")) || 5;
const SECONDS = Number(option("seconds")) || 60;
const BPMS = option("bpm")?.split(",").map(Number) ?? [72, 90, 120];
/** The other's head and trunk as spheres (m), and the kicking leg's thickness. */
const TARGETS: [string, number][] = [["head", 0.105], ["chest", 0.14], ["spine", 0.11], ["hips", 0.13]];
const LEG = 0.055;

const dir = new URL("../public/data/sim/ginga/", import.meta.url);
const read = (name: string) => readFile(new URL(name, dir));
const files: LiveFiles = {
  xml: (await read("humanoid.xml")).toString(),
  policy: JSON.parse((await read("policy.json")).toString()),
  weights: new Float32Array(new Uint8Array(await read("policy.bin")).buffer),
  reference: JSON.parse((await read("reference.json")).toString()),
};
const mujoco = await load();

/** A small seeded generator (mulberry32), so two runs play the same jogos. */
function seeded(seed: number) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** m between the kicking leg (knee to ankle, heel to toe) and the other's head and trunk; negative: through it. */
function gap(kicker: LiveGinga, other: LiveGinga) {
  const sites = kicker.data.site_xpos as Float64Array;
  const at = (name: string) => sites.subarray(3 * kicker.model.site(`${name}_${kicker.side}`).id).slice(0, 3);
  const geoms = other.data.geom_xpos as Float64Array;
  let nearest = Infinity;
  for (const [from, to] of [[at("knee"), at("ankle")], [at("heel"), at("toe")]]) {
    for (let k = 0; k <= 4; k++) {
      const point = from.map((x, i) => x + ((to[i] - x) * k) / 4);
      for (const [name, radius] of TARGETS) {
        const id = other.model.geom(name).id;
        nearest = Math.min(nearest, Math.hypot(point[0] - geoms[3 * id], point[1] - geoms[3 * id + 1], point[2] - geoms[3 * id + 2]) - radius - LEG);
      }
    }
  }
  return nearest;
}

const results: Record<number, Record<string, number>> = {};
for (const bpm of BPMS) {
  const count = { kicks: 0, hit: 0, dodged: 0, hitInDodge: 0, wide: 0, dodges: 0, falls: 0, touches: 0 };
  /** What the body that fell was doing, and whether the other had touched it in the last second. */
  const falls: Record<string, number> = {};
  for (let j = 0; j < JOGOS; j++) {
    const players: [LiveGinga, LiveGinga] = [new LiveGinga(mujoco, files), new LiveGinga(mujoco, files)];
    for (const g of players) g.bpm = bpm;
    const jogo = new Jogo(players, seeded(7 + j));
    const kick = [null, null] as ({ nearest: number; dodged: boolean } | null)[];
    const down = [false, false];
    const doing = ["ginga", "ginga"];
    let touched = -Infinity;
    let touching = false;
    for (let t = 0; t < SECONDS; t += players[0].controlDt) {
      jogo.update(players[0].controlDt, bpm, null);
      if (jogo.physics.touching && !touching) count.touches++;
      touching = jogo.physics.touching;
      if (touching) touched = t;
      players.forEach((g, p) => {
        const other = players[1 - p];
        const now = g.fallen || g.recover !== null;
        if (now && !down[p]) {
          count.falls++;
          const why = `${doing[p]}${t - touched < 1 ? ", touched" : ""}`;
          falls[why] = (falls[why] ?? 0) + 1;
        }
        down[p] = now;
        if (!now) doing[p] = (g.sinceRecover < 4 ? "just up, " : "") + (g.move ?? (g.sinceKick < 1 ? `after ${g.mover}` : Math.abs(g.nav.forward) + Math.abs(g.nav.turn) > 0.2 ? "walking" : "ginga"));
        const kicking = g.move !== null && g.move !== "esquiva";
        if (kicking) {
          kick[p] ??= { nearest: Infinity, dodged: false };
          kick[p]!.nearest = Math.min(kick[p]!.nearest, gap(g, other));
          kick[p]!.dodged ||= other.move === "esquiva";
        } else if (kick[p]) {
          const { nearest, dodged } = kick[p]!;
          count.kicks++;
          if (nearest < 0) count[dodged ? "hitInDodge" : "hit"]++;
          else count[dodged ? "dodged" : "wide"]++;
          kick[p] = null;
        }
      });
    }
    count.dodges += jogo.scripts[0].dodges + jogo.scripts[1].dodges;
    for (const g of players) g.dispose();
  }
  results[bpm] = count;
  const minutes = (JOGOS * SECONDS) / 60;
  console.error(
    `${bpm} bpm, ${minutes} min: ${count.kicks} kicks · ${count.hit} hit · ${count.hitInDodge} hit through an esquiva · ${count.dodged} dodged · ${count.wide} wide · ${count.dodges} esquivas asked · ${count.touches} touches · ${count.falls} falls`,
  );
  console.error(`  falls: ${Object.entries(falls).sort((a, b) => b[1] - a[1]).map(([why, n]) => `${n} ${why}`).join(" · ")}`);
}
console.log(JSON.stringify(results));
