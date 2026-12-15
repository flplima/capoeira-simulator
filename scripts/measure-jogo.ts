// How a jogo between two players goes (scripted, or trained with --player): the same LiveGinga bodies and players the browser runs
// (src/sim/jogo.ts), without the rendering. Per toque, over several jogos: how often a body falls or loses its
// balance, how many kicks are thrown, and for each kick whether the kicking leg reached the other's head or
// trunk, whether the other was in an esquiva, and how near the leg came; and for each fall what the body was doing
// and whether the other had just touched it. Then the numbers ml/roda_stats.py reads from videos of real rodas,
// seen from a camera at the side: how far apart the hips are in its picture (players one behind the other read
// nearer than they are, as in the videos) and on the floor, how often the players change sides, how much of the
// time one of them is low, and how fast the hips move.
//
//   npx --yes tsx@4.19.2 scripts/measure-jogo.ts                       # 5 jogos of 60 s at 72, 90 and 120 bpm
//   npx --yes tsx@4.19.2 scripts/measure-jogo.ts --jogos 10 --seconds 60 --bpm 90
//   npx --yes tsx@4.19.2 scripts/measure-jogo.ts --player ml/runs/player_taught1/player.json   # a trained player (ml/export_player.py) in the scripted one's place
//   npx --yes tsx@4.19.2 scripts/measure-jogo.ts --tell public/data/sim/ginga/tell.json   # scripted players that read a wind-up
//   npx --yes tsx@4.19.2 scripts/measure-jogo.ts --apart 1.65         # scripted players that keep another distance (m between the hips)
//
// The table goes to stderr and the counts, as JSON, to stdout.
import { readFile } from "node:fs/promises";
import load from "@mujoco/mujoco";
import { Jogo } from "../src/sim/jogo";
import type { PlayerNet } from "../src/sim/learned";
import { LiveGinga } from "../src/sim/simulation";
import type { Tell } from "../src/sim/tell";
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
/** As in ml/roda_stats.py: a head under this share of its standing height is low; s on the new sides for a change of sides. */
const LOW = 0.65;
const SIDE_HOLD = 0.5;
const percentile = (sorted: number[], p: number) => sorted[Math.min(Math.floor((p / 100) * sorted.length), sorted.length - 1)] ?? NaN;

const dir = new URL("../public/data/sim/ginga/", import.meta.url);
const read = (name: string) => readFile(new URL(name, dir));
const files: LiveFiles = {
  xml: (await read("humanoid.xml")).toString(),
  policy: JSON.parse((await read("policy.json")).toString()),
  weights: new Float32Array(new Uint8Array(await read("policy.bin")).buffer),
  reference: JSON.parse((await read("reference.json")).toString()),
};
const net: PlayerNet | undefined = option("player") ? JSON.parse((await readFile(option("player")!)).toString()) : undefined;
/** The scripted players read a kick in its wind-up with this tell (tell.ts): a tell file, or a player file holding one. */
const tellFile = option("tell") ? JSON.parse((await readFile(option("tell")!)).toString()) : undefined;
const tell: Tell | undefined = tellFile?.tell ?? tellFile;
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

const DODGES = new Set<string>(["esquiva", "cocorinha"]);
const results: Record<number, Record<string, unknown>> = {};
for (const bpm of BPMS) {
  const count = { kicks: 0, hit: 0, dodged: 0, hitInDodge: 0, wide: 0, dodges: 0, falls: 0, touches: 0 };
  /** What the body that fell was doing, and whether the other had touched it in the last second. */
  const falls: Record<string, number> = {};
  /** How each kind of kick ended. */
  const byKick: Record<string, Record<"hit" | "hitInDodge" | "dodged" | "wide", number>> = {};
  const [apart, seen, speeds, heads]: number[][] = [[], [], [], []];
  let sideChanges = 0;
  for (let j = 0; j < JOGOS; j++) {
    const players: [LiveGinga, LiveGinga] = [new LiveGinga(mujoco, files), new LiveGinga(mujoco, files)];
    for (const g of players) g.bpm = bpm;
    const jogo = new Jogo(players, seeded(7 + j), net, tell);
    if (option("apart")) for (const s of jogo.scripts) if ("apart" in s) s.apart = Number(option("apart"));
    const kick = [null, null] as ({ move: string; nearest: number; dodged: boolean } | null)[];
    const down = [false, false];
    const doing = ["ginga", "ginga"];
    let touched = -Infinity;
    let touching = false;
    const head = players.map((g) => 3 * g.model.geom("head").id + 1);
    const side = { now: 0, candidate: 0, held: 0 };
    for (let t = 0; t < SECONDS; t += players[0].controlDt) {
      jogo.update(players[0].controlDt, bpm, null);
      if (jogo.physics.touching && !touching) count.touches++;
      touching = jogo.physics.touching;
      if (touching) touched = t;
      const [a, b] = players.map((g) => g.data.qpos as Float64Array);
      apart.push(Math.hypot(a[0] - b[0], a[2] - b[2]));
      seen.push(Math.hypot(a[2] - b[2], a[1] - b[1]));
      players.forEach((g, p) => {
        const v = g.data.qvel as Float64Array;
        speeds.push(Math.hypot(v[0], v[2]));
        heads.push((g.data.geom_xpos as Float64Array)[head[p]]);
      });
      const where = Math.sign(a[2] - b[2]);
      side.held = where === side.candidate ? side.held + players[0].controlDt : 0;
      side.candidate = where;
      if (where && side.held >= SIDE_HOLD && where !== side.now) {
        if (side.now) sideChanges++;
        side.now = where;
      }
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
        const kicking = g.move !== null && !DODGES.has(g.move);
        if (kicking) {
          kick[p] ??= { move: g.move!, nearest: Infinity, dodged: false };
          kick[p]!.nearest = Math.min(kick[p]!.nearest, gap(g, other));
          kick[p]!.dodged ||= other.duck !== null || (other.move !== null && DODGES.has(other.move));
        } else if (kick[p]) {
          const { move, nearest, dodged } = kick[p]!;
          const how = nearest < 0 ? (dodged ? "hitInDodge" : "hit") : dodged ? "dodged" : "wide";
          count.kicks++;
          count[how]++;
          (byKick[move] ??= { hit: 0, hitInDodge: 0, dodged: 0, wide: 0 })[how]++;
          kick[p] = null;
        }
      });
    }
    count.dodges += jogo.scripts[0].dodges + jogo.scripts[1].dodges;
    // The jogo frees the second body and the two-body physics; the first body is freed here.
    jogo.end(false);
    players[0].dispose();
  }
  const minutes = (JOGOS * SECONDS) / 60;
  const standing = percentile([...heads].sort((x, y) => x - y), 90);
  let low = 0;
  for (let i = 0; i < heads.length; i += 2) if (Math.min(heads[i], heads[i + 1]) < LOW * standing) low++;
  apart.sort((x, y) => x - y);
  seen.sort((x, y) => x - y);
  speeds.sort((x, y) => x - y);
  const round = (x: number) => Math.round(100 * x) / 100;
  const roda = {
    apart10: round(percentile(apart, 10)), apart50: round(percentile(apart, 50)), apart90: round(percentile(apart, 90)),
    seen10: round(percentile(seen, 10)), seen50: round(percentile(seen, 50)), seen90: round(percentile(seen, 90)),
    sideChangesAMinute: round(sideChanges / minutes), kicksAMinute: round(count.kicks / minutes), low: round((2 * low) / heads.length),
    speed50: round(percentile(speeds, 50)), speed90: round(percentile(speeds, 90)),
  };
  results[bpm] = { ...count, ...roda, byKick };
  console.error(
    `${bpm} bpm, ${minutes} min: ${count.kicks} kicks · ${count.hit} hit · ${count.hitInDodge} hit through an esquiva · ${count.dodged} dodged · ${count.wide} wide · ${count.dodges} esquivas asked · ${count.touches} touches · ${count.falls} falls`,
  );
  console.error(`  by kick (hit · hit through an esquiva · dodged · wide): ${Object.entries(byKick).map(([move, n]) => `${move} ${n.hit} · ${n.hitInDodge} · ${n.dodged} · ${n.wide}`).join(", ")}`);
  console.error(`  falls: ${Object.entries(falls).sort((a, b) => b[1] - a[1]).map(([why, n]) => `${n} ${why}`).join(" · ")}`);
  console.error(
    `  as in a video: apart ${roda.seen10} / ${roda.seen50} / ${roda.seen90} m in the picture (10 %, median, 90 %), ${roda.apart10} / ${roda.apart50} / ${roda.apart90} m on the floor · ${roda.sideChangesAMinute} changes of side a minute · ${roda.kicksAMinute} kicks a minute · someone low ${Math.round(100 * roda.low)} % of the time · hips at ${roda.speed50} m/s (median), ${roda.speed90} (90 %)`,
  );
}
console.log(JSON.stringify(results));
