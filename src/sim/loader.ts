import type { MainModule } from "@mujoco/mujoco";
import type { PlayerNet } from "./learned";
import { LiveGinga } from "./simulation";
import type { Tell } from "./tell";
import type { LiveFiles, Simulation } from "./types";

/** The trained players the URL can ask for (?players=), and the file each is in. */
const PLAYERS: Record<string, string> = { learned: "player.json", early: "player-early.json" };

async function fetchJson<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json() as Promise<T>;
}

/** Load the optional trained player network (?players=learned|early) or the scripted wind-up tell. */
export async function loadJogoConfig(dir: string, search: string): Promise<{ net?: PlayerNet; tell?: Tell }> {
  const file = PLAYERS[new URLSearchParams(search).get("players") ?? ""];
  try {
    if (file) return { net: await fetchJson<PlayerNet>(`${dir}${file}`) };
    return { tell: await fetchJson<Tell>(`${dir}tell.json`) };
  } catch {
    return {};
  }
}

export async function fetchLiveFiles(dir: string): Promise<LiveFiles> {
  const get = (name: string) =>
    fetch(`${dir}${name}`).then((r) => {
      if (!r.ok) throw new Error(`${name}: ${r.status}`);
      return r;
    });
  const [xml, policy, weights, reference] = await Promise.all([
    get("humanoid.xml").then((r) => r.text()),
    get("policy.json").then((r) => r.json()),
    get("policy.bin").then((r) => r.arrayBuffer()),
    get("reference.json").then((r) => r.json()),
  ]);
  return { xml, policy, weights: new Float32Array(weights), reference };
}

let engine: Promise<MainModule> | null = null;

/** The WebAssembly engine (10 MB, compiled once per page); call early to have it ready. */
export function loadEngine(): Promise<MainModule> {
  engine ??= Promise.all([import("@mujoco/mujoco"), import("@mujoco/mujoco/mujoco.wasm?url")]).then(([{ default: load }, wasm]) =>
    load({ locateFile: (path: string) => (path.endsWith(".wasm") ? wasm.default : path) }),
  );
  return engine;
}

/** Load the engine and the trained ginga (browser only; tests build a LiveGinga directly). */
export async function loadLive(sim: Simulation): Promise<LiveGinga> {
  const [mujoco, files] = await Promise.all([loadEngine(), fetchLiveFiles(sim.dir)]);
  return new LiveGinga(mujoco, files);
}
