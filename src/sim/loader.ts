import type { MainModule } from "@mujoco/mujoco";
import type { PlayerNet } from "./learned";
import { LiveGinga } from "./simulation";
import type { Tell } from "./tell";
import type { LiveFiles, Simulation } from "./types";

export type PlayerMode = "early" | "learned" | "scripted";
export const PLAYER_MODES: readonly PlayerMode[] = ["early", "learned", "scripted"];

/** The trained players the URL can ask for (?players=), and the file each is in. */
const PLAYERS: Record<Exclude<PlayerMode, "scripted">, string> = {
  learned: "player.json",
  early: "player-early.json",
};

/** Resolve the initial Jogo player mode from `?players=`, defaulting to early-reading trained AI. */
export function resolvePlayerMode(search: string): PlayerMode {
  const value = new URLSearchParams(search).get("players");
  return value === "scripted" || value === "learned" || value === "early" ? value : "early";
}

/** Keep the URL's `?players=` query parameter in sync without adding history entries. */
export function syncPlayerModeUrl(mode: PlayerMode) {
  if (typeof window === "undefined") return;
  const url = new URL(window.location.href);
  if (mode === "early") url.searchParams.delete("players");
  else url.searchParams.set("players", mode);
  window.history.replaceState(null, "", url.pathname + url.search + url.hash);
}

async function fetchJson<T>(url: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: ${r.status}`);
  return r.json() as Promise<T>;
}

/** Load the trained player network (`learned` | `early`) or the scripted wind-up tell (`scripted`). */
export async function loadJogoConfig(dir: string, mode: PlayerMode): Promise<{ net?: PlayerNet; tell?: Tell }> {
  try {
    if (mode !== "scripted") return { net: await fetchJson<PlayerNet>(`${dir}${PLAYERS[mode]}`) };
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
