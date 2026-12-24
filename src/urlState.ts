import { CAMERA_VIEWS, type CameraView } from "./camera";
import { DEFAULT_TOQUE, MAX_BPM, MIN_BPM, TOQUES } from "./music/toques";
import { resolvePlayerMode, type PlayerMode } from "./sim/loader";

export interface InitialAppState {
  jogo: boolean;
  playerMode: PlayerMode;
  toque: string;
  bpm: number;
  camera: CameraView;
  cameraNonce: number;
  guides: boolean;
}

const isCameraView = (value: string | null): value is CameraView => value !== null && (CAMERA_VIEWS as readonly string[]).includes(value);

/** Parse shareable URL parameters (`?mode=`, `?players=`, `?toque=`, `?bpm=`, `?cam=`, `?guides=`) with safe defaults. */
export function resolveUrlState(search: string): InitialAppState {
  const params = new URLSearchParams(search);
  const mode = params.get("mode");
  const jogo = mode === "solo" ? false : true;
  const playerMode = resolvePlayerMode(search);
  const toqueParam = params.get("toque");
  const toque = TOQUES.find((q) => q.id === toqueParam) ?? DEFAULT_TOQUE;
  const rawBpm = params.get("bpm");
  const parsedBpm = rawBpm !== null && rawBpm.trim() !== "" ? Number(rawBpm) : Number.NaN;
  const bpm = Number.isFinite(parsedBpm) ? Math.round(Math.min(Math.max(parsedBpm, MIN_BPM), MAX_BPM)) : toque.bpm;
  const camParam = params.get("cam") ?? params.get("camera");
  const camera: CameraView = isCameraView(camParam) ? camParam : "3/4";
  const guidesParam = params.get("guides");
  const guides = guidesParam !== "0" && guidesParam !== "false";
  return {
    jogo,
    playerMode,
    toque: toque.id,
    bpm,
    camera,
    cameraNonce: camera === "3/4" ? 0 : 1,
    guides,
  };
}

/** Keep shareable URL query parameters synced with app state without adding history entries; defaults are omitted. */
export function syncUrlState(state: Omit<InitialAppState, "cameraNonce">) {
  if (typeof window === "undefined") return;
  const url = new URL(window.location.href);
  const setOrDelete = (key: string, value: string | null) => {
    if (value === null) url.searchParams.delete(key);
    else url.searchParams.set(key, value);
  };
  const toque = TOQUES.find((q) => q.id === state.toque) ?? DEFAULT_TOQUE;
  setOrDelete("mode", state.jogo ? null : "solo");
  setOrDelete("players", !state.jogo || state.playerMode === "early" ? null : state.playerMode);
  setOrDelete("toque", toque.id === DEFAULT_TOQUE.id ? null : toque.id);
  setOrDelete("bpm", state.bpm === toque.bpm ? null : String(state.bpm));
  url.searchParams.delete("camera");
  setOrDelete("cam", state.camera === "3/4" ? null : state.camera);
  setOrDelete("guides", state.guides ? null : "0");
  const next = url.pathname + url.search + url.hash;
  const current = window.location.pathname + window.location.search + window.location.hash;
  if (next !== current) window.history.replaceState(null, "", next);
}
