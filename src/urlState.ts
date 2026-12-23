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
}

const isCameraView = (value: string | null): value is CameraView => value !== null && (CAMERA_VIEWS as readonly string[]).includes(value);

/** Parse shareable URL parameters (`?mode=`, `?players=`, `?toque=`, `?bpm=`, `?cam=`) with safe defaults. */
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
  return {
    jogo,
    playerMode,
    toque: toque.id,
    bpm,
    camera,
    cameraNonce: camera === "3/4" ? 0 : 1,
  };
}
