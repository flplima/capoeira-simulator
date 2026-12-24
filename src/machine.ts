import { assign, emit, fromPromise, setup } from "xstate";
import { nextCameraView, type CameraView } from "./camera";
import { fetchText } from "./data/load";
import { loadTexts, type MovementText } from "./data/text";
import { OFFERED, type Offered } from "./offered";
import { MAX_BPM, MIN_BPM, TOQUES } from "./music/toques";
import type { PlayerMode } from "./sim/loader";
import { resolveUrlState } from "./urlState";

export const SPEEDS = [0.25, 0.5, 0.75, 1, 1.25] as const;
export const SLOW_SPEED = 0.5;

/** The info tabs: the ginga and what the app offers (src/offered.ts); each names public/data/movements/<id>.yaml. */
export type Topic = "ginga" | Offered["topic"];
export const TOPICS: Topic[] = ["ginga", ...OFFERED.map((o) => o.topic)];

interface Context {
  /** How to do each trained movement, for the info panel. */
  texts: Partial<Record<Topic, MovementText>>;
  /** The movement the info panel shows: the ginga, or the move last asked for. */
  topic: Topic;
  speed: number;
  /** Speed restored when leaving 0.5× slow motion (H). */
  normalSpeed: number;
  /** Berimbau toque and its tempo; the simulated ginga follows the tempo. */
  toque: string;
  bpm: number;
  /** Whether the berimbau is sounding. */
  music: boolean;
  /** Whether two players play each other on their own (the jogo), or one body does what the buttons ask. */
  jogo: boolean;
  /** Which AI drives the two players in Jogo mode (synced with ?players=). */
  playerMode: PlayerMode;
  /** Active camera preset on the 3D stage, and a counter that increments on each preset/reset request. */
  camera: CameraView;
  cameraNonce: number;
  /** Whether floor physics guides (ginga triangle, limb plumb lines, CoM & support polygon) are visible. */
  guides: boolean;
}

type Event =
  | { type: "TOGGLE_PLAY" }
  | { type: "SET_SPEED"; speed: number }
  | { type: "TOGGLE_SLOW" }
  | { type: "FASTER" }
  | { type: "SLOWER" }
  | { type: "STEP" }
  | { type: "SHOW"; topic: Topic }
  | { type: "SET_TOQUE"; id: string }
  | { type: "SET_BPM"; bpm: number }
  | { type: "TOGGLE_MUSIC" }
  | { type: "TOGGLE_JOGO" }
  | { type: "SET_PLAYER_MODE"; mode: PlayerMode }
  | { type: "SET_CAMERA"; view: CameraView }
  | { type: "CYCLE_CAMERA" }
  | { type: "TOGGLE_GUIDES" };

/** Commands for the animation loop, which owns the simulation. */
export type Emitted = { type: "step" };

const shiftSpeed = (speed: number, by: 1 | -1) => {
  const i = SPEEDS.findIndex((s) => s >= speed);
  return SPEEDS[Math.min(Math.max((i < 0 ? SPEEDS.length - 1 : i) + by, 0), SPEEDS.length - 1)];
};

export const capoeiraMachine = setup({
  types: {
    context: {} as Context,
    events: {} as Event,
    emitted: {} as Emitted,
  },
  actors: {
    // The texts are a nicety: the simulation runs without them.
    loadTexts: fromPromise(() => loadTexts(fetchText, TOPICS).catch(() => ({}))),
  },
}).createMachine({
  id: "capoeira",
  context: () => {
    const initial = resolveUrlState(typeof location !== "undefined" ? location.search : "");
    return {
      texts: {},
      topic: "ginga",
      speed: 1,
      normalSpeed: 1,
      toque: initial.toque,
      bpm: initial.bpm,
      music: false,
      jogo: initial.jogo,
      playerMode: initial.playerMode,
      camera: initial.camera,
      cameraNonce: initial.cameraNonce,
      guides: initial.guides,
    };
  },
  invoke: {
    src: "loadTexts",
    onDone: { actions: assign({ texts: ({ event }) => event.output }) },
  },
  initial: "playing",
  on: {
    SET_SPEED: {
      actions: assign(({ event, context }) => ({
        speed: event.speed,
        normalSpeed: event.speed === SLOW_SPEED ? context.normalSpeed : event.speed,
      })),
    },
    TOGGLE_SLOW: {
      actions: assign(({ context }) =>
        context.speed === SLOW_SPEED
          ? { speed: context.normalSpeed === SLOW_SPEED ? 1 : context.normalSpeed }
          : { speed: SLOW_SPEED, normalSpeed: context.speed },
      ),
    },
    FASTER: {
      actions: assign(({ context }) => {
        const speed = shiftSpeed(context.speed, 1);
        return { speed, normalSpeed: speed === SLOW_SPEED ? context.normalSpeed : speed };
      }),
    },
    SLOWER: {
      actions: assign(({ context }) => {
        const speed = shiftSpeed(context.speed, -1);
        return { speed, normalSpeed: speed === SLOW_SPEED ? context.normalSpeed : speed };
      }),
    },
    SHOW: { actions: assign({ topic: ({ event }) => event.topic }) },
    SET_TOQUE: {
      actions: assign(({ event, context }) => {
        const toque = TOQUES.find((t) => t.id === event.id);
        return toque ? { toque: toque.id, bpm: toque.bpm } : { toque: context.toque };
      }),
    },
    SET_BPM: { actions: assign({ bpm: ({ event }) => Math.round(Math.min(Math.max(event.bpm, MIN_BPM), MAX_BPM)) }) },
    TOGGLE_MUSIC: { actions: assign({ music: ({ context }) => !context.music }) },
    TOGGLE_JOGO: { actions: assign({ jogo: ({ context }) => !context.jogo }) },
    SET_PLAYER_MODE: { actions: assign({ playerMode: ({ event }) => event.mode }) },
    SET_CAMERA: {
      actions: assign({
        camera: ({ event }) => event.view,
        cameraNonce: ({ context }) => context.cameraNonce + 1,
      }),
    },
    CYCLE_CAMERA: {
      actions: assign({
        camera: ({ context }) => nextCameraView(context.camera),
        cameraNonce: ({ context }) => context.cameraNonce + 1,
      }),
    },
    TOGGLE_GUIDES: { actions: assign({ guides: ({ context }) => !context.guides }) },
    // Stepping is for studying a single moment, so it pauses.
    STEP: { target: ".paused", actions: emit({ type: "step" } as const) },
  },
  states: {
    playing: { on: { TOGGLE_PLAY: "paused" } },
    paused: { on: { TOGGLE_PLAY: "playing" } },
  },
});
