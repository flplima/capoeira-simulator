import { BEATS_PER_BAR, type Stroke, type Toque } from "./toques";

/** Visual energy and dominant stroke at a point in the toque's four-beat bar. */
export interface BeatPulse {
  /** Normalized intensity in [0, 1]. */
  energy: number;
  /** Dominant berimbau stroke currently ringing, or null while quiet. */
  stroke: Stroke | null;
}

const STROKE_STYLE: Record<Stroke, { gain: number; decay: number }> = {
  dong: { gain: 1, decay: 4.5 },
  ding: { gain: 0.85, decay: 5.5 },
  chiado: { gain: 0.42, decay: 11 },
};

/**
 * Computes the visual pulse envelope for a toque at `barPhase` ∈ [0, 1).
 * Pure and allocation-light so `useFrame` can drive the 3D roda ring and brand mark with zero React re-renders.
 */
export function toquePulse(toque: Toque, barPhase: number | null): BeatPulse {
  if (barPhase === null || !Number.isFinite(barPhase)) return { energy: 0, stroke: null };
  const wrapped = ((barPhase % 1) + 1) % 1;
  const beat = wrapped * BEATS_PER_BAR;
  let energy = 0;
  let stroke: Stroke | null = null;
  for (const event of toque.pattern) {
    const dt = (((beat - event.beat) % BEATS_PER_BAR) + BEATS_PER_BAR) % BEATS_PER_BAR;
    const { gain, decay } = STROKE_STYLE[event.stroke];
    const level = gain * Math.exp(-dt * decay);
    if (level > energy) {
      energy = level;
      stroke = event.stroke;
    }
  }
  return energy > 0.01 ? { energy, stroke } : { energy: 0, stroke: null };
}

/**
 * Index into `toque.pattern` of the currently ringing stroke at `barPhase` ∈ [0, 1), or -1 during a rest/pause.
 * Used by the live toque rhythm strip so DOM updates happen only when the active stroke index changes.
 */
export function activeStrokeIndex(toque: Toque, barPhase: number | null): number {
  if (barPhase === null || !Number.isFinite(barPhase)) return -1;
  const wrapped = ((barPhase % 1) + 1) % 1;
  const beat = wrapped * BEATS_PER_BAR;
  let bestIdx = -1;
  let bestLevel = 0.08;
  for (let i = 0; i < toque.pattern.length; i++) {
    const event = toque.pattern[i];
    const dt = (((beat - event.beat) % BEATS_PER_BAR) + BEATS_PER_BAR) % BEATS_PER_BAR;
    const { gain, decay } = STROKE_STYLE[event.stroke];
    const level = gain * Math.exp(-dt * decay);
    if (level > bestLevel) {
      bestLevel = level;
      bestIdx = i;
    }
  }
  return bestIdx;
}
