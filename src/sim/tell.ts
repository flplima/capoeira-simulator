import type { Side } from "./types";

// A small network that reads a kick of the other in its wind-up (ml/tell.py), from what a player senses alone: that
// one is coming, and with which leg, 0.6 to 0.9 s before its foot leaves the floor.

export type Layer = { weight: number[][]; bias: number[] };

export type Tell = { mean: number[]; std: number[]; threshold: number; layers: Layer[] };

/** A network's output for its inputs: ELU between its layers. */
export const forward = (layers: Layer[], inputs: number[]) =>
  layers.reduce((x, { weight, bias }, l) => {
    const last = l === layers.length - 1;
    return weight.map((row, o) => {
      const sum = row.reduce((total, w, i) => total + w * x[i], bias[o]);
      return !last && sum < 0 ? Math.expm1(sum) : sum;
    });
  }, inputs);

/** The leg a kick of the other is coming with, as the tell reads it in what the player senses; null if none is. */
export function told(tell: Tell, sensed: Float64Array): Side | null {
  const [word, right] = forward(
    tell.layers,
    Array.from(sensed, (v, i) => (v - tell.mean[i]) / tell.std[i]),
  );
  return word > Math.log(tell.threshold / (1 - tell.threshold)) ? (right > 0 ? "r" : "l") : null;
}
