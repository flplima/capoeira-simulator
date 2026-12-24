import { createActor } from "xstate";
import { describe, expect, it } from "vitest";
import { capoeiraMachine, SLOW_SPEED } from "../src/machine";
import { activeStrokeIndex, toquePulse } from "../src/music/pulse";
import { BEATS_PER_BAR, TOQUES } from "../src/music/toques";

describe("toquePulse", () => {
  const angola = TOQUES.find((q) => q.id === "angola")!;
  const saoBentoGrande = TOQUES.find((q) => q.id === "sao-bento-grande")!;

  it("returns zero energy when phase is null or non-finite", () => {
    expect(toquePulse(angola, null)).toEqual({ energy: 0, stroke: null });
    expect(toquePulse(angola, Number.NaN)).toEqual({ energy: 0, stroke: null });
  });

  it("peaks on each toque stroke with dong strongest and chiado lightest", () => {
    const chiado = toquePulse(angola, 0 / BEATS_PER_BAR);
    const dong = toquePulse(angola, 1 / BEATS_PER_BAR);
    const ding = toquePulse(angola, 2 / BEATS_PER_BAR);
    const pausa = toquePulse(angola, 3.75 / BEATS_PER_BAR);

    expect(chiado.stroke).toBe("chiado");
    expect(dong.stroke).toBe("dong");
    expect(ding.stroke).toBe("ding");
    expect(dong.energy).toBeCloseTo(1, 5);
    expect(ding.energy).toBeGreaterThan(chiado.energy);
    expect(dong.energy).toBeGreaterThan(ding.energy);
    expect(pausa.energy).toBeLessThan(0.05);
  });

  it("distinguishes São Bento Grande's beat-3 dong from Angola's pausa", () => {
    const angolaBeat3 = toquePulse(angola, 3 / BEATS_PER_BAR);
    const sbgBeat3 = toquePulse(saoBentoGrande, 3 / BEATS_PER_BAR);
    expect(sbgBeat3.stroke).toBe("dong");
    expect(sbgBeat3.energy).toBeCloseTo(1, 5);
    expect(angolaBeat3.energy).toBeLessThan(0.05);
  });

  it("wraps negative and >1 phases cleanly", () => {
    const wrapped = toquePulse(angola, 1 + 1 / BEATS_PER_BAR);
    const neg = toquePulse(angola, -3 / BEATS_PER_BAR);
    expect(wrapped.energy).toBeCloseTo(1, 5);
    expect(neg.energy).toBeCloseTo(1, 5);
  });
});

describe("activeStrokeIndex", () => {
  const angola = TOQUES.find((q) => q.id === "angola")!;
  const saoBentoGrande = TOQUES.find((q) => q.id === "sao-bento-grande")!;

  it("returns -1 when phase is null, non-finite, or in a quiet rest", () => {
    expect(activeStrokeIndex(angola, null)).toBe(-1);
    expect(activeStrokeIndex(angola, Number.NaN)).toBe(-1);
    expect(activeStrokeIndex(angola, 3.75 / BEATS_PER_BAR)).toBe(-1);
  });

  it("identifies each stroke index in the bar across Angola and São Bento Grande", () => {
    expect(activeStrokeIndex(angola, 0 / BEATS_PER_BAR)).toBe(0);
    expect(activeStrokeIndex(angola, 0.5 / BEATS_PER_BAR)).toBe(1);
    expect(activeStrokeIndex(angola, 1 / BEATS_PER_BAR)).toBe(2);
    expect(activeStrokeIndex(angola, 2 / BEATS_PER_BAR)).toBe(3);
    expect(activeStrokeIndex(saoBentoGrande, 3 / BEATS_PER_BAR)).toBe(4);
  });
});

describe("slow-motion toggle (TOGGLE_SLOW)", () => {
  it("toggles between 0.5x and the previous normal speed", () => {
    const actor = createActor(capoeiraMachine).start();
    expect(actor.getSnapshot().context.speed).toBe(1);

    actor.send({ type: "TOGGLE_SLOW" });
    expect(actor.getSnapshot().context.speed).toBe(SLOW_SPEED);

    actor.send({ type: "TOGGLE_SLOW" });
    expect(actor.getSnapshot().context.speed).toBe(1);

    actor.send({ type: "SET_SPEED", speed: 1.25 });
    actor.send({ type: "TOGGLE_SLOW" });
    expect(actor.getSnapshot().context.speed).toBe(SLOW_SPEED);
    actor.send({ type: "TOGGLE_SLOW" });
    expect(actor.getSnapshot().context.speed).toBe(1.25);

    actor.stop();
  });
});
