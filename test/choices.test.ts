import { readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import type { Side } from "../src/sim/types";

interface EntryChoice {
  side: Side;
  entry: number;
  quality: number;
}

interface ReferenceChoices {
  tempos: number[];
  bins: number;
  moves: Record<string, EntryChoice[][]>;
  now?: Record<string, Record<Side, number>[][]>;
}

const VALID_ENTRIES: Record<"l" | "r", Set<number>> = {
  l: new Set([0.4, 0.45, 0.5]),
  r: new Set([0.9, 0.95, 0]),
};

describe("exported move choices", () => {
  const ref = JSON.parse(readFileSync(new URL("../public/data/sim/ginga/reference.json", import.meta.url), "utf8")) as {
    choices: ReferenceChoices;
  };
  const { tempos, bins, moves, now } = ref.choices;

  it("keeps every scheduled entry on or before its base (no stale late entries)", () => {
    for (const [move, rows] of Object.entries(moves)) {
      expect(rows, `${move} tempo rows`).toHaveLength(tempos.length);
      rows.forEach((row, t) => {
        expect(row, `${move} @ ${tempos[t]} bpm`).toHaveLength(bins);
        row.forEach((choice, bin) => {
          expect(
            VALID_ENTRIES[choice.side].has(choice.entry),
            `${move} @ ${tempos[t]} bpm bin ${bin}: ${choice.side}@${choice.entry} is outside [-0.1, 0.0] of its base`,
          ).toBe(true);
          expect(choice.quality).toBeGreaterThan(0);
        });
      });
    }
  });

  it("blocks the fragile left cocorinha immediate-dodge bins at 78 and 114 bpm", () => {
    const cocorinha = now?.cocorinha;
    expect(cocorinha).toBeDefined();
    const row78 = tempos.indexOf(78);
    const row114 = tempos.indexOf(114);
    expect(cocorinha![row78][6].l).toBe(0);
    expect(cocorinha![row114][7].l).toBe(0);
    expect(cocorinha![row114][8].l).toBe(0);
  });

  it("uses stable left-leg joelhada entries (0.40/0.45) at 114 and 130 bpm", () => {
    for (const bpm of [114, 130]) {
      const row = moves.joelhada[tempos.indexOf(bpm)];
      for (const choice of row) {
        expect(choice.side).toBe("l");
        expect([0.4, 0.45]).toContain(choice.entry);
      }
    }
  });
});
