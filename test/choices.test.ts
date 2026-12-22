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
}

const VALID_ENTRIES: Record<"l" | "r", Set<number>> = {
  l: new Set([0.4, 0.45, 0.5]),
  r: new Set([0.9, 0.95, 0]),
};

describe("exported move choices", () => {
  const ref = JSON.parse(readFileSync(new URL("../public/data/sim/ginga/reference.json", import.meta.url), "utf8")) as {
    choices: ReferenceChoices;
  };
  const { tempos, bins, moves } = ref.choices;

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
});
