import { describe, expect, it } from "vitest";
import { PER_POINT, SENSED } from "../src/sim/sense";
import { FOOT_UP, Turns } from "../src/sim/turns";

function senseWithFoot(height: number, hips: number, seen = 1) {
  const s = new Float64Array(SENSED.length * PER_POINT);
  const at = SENSED.indexOf("foot_r") * PER_POINT;
  s[at + 1] = height - hips;
  s[at + 6] = seen;
  return s;
}

describe("Turns", () => {
  it("alternates turns once the other player's foot clears FOOT_UP", () => {
    const a = new Turns(() => 0, 0, true);
    const b = new Turns(() => 0, 0, false);

    expect(a.mine(0)).toBe(true);
    expect(b.mine(0)).toBe(false);

    a.kicked(1);
    expect(a.mine(1)).toBe(false);

    // Low step does not count as a kick.
    b.watch(senseWithFoot(FOOT_UP - 0.05, 0.85), 0.85);
    expect(b.mine(2)).toBe(false);

    // Foot clearing FOOT_UP hands the turn over immediately.
    b.watch(senseWithFoot(FOOT_UP + 0.05, 0.85), 0.85);
    expect(b.mine(2)).toBe(true);
  });

  it("does not time out while the other player is still circling and settling (prevents simultaneous kicks)", () => {
    const t = new Turns(() => 0, 0, true);
    t.kicked(36);

    // At 15–20 s after a kick, a calmly circling/settling partner (PACE=0.35, STILL=1.5) may just be starting its kick.
    expect(t.mine(51.5)).toBe(false);
    expect(t.mine(56)).toBe(false);

    // Only after a real stall (> 22 s) does the safety timeout allow kicking again.
    expect(t.mine(58.1)).toBe(true);
  });
});
