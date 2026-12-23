import { describe, expect, it, vi } from "vitest";
import { DEFAULT_TOQUE, MAX_BPM, MIN_BPM } from "../src/music/toques";
import { Playback } from "../src/playback";
import type { LiveGinga } from "../src/sim/simulation";
import { resolveUrlState } from "../src/urlState";

describe("resolveUrlState", () => {
  it("uses sensible defaults when the query string is empty or invalid", () => {
    expect(resolveUrlState("")).toEqual({
      jogo: true,
      playerMode: "early",
      toque: DEFAULT_TOQUE.id,
      bpm: DEFAULT_TOQUE.bpm,
      camera: "3/4",
      cameraNonce: 0,
    });
    expect(resolveUrlState("?mode=unknown&toque=nope&bpm=abc&cam=mars&players=bogus")).toEqual({
      jogo: true,
      playerMode: "early",
      toque: DEFAULT_TOQUE.id,
      bpm: DEFAULT_TOQUE.bpm,
      camera: "3/4",
      cameraNonce: 0,
    });
  });

  it("parses solo mode, toque, clamped bpm, player mode, and camera preset", () => {
    expect(resolveUrlState("?mode=solo&toque=angola&cam=side&players=scripted")).toEqual({
      jogo: false,
      playerMode: "scripted",
      toque: "angola",
      bpm: 72,
      camera: "side",
      cameraNonce: 1,
    });
    expect(resolveUrlState("?toque=sao-bento-grande&bpm=500&camera=top").bpm).toBe(MAX_BPM);
    expect(resolveUrlState("?bpm=10").bpm).toBe(MIN_BPM);
    expect(resolveUrlState("?bpm=96&cam=top")).toMatchObject({ bpm: 96, camera: "top", cameraNonce: 1 });
  });
});

describe("Playback solo helpers", () => {
  it("exposes orbiting state and applies a horizontal shove only in 1-player mode", () => {
    const playback = new Playback();
    expect(playback.orbiting).toBe(false);
    expect(playback.shove()).toBe(false);

    const push = vi.fn();
    const fakeSim = {
      nav: { forward: 0, side: 0, turn: 0, orbit: true },
      subscribe: () => () => {},
      push,
    } as unknown as LiveGinga;

    playback.sim = fakeSim;
    expect(playback.orbiting).toBe(true);
    expect(playback.shove()).toBe(true);
    expect(push).toHaveBeenCalledTimes(1);
    const [fx, fz] = push.mock.calls[0];
    expect(Math.hypot(fx, fz)).toBeCloseTo(240, 5);
  });
});
