import { afterEach, describe, expect, it, vi } from "vitest";
import { loadJogoConfig, resolvePlayerMode, syncPlayerModeUrl } from "../src/sim/loader";

describe("Jogo player mode loader", () => {
  afterEach(() => vi.unstubAllGlobals());

  it("resolves ?players= from the URL and defaults to early", () => {
    expect(resolvePlayerMode("")).toBe("early");
    expect(resolvePlayerMode("?players=unknown")).toBe("early");
    expect(resolvePlayerMode("?players=scripted")).toBe("scripted");
    expect(resolvePlayerMode("?players=learned")).toBe("learned");
    expect(resolvePlayerMode("?lang=pt&players=early")).toBe("early");
  });

  it("syncs ?players= in the URL while preserving other query parameters", () => {
    const replaceState = vi.fn();
    vi.stubGlobal("window", {
      location: { href: "https://example.test/capoeira/?lang=pt#top" },
      history: { replaceState },
    });

    syncPlayerModeUrl("learned");
    expect(replaceState).toHaveBeenLastCalledWith(null, "", "/capoeira/?lang=pt&players=learned#top");

    syncPlayerModeUrl("scripted");
    expect(replaceState).toHaveBeenLastCalledWith(null, "", "/capoeira/?lang=pt&players=scripted#top");

    syncPlayerModeUrl("early");
    expect(replaceState).toHaveBeenLastCalledWith(null, "", "/capoeira/?lang=pt#top");
  });

  it("loads the right JSON asset per mode and falls back safely on fetch error", async () => {
    const fetchMock = vi.fn(async (url: string) => ({
      ok: !url.includes("broken"),
      status: url.includes("broken") ? 404 : 200,
      json: async () => ({ loaded: url }),
    }));
    vi.stubGlobal("fetch", fetchMock);

    expect(await loadJogoConfig("/sim/", "scripted")).toEqual({ tell: { loaded: "/sim/tell.json" } });
    expect(await loadJogoConfig("/sim/", "learned")).toEqual({ net: { loaded: "/sim/player.json" } });
    expect(await loadJogoConfig("/sim/", "early")).toEqual({ net: { loaded: "/sim/player-early.json" } });
    expect(await loadJogoConfig("/broken/", "learned")).toEqual({});
  });
});
