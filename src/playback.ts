import type { Jogo } from "./sim/jogo";
import type { LiveGinga } from "./sim/simulation";

/** What the live simulation is doing, for the UI: loading, failed to load, gingando, waiting to kick, kicking, down. */
export type LiveMode = "loading" | "failed" | "ginga" | "waiting" | "kick" | "down";

/** Active move, maneuver, or duck identifier for a body, or "" while in the ginga. */
function activeId(live: LiveGinga | null): string {
  if (!live) return "";
  return live.move ?? live.maneuver?.type ?? (live.duck ? "duck" : "");
}

/** The live simulation the stage runs, once its engine and networks have loaded. */
export class Playback {
  private live: LiveGinga | null = null;
  private failure: string | null = null;
  private game: Jogo | null = null;
  private listeners = new Set<() => void>();
  private unsubscribe: (() => void) | null = null;
  private unsubscribePartner: (() => void) | null = null;

  get sim() {
    return this.live;
  }

  set sim(live: LiveGinga | null) {
    this.unsubscribe?.();
    this.live = live;
    this.unsubscribe = live ? live.subscribe(() => this.emit()) : null;
    this.emit();
  }

  /** The jogo under way: a second body in the roda, and the two players. */
  get jogo() {
    return this.game;
  }

  set jogo(jogo: Jogo | null) {
    this.unsubscribePartner?.();
    this.game = jogo;
    this.unsubscribePartner = jogo ? jogo.players[1].subscribe(() => this.emit()) : null;
    this.emit();
  }

  /** Why the simulation didn't load, if it didn't. */
  get error() {
    return this.failure;
  }

  set error(message: string | null) {
    this.failure = message;
    this.emit();
  }

  get liveMode(): LiveMode {
    return this.live ? this.live.mode : this.failure ? "failed" : "loading";
  }

  /** Primitive key of both players' current move/dodge (`"<p0>|<p1>"`), stable for useSyncExternalStore. */
  get activity(): string {
    return `${activeId(this.live)}|${activeId(this.game?.players[1] ?? null)}`;
  }

  /** Whether 1-player circular roda orbit navigation is active. */
  get orbiting(): boolean {
    return !!this.live?.nav.orbit;
  }

  /** Apply a horizontal chest shove (N) in 1-player mode so visitors can test live balance recovery. */
  shove(force = 240): boolean {
    if (!this.live || this.game) return false;
    const angle = Math.random() * Math.PI * 2;
    this.live.push(Math.cos(angle) * force, Math.sin(angle) * force);
    return true;
  }

  /** For useSyncExternalStore: called when the simulation starts, stops, or changes mode. */
  subscribe = (listener: () => void) => {
    this.listeners.add(listener);
    return () => void this.listeners.delete(listener);
  };

  private emit() {
    for (const listener of this.listeners) listener();
  }
}
