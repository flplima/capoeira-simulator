import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import type { EventFromLogic } from "xstate";
import { CAMERA_VIEWS } from "./camera";
import { CapoeiraContext } from "./context";
import type { Topic, capoeiraMachine } from "./machine";
import { Playback } from "./playback";
import { Stage } from "./components/Stage";
import { Controls } from "./components/Controls";
import { Info } from "./components/Info";
import { LanguageSwitch } from "./components/LanguageSwitch";
import { MoveCallout } from "./components/MoveCallout";
import { ShortcutsDialog } from "./components/ShortcutsDialog";
import { ToqueStrip } from "./components/ToqueStrip";
import { dict, t, useLang } from "./i18n/lang";
import { berimbau } from "./music/berimbau";
import { useBerimbau } from "./music/useBerimbau";
import { ask, OFFERED, offeredForKey } from "./offered";
import { syncUrlState } from "./urlState";

/** Phones and small tablets; keep in step with the compact media query in styles.css. */
const COMPACT_LAYOUT = "(max-width: 900px), (max-height: 520px)";

const KEYS: Record<string, EventFromLogic<typeof capoeiraMachine>> = {
  " ": { type: "TOGGLE_PLAY" },
  h: { type: "TOGGLE_SLOW" },
  ".": { type: "STEP" },
  m: { type: "TOGGLE_MUSIC" },
  j: { type: "TOGGLE_JOGO" },
  c: { type: "CYCLE_CAMERA" },
  g: { type: "TOGGLE_GUIDES" },
  "-": { type: "SLOWER" },
  "=": { type: "FASTER" },
  "+": { type: "FASTER" },
};

function isEditableOrControl(target: EventTarget | null) {
  return target instanceof HTMLElement && /^(INPUT|SELECT|TEXTAREA)$/.test(target.tagName);
}

function useKeyboard(playback: Playback, onEscape: () => void, onToggleShortcuts: () => void) {
  const actor = CapoeiraContext.useActorRef();
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      if (e.key === "Escape") {
        onEscape();
        return;
      }
      if (isEditableOrControl(e.target)) return;
      if (e.key === "?") {
        e.preventDefault();
        onToggleShortcuts();
        return;
      }
      const lower = e.key.toLowerCase();
      const event = KEYS[e.key.length === 1 ? lower : e.key];
      // In a jogo the two players choose their own moves and steps: only the app's keys act.
      if (playback.jogo && !event) return;
      const playing = actor.getSnapshot().matches("playing");
      // Number keys ask for what the app offers, in the order of the buttons.
      const offered = offeredForKey(e.key);
      if (offered && playback.liveMode === "ginga" && playing) {
        if (playback.sim && ask(playback.sim, offered)) actor.send({ type: "SHOW", topic: offered.topic });
        return;
      }
      if (lower === "o") {
        playback.sim?.toggleOrbit();
        return;
      }
      if (lower === "p" && playback.liveMode === "ginga" && playing) {
        playback.shove();
        return;
      }
      if (lower === "w" || e.key === "ArrowUp") {
        playback.sim?.setNav({ forward: 1 });
        return;
      }
      if (lower === "s" || e.key === "ArrowDown") {
        playback.sim?.setNav({ forward: -1 });
        return;
      }
      if (lower === "a" || e.key === "ArrowLeft") {
        playback.sim?.setNav({ side: -1 });
        return;
      }
      if (lower === "d" || e.key === "ArrowRight") {
        playback.sim?.setNav({ side: 1 });
        return;
      }
      if (lower === "q") {
        playback.sim?.setNav({ turn: 1 });
        return;
      }
      if (lower === "r") {
        playback.sim?.setNav({ turn: -1 });
        return;
      }
      if (!event) return;
      // Space would otherwise press the focused button too.
      e.preventDefault();
      // Audio may only start inside a user gesture.
      if (event.type === "TOGGLE_MUSIC") berimbau.unlock();
      actor.send(event);
    };
    const onKeyUp = (e: KeyboardEvent) => {
      const lower = e.key.toLowerCase();
      if (lower === "w" || lower === "s" || e.key === "ArrowUp" || e.key === "ArrowDown") {
        playback.sim?.setNav({ forward: 0 });
      } else if (lower === "a" || lower === "d" || e.key === "ArrowLeft" || e.key === "ArrowRight") {
        playback.sim?.setNav({ side: 0 });
      } else if (lower === "q" || lower === "r") {
        playback.sim?.setNav({ turn: 0 });
      }
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, [actor, playback, onEscape, onToggleShortcuts]);
}

function Shell() {
  const [playback] = useState(() => new Playback());
  const markRef = useRef<HTMLSpanElement>(null);
  const stripRef = useRef<HTMLButtonElement>(null);
  const sim = useSyncExternalStore(playback.subscribe, () => playback.sim);
  const error = useSyncExternalStore(playback.subscribe, () => playback.error);
  // The info panel starts open beside the stage on a laptop, closed on a phone where it covers the controls.
  const [infoOpen, setInfoOpen] = useState(() => !window.matchMedia(COMPACT_LAYOUT).matches);
  const [shortcutsOpen, setShortcutsOpen] = useState(false);
  useEffect(() => {
    const media = window.matchMedia(COMPACT_LAYOUT);
    const onChange = (e: MediaQueryListEvent) => {
      if (e.matches) setInfoOpen(false);
    };
    media.addEventListener("change", onChange);
    return () => media.removeEventListener("change", onChange);
  }, []);
  const lang = useLang();
  const actor = CapoeiraContext.useActorRef();
  const jogo = CapoeiraContext.useSelector((s) => s.context.jogo);
  const playerMode = CapoeiraContext.useSelector((s) => s.context.playerMode);
  const toque = CapoeiraContext.useSelector((s) => s.context.toque);
  const bpm = CapoeiraContext.useSelector((s) => s.context.bpm);
  const cameraView = CapoeiraContext.useSelector((s) => s.context.camera);
  const guides = CapoeiraContext.useSelector((s) => s.context.guides);
  useEffect(() => {
    syncUrlState({ jogo, playerMode, toque, bpm, camera: cameraView, guides });
  }, [jogo, playerMode, toque, bpm, cameraView, guides]);
  const closeShortcuts = useCallback(() => setShortcutsOpen(false), []);
  const toggleShortcuts = useCallback(() => setShortcutsOpen((open) => !open), []);
  const handleEscape = useCallback(() => {
    if (shortcutsOpen) setShortcutsOpen(false);
    else setInfoOpen(false);
  }, [shortcutsOpen]);
  const inspectTopic = useCallback(
    (topic: Topic) => {
      actor.send({ type: "SHOW", topic });
      setInfoOpen(true);
    },
    [actor],
  );
  useKeyboard(playback, handleEscape, toggleShortcuts);
  useBerimbau();
  useEffect(() => {
    document.title = t("title");
  }, [lang]);

  return (
    <div className={`app ${infoOpen ? "info-open" : "info-closed"}`}>
      <div className="stage">
        <Stage playback={playback} markRef={markRef} stripRef={stripRef} />
        <div className="stage-top-left">
          <header className="brand">
            <span ref={markRef} className="mark" aria-hidden />
            Capoeira{" "}
            <span className="muted">
              <span className="brand-sep" aria-hidden>
                ·{" "}
              </span>
              {t("brandSubtitle")}
            </span>
          </header>
          <ToqueStrip stripRef={stripRef} />
        </div>
        <div className="stage-actions">
          <LanguageSwitch />
          <button
            type="button"
            className="shortcuts-toggle"
            aria-haspopup="dialog"
            aria-expanded={shortcutsOpen}
            aria-label={t("shortcutsOpenLabel")}
            title={t("shortcutsOpenTitle")}
            onClick={toggleShortcuts}
          >
            ?
          </button>
          <button type="button" className="info-toggle" aria-expanded={infoOpen} aria-label={t(infoOpen ? "infoCloseLabel" : "infoOpenLabel")} onClick={() => setInfoOpen(!infoOpen)}>
            {t(infoOpen ? "infoClose" : "infoOpen")}
          </button>
        </div>
        <div className="stage-bottom">
          <MoveCallout playback={playback} onInspect={inspectTopic} />
          <div className="stage-controls">
            <button
              type="button"
              className="guides-toggle"
              aria-pressed={guides}
              onClick={() => actor.send({ type: "TOGGLE_GUIDES" })}
              title={t("guidesTitle")}
            >
              {t("guidesToggle")}
            </button>
            <div className="segmented camera-switch" role="group" aria-label={t("cameraGroup")}>
              {CAMERA_VIEWS.map((view) => (
                <button
                  key={view}
                  type="button"
                  aria-pressed={cameraView === view}
                  onClick={() => actor.send({ type: "SET_CAMERA", view })}
                  title={dict().cameraTitles[view]}
                >
                  {dict().cameraLabels[view]}
                </button>
              ))}
            </div>
          </div>
        </div>
        {!sim && !error && (
          <div className="notice" role="status" aria-live="polite">
            {t("physicsLoading")}
          </div>
        )}
        {error && (
          <div className="notice error" role="alert">
            <p>{t("physicsFailed")}</p>
            <pre>{error}</pre>
          </div>
        )}
      </div>
      <Info />
      <div className="dock">
        <Controls playback={playback} />
        <p className="keys">
          <kbd>{t("keySpace")}</kbd> {t("keyPlay")} · <kbd>H</kbd> {t("keySlowMo")} · <kbd>J</kbd> {t("keyJogo")} ·{" "}
          {!jogo && (
            <>
              <kbd>1</kbd>–<kbd>{OFFERED.length}</kbd> {t("keyMoves")} · <kbd>WASD</kbd>/<kbd>Q</kbd><kbd>R</kbd> {t("keyWalk")} · <kbd>O</kbd> {t("keyOrbit")} · <kbd>P</kbd> {t("keyShove")} ·{" "}
            </>
          )}
          <kbd>C</kbd> {t("keyCamera")} · <kbd>G</kbd> {t("keyGuides")} · <kbd>M</kbd> {t("keyBerimbau")} · <kbd>?</kbd> {t("keyShortcuts")}
        </p>
      </div>
      <ShortcutsDialog open={shortcutsOpen} onClose={closeShortcuts} />
    </div>
  );
}

export function App() {
  return (
    <CapoeiraContext.Provider>
      <Shell />
    </CapoeiraContext.Provider>
  );
}
