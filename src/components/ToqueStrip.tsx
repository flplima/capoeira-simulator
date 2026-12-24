import type { RefObject } from "react";
import { CapoeiraContext } from "../context";
import { t, useLang } from "../i18n/lang";
import { berimbau } from "../music/berimbau";
import { DEFAULT_TOQUE, TOQUES, type Stroke } from "../music/toques";

const LABELS: Record<Stroke, string> = {
  chiado: "tch",
  dong: "DONG",
  ding: "ding",
};

/**
 * Live four-beat berimbau notation strip (`tch tch DING dong —`) synced to the active toque.
 * `Roda` updates `data-stroke` on `stripRef` from `useFrame` only when the ringing stroke index changes.
 */
export function ToqueStrip({ stripRef }: { stripRef: RefObject<HTMLButtonElement | null> }) {
  useLang();
  const actor = CapoeiraContext.useActorRef();
  const toqueId = CapoeiraContext.useSelector((s) => s.context.toque);
  const music = CapoeiraContext.useSelector((s) => s.context.music);
  const toque = TOQUES.find((q) => q.id === toqueId) ?? DEFAULT_TOQUE;
  const hasBeatThree = toque.pattern.some((p) => p.beat >= 3);

  return (
    <button
      ref={stripRef}
      type="button"
      className="toque-strip"
      data-stroke="-1"
      aria-pressed={music}
      aria-label={t("toqueStripLabel", { name: toque.name })}
      title={t("toqueStripTitle", { name: toque.name })}
      onClick={() => {
        berimbau.unlock();
        actor.send({ type: "TOGGLE_MUSIC" });
      }}
    >
      <span className="toque-strip-name">{toque.name}</span>
      <span className="toque-strip-notes" aria-hidden>
        {toque.pattern.map((event, idx) => (
          <span key={`${event.beat}-${event.stroke}`} className={`stroke-pill stroke-${event.stroke} stroke-i-${idx}`}>
            {LABELS[event.stroke]}
          </span>
        ))}
        {!hasBeatThree && <span className="stroke-pill stroke-pausa">—</span>}
      </span>
    </button>
  );
}
