import { useSyncExternalStore } from "react";
import { CapoeiraContext } from "../context";
import type { Topic } from "../machine";
import { OFFERED } from "../offered";
import type { Playback } from "../playback";
import { MANEUVER_NAMES, MOVE_NAMES, type Maneuver, type Move } from "../sim/types";
import { t, useLang } from "../i18n/lang";

const TOPICS_BY_ID = new Map<string, Topic>(OFFERED.map((o) => [o.id, o.topic]));

function labelFor(id: string): string {
  if (id === "duck") return t("duckName");
  if (id in MOVE_NAMES) return MOVE_NAMES[id as Move];
  if (id in MANEUVER_NAMES) return MANEUVER_NAMES[id as Maneuver];
  return id;
}

/** Shows the active move or dodge of each player on the stage; clicking opens its guide in Info. */
export function MoveCallout({ playback, onInspect }: { playback: Playback; onInspect: (topic: Topic) => void }) {
  useLang();
  const jogo = CapoeiraContext.useSelector((s) => s.context.jogo);
  const activity = useSyncExternalStore(playback.subscribe, () => playback.activity);
  const [first, second] = activity.split("|");
  const entries = [
    first ? { player: 0 as const, id: first } : null,
    jogo && second ? { player: 1 as const, id: second } : null,
  ].filter((x): x is { player: 0 | 1; id: string } => x !== null);

  if (!entries.length) return <div className="move-callout" aria-live="polite" />;

  return (
    <div className="move-callout" role="status" aria-live="polite" aria-label={t("activeMoveGroup")}>
      {entries.map(({ player, id }) => {
        const topic = TOPICS_BY_ID.get(id) ?? null;
        const label = labelFor(id);
        return topic ? (
          <button
            key={player}
            type="button"
            className={`callout-pill player-${player}`}
            onClick={() => onInspect(topic)}
            title={t("inspectMoveTitle", { name: label })}
          >
            <span className="corda-dot" aria-hidden />
            {label}
          </button>
        ) : (
          <span key={player} className={`callout-pill player-${player}`}>
            <span className="corda-dot" aria-hidden />
            {label}
          </span>
        );
      })}
    </div>
  );
}
