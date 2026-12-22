import { CapoeiraContext } from "../context";
import { textIn } from "../data/text";
import { t, useLang } from "../i18n/lang";
import { TOPICS } from "../machine";

/** How to do the ginga and what the app offers: one tab each; asking for a move opens its tab. */
export function Info() {
  const texts = CapoeiraContext.useSelector((s) => s.context.texts);
  const topic = CapoeiraContext.useSelector((s) => s.context.topic);
  const actor = CapoeiraContext.useActorRef();
  const lang = useLang();
  const source = texts[topic];
  if (!source) return null;
  const movement = textIn(source, lang);
  const available = TOPICS.filter((id) => texts[id]);
  const selectOffset = (delta: number) => {
    const idx = available.indexOf(topic);
    if (idx < 0) return;
    const next = available[(idx + delta + available.length) % available.length];
    actor.send({ type: "SHOW", topic: next });
  };
  return (
    <aside className="info" aria-live="polite">
      <div
        className="tabs"
        role="tablist"
        aria-label={t("trainedMovements")}
        onKeyDown={(e) => {
          if (e.key === "ArrowRight") {
            e.preventDefault();
            e.stopPropagation();
            selectOffset(1);
          } else if (e.key === "ArrowLeft") {
            e.preventDefault();
            e.stopPropagation();
            selectOffset(-1);
          }
        }}
      >
        {available.map((id) => (
          <button
            key={id}
            id={`tab-${id}`}
            role="tab"
            aria-selected={id === topic}
            aria-controls="info-tabpanel"
            onClick={() => actor.send({ type: "SHOW", topic: id })}
          >
            {texts[id]!.name}
          </button>
        ))}
      </div>
      <div id="info-tabpanel" role="tabpanel" aria-labelledby={`tab-${topic}`}>
        <span className="chip">{movement.category}</span>
        <h1>{movement.name}</h1>
        <p className="gloss">
          <em>{movement.translation}</em>
          {movement.aka.length > 0 && <> · {t("also")} {movement.aka.join(", ")}</>}
        </p>
        <p className="summary">{movement.summary}</p>
        <h2>{t("howTo")}</h2>
        <ol>
          {movement.steps.map((s) => (
            <li key={s}>{s}</li>
          ))}
        </ol>
        {movement.tips.length > 0 && (
          <>
            <h2>{t("tips")}</h2>
            <ul>
              {movement.tips.map((s) => (
                <li key={s}>{s}</li>
              ))}
            </ul>
          </>
        )}
        <h2>{t("sources")}</h2>
        <ul className="sources">
          {movement.sources.map((s) => (
            <li key={s.url}>
              <a href={s.url} target="_blank" rel="noreferrer">
                {s.title}
              </a>
            </li>
          ))}
        </ul>
      </div>
    </aside>
  );
}
