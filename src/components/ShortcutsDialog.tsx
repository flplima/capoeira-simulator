import { useEffect, useEffectEvent, useRef } from "react";
import { OFFERED } from "../offered";
import { t, useLang } from "../i18n/lang";

interface ShortcutRow {
  keys: string[];
  label: string;
}

interface ShortcutSection {
  title: string;
  rows: ShortcutRow[];
}

export function ShortcutsDialog({ open, onClose }: { open: boolean; onClose: () => void }) {
  useLang();
  const dialogRef = useRef<HTMLDialogElement>(null);
  const handleClose = useEffectEvent(onClose);

  useEffect(() => {
    const el = dialogRef.current;
    if (!el) return;
    if (open) {
      const prev = document.activeElement instanceof HTMLElement ? document.activeElement : null;
      const onBackdrop = (e: MouseEvent) => {
        if (e.target === el) handleClose();
      };
      el.addEventListener("click", onBackdrop);
      if (!el.open) el.showModal();
      return () => {
        el.removeEventListener("click", onBackdrop);
        if (el.open) el.close();
        prev?.focus();
      };
    }
    if (el.open) el.close();
  }, [open]);

  if (!open) return null;

  const sections: ShortcutSection[] = [
    {
      title: t("shortcutsPlayback"),
      rows: [
        { keys: [t("keySpace")], label: t("shortcutPlayPause") },
        { keys: ["H"], label: t("shortcutSlowMo") },
        { keys: ["."], label: t("shortcutStep") },
        { keys: ["-", "+"], label: t("shortcutSpeed") },
        { keys: ["M"], label: t("shortcutBerimbau") },
      ],
    },
    {
      title: t("shortcutsStage"),
      rows: [
        { keys: ["J"], label: t("shortcutJogo") },
        { keys: ["C"], label: t("shortcutCamera") },
        { keys: ["G"], label: t("shortcutGuides") },
        { keys: ["?"], label: t("shortcutHelp") },
        { keys: ["Esc"], label: t("shortcutEscape") },
      ],
    },
    {
      title: t("shortcutsSolo"),
      rows: [
        { keys: ["1", `${OFFERED.length}`], label: t("shortcutMoves") },
        { keys: ["WASD", "↑↓←→"], label: t("shortcutWalk") },
        { keys: ["Q", "R"], label: t("shortcutTurn") },
        { keys: ["O"], label: t("shortcutOrbit") },
        { keys: ["P"], label: t("shortcutShove") },
      ],
    },
  ];

  return (
    <dialog
      ref={dialogRef}
      className="shortcuts-dialog"
      aria-labelledby="shortcuts-title"
      onCancel={(e) => {
        e.preventDefault();
        onClose();
      }}
    >
      <div className="shortcuts-card">
        <header className="shortcuts-head">
          <h2 id="shortcuts-title">{t("shortcutsTitle")}</h2>
          <button type="button" className="shortcuts-close" onClick={onClose} aria-label={t("shortcutsCloseLabel")}>
            ✕
          </button>
        </header>
        <div className="shortcuts-body">
          {sections.map((section) => (
            <section key={section.title} className="shortcuts-section">
              <h3>{section.title}</h3>
              <dl>
                {section.rows.map((row) => (
                  <div key={row.label} className="shortcut-row">
                    <dt>
                      {row.keys.map((key, idx) => (
                        <span key={key} className="shortcut-key-wrap">
                          {idx > 0 && <span className="shortcut-sep">/</span>}
                          <kbd>{key}</kbd>
                        </span>
                      ))}
                    </dt>
                    <dd>{row.label}</dd>
                  </div>
                ))}
              </dl>
            </section>
          ))}
        </div>
      </div>
    </dialog>
  );
}
