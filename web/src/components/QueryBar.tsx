import { useEffect, useState } from "react";
import { title, type Found } from "../lib/data";
import type { Reading, Rule } from "../lib/search";
import { count, EXAMPLES } from "./shared";

export function QueryBar({
  reading,
  like,
  total,
  onAsk,
  onHome,
  onRules,
}: {
  reading: Reading | null;
  like: Found | null;
  total: number;
  onAsk: (q: string) => void;
  onHome: () => void;
  onRules: (r: Rule[]) => void;
}) {
  const [text, setText] = useState(reading?.question ?? "");
  useEffect(() => setText(reading?.question ?? ""), [reading?.question]);
  const lost = reading && !reading.understood;
  return (
    <section className="bar glass panel" aria-label="Your search">
      <form onSubmit={(e) => (e.preventDefault(), text && onAsk(text))}>
        <input
          aria-label="Change the question"
          value={text}
          placeholder={like ? `Similar to ${title(like)}` : "Ask again"}
          onChange={(e) => setText(e.target.value)}
        />
        <button className="link" type="button" onClick={onHome}>
          Clear
        </button>
      </form>
      <div aria-live="polite">
        {lost ? (
          <p className="note">
            I could not turn that into a search. Try brightness, distance, sector, or whether PCA missed it.
          </p>
        ) : (
          <div className="chips">
            {reading?.rules.map((r) => (
              <span key={r.key} className="tag chip">
                {r.text}
                <button
                  className="x"
                  aria-label={`Remove ${r.text}`}
                  onClick={() => onRules(reading.rules.filter((x) => x !== r))}
                >
                  ×
                </button>
              </span>
            ))}
            {reading && (
              <span className="chip quiet">{reading.sort === "gain" ? "biggest gain" : reading.sort} first</span>
            )}
            <span className="chip quiet">{count(total)} found</span>
          </div>
        )}
        {!lost && total === 0 && (
          <p className="note">Nothing the model found fits all of these. Remove a tag to widen the search.</p>
        )}
        {lost && (
          <div className="chips">
            {EXAMPLES.slice(0, 3).map((x) => (
              <button key={x} className="chip" onClick={() => onAsk(x)}>
                {x}
              </button>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
