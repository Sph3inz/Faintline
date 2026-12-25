import { useState } from "react";
import type { Data } from "../lib/data";
import { count, EXAMPLES } from "./shared";

export function AskCard({
  hidden,
  data,
  onAsk,
  onSurprise,
}: {
  hidden: boolean;
  data: Data | null;
  onAsk: (q: string) => void;
  onSurprise: () => void;
}) {
  const [q, setQ] = useState("");
  const tested = data?.fields.reduce((a, f) => a + f.tested.length, 0) ?? 0,
    real = data?.found.filter((f) => f.kind === "real").length ?? 0;
  const simulated = data ? data.found.length - real : 0;
  return (
    <section className={`ask glass panel ${hidden ? "hidden" : ""}`} aria-label="Search the detections" inert={hidden}>
      <form onSubmit={(e) => (e.preventDefault(), onAsk(q || EXAMPLES[0]!))}>
        <input
          aria-label="Question"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder={EXAMPLES[0]}
          maxLength={200}
          disabled={!data}
        />
        <button className="go" disabled={!data}>
          Search
        </button>
      </form>
      <div className="chips">
        {EXAMPLES.map((x) => (
          <button key={x} className="chip" disabled={!data} onClick={() => onAsk(x)}>
            {x}
          </button>
        ))}
        <button className="chip" disabled={!data} onClick={onSurprise}>
          Pick one for me
        </button>
      </div>
      {data && (
        <p className="muted small count">
          {data.report
            ? `Sky the system never trained on. ${count(real)} real objects and a random sample of ${count(simulated)} simulated ones are shown, found or missed.`
            : `${count(simulated)} simulated objects and ${count(real)} real ones, from ${count(tested)} tested.`}
        </p>
      )}
    </section>
  );
}
