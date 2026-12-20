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
  const found = data?.fields.reduce((a, f) => a + f.tested.filter((t) => t[1]).length, 0) ?? 0;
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
          {data.sampleOf
            ? `Showing a sample: ${count(simulated)} of the ${count(found)} simulated objects the model found correctly (${count(tested)} tested), and ${real} real ones.`
            : `Showing only what the model found correctly: ${count(simulated)} of ${count(tested)} simulated objects tested, and ${real} real ones.`}
        </p>
      )}
    </section>
  );
}
