import { useMemo } from "react";
import { STEPS, type Stacks } from "../lib/data";
import { LINE, strength } from "./shared";

export function ReplayBar({
  proof,
  step,
  playing,
  days,
  onStep,
  onPlay,
}: {
  proof: Stacks;
  step: number;
  playing: boolean;
  days: number;
  onStep: (s: number) => void;
  onPlay: (on: boolean) => void;
}) {
  const bars = useMemo(
    () => Array.from({ length: STEPS }, (_, i) => [strength(proof.model, i + 1), strength(proof.pca, i + 1)] as const),
    [proof],
  );
  const top = Math.max(8, ...bars.flat()),
    high = (v: number) => ({ height: `${(Math.max(v, 0) / top) * 100}%` }),
    day = (s: number) => ((s / STEPS) * days).toFixed(0);
  return (
    <section className="time glass panel" aria-label="Replay">
      <button className="play" onClick={() => onPlay(!playing)} aria-label={playing ? "Pause" : "Play"}>
        {playing ? "❚❚" : "▶"}
      </button>
      <div className="steps-wrap">
        <span className="time-label">
          Signal adding up along the path. Day {day(step)} of {days.toFixed(0)}
        </span>
        <div className="steps">
          {bars.map(([m, p], i) => (
            <button
              key={i}
              className={step >= i + 0.5 ? "on" : ""}
              aria-label={`Day ${day(i + 1)}: model ${m.toFixed(1)}, PCA ${p.toFixed(1)}`}
              title={`Model ${m.toFixed(1)}σ, PCA ${p.toFixed(1)}σ`}
              onClick={() => onStep(i + 1)}
            >
              <i className="only" style={high(m)} />
              <i className="both" style={high(p)} />
            </button>
          ))}
          <s style={{ bottom: `${(LINE / top) * 100}%` }} />
        </div>
      </div>
    </section>
  );
}
