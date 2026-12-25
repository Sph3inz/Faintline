import type { Data } from "../lib/data";
import { RecallChart } from "./RecallChart";
import { count } from "./shared";

export function Benchmark({ data, onClose }: { data: Data; onClose: () => void }) {
  const r = data.report;
  return (
    <aside className="bench glass panel" aria-label="How good is this?">
      <button className="close" onClick={onClose} aria-label="Close">
        ×
      </button>
      <h2>How good is this?</h2>
      {!r ? (
        <p>This data set carries no benchmark. Build one with scripts/pack_v2.py.</p>
      ) : (
        <>
          <p>
            We hid {count(r.objects)} simulated objects in real images of {r.fields} parts of the sky that no part of
            the system trained on, then searched blind, at the same number of false alarms for every method.
          </p>
          <h3>Depth and real objects</h3>
          <table>
            <thead>
              <tr>
                <th scope="col">Method</th>
                <th scope="col">Half found at</th>
                <th scope="col">vs PCA</th>
                <th scope="col">Real</th>
              </tr>
            </thead>
            <tbody>
              {r.arms.map((a) => (
                <tr key={a.label}>
                  <th scope="row">{a.label}</th>
                  <td>{a.V50?.toFixed(2) ?? "–"}</td>
                  <td>{a.gain === null || a.gain === 0 ? "–" : `${a.gain > 0 ? "+" : ""}${a.gain.toFixed(2)}`}</td>
                  <td>{a.real}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="muted small">
            TESS magnitudes, larger is fainter. “Real” counts catalogued objects the blind search recovered, of{" "}
            {r.catalogued} on these fields (most are far too faint for any method).
          </p>
        </>
      )}
      <p className="legend">
        <span>
          <i className="dot only" />
          Neural search
        </span>
        <span>
          <i className="dot both" />
          PCA
        </span>
      </p>
      {data.fields
        .filter((f) => f.tested.length)
        .map((f) => (
          <RecallChart key={f.ccd} field={f} />
        ))}
    </aside>
  );
}
