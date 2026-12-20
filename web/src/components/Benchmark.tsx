import type { Data } from "../lib/data";
import { RecallChart } from "./RecallChart";

export function Benchmark({ data, onClose }: { data: Data; onClose: () => void }) {
  return (
    <aside className="bench glass panel" aria-label="How good is this?">
      <button className="close" onClick={onClose} aria-label="Close">
        ×
      </button>
      <h2>How good is this?</h2>
      <p>
        We hid simulated objects in real images from two parts of the sky the model never trained on, then searched
        blind. These charts count every object we hid, including the ones it missed.
      </p>
      <p className="legend">
        <span>
          <i className="dot only" />
          World model
        </span>
        <span>
          <i className="dot both" />
          PCA, the standard method
        </span>
      </p>
      {data.fields
        .filter((f) => f.tested.length)
        .map((f) => (
          <RecallChart key={f.ccd} field={f} />
        ))}
      <h3>What the model gains</h3>
      <table>
        <thead>
          <tr>
            <th scope="col">Blind search, half found at</th>
            <th scope="col">PCA</th>
            <th scope="col">Model</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <th scope="row">Sector 13, very crowded</th>
            <td>19.91</td>
            <td>20.32</td>
          </tr>
          <tr>
            <th scope="row">Sector 18</th>
            <td>20.91</td>
            <td>21.09</td>
          </tr>
        </tbody>
      </table>
      <p className="muted small">
        TESS magnitudes, at 6.5σ. False alarms in the two fields: none for the model, one for PCA.
      </p>
      <h3>What it does not show yet</h3>
      <ul>
        <li>
          We used the scores on these two fields to fix training problems, so a field we have never touched is still
          needed.
        </li>
        <li>Nearly all objects here are simulated. Only the green ones are real.</li>
        <li>
          It is not ahead of the best published search (Han and others, 2026), which reports half found at V = 21.6 on
          known objects. Converted to V, ours is roughly level in Sector 18 and about 0.6 mag behind in the crowded
          field.
        </li>
      </ul>
    </aside>
  );
}
