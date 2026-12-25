import { sector, sigma, title, type Field, type Found, type Stacks } from "../lib/data";
import { LINE, strength } from "./shared";
import { SkyCrop } from "./SkyCrop";

export function Evidence({
  f,
  field,
  proof,
  step,
  place,
  onGo,
  onClose,
  onSimilar,
}: {
  f: Found;
  field: Field;
  proof: Stacks | null;
  step: number;
  place: string;
  onGo: (d: number) => void;
  onClose: () => void;
  onSimilar: () => void;
}) {
  const perDay = Math.hypot(f.vx, f.vy) * 12,
    gain = 2.5 * Math.log10(f.z / Math.max(f.zp, 0.1)),
    top = Math.max(f.z, f.zp, 8);
  const verdict =
    f.found === false
      ? f.pca
        ? "PCA finds it. Our search misses it."
        : "Neither search finds it."
      : !f.pca
        ? f.zp >= 6
          ? "Our search finds it. PCA just misses it."
          : "Our search finds it. PCA does not."
        : f.z > f.zp * 1.03
          ? "Both find it. Our model sees it more clearly."
          : f.z >= f.zp * 0.97
            ? "Both find it about equally well."
            : "Both find it. PCA sees it more clearly here.";
  const arms = [
    ["Neural world model", proof?.model, "only"],
    ["PCA", proof?.pca, "both"],
  ] as const;
  return (
    <aside className="proof glass panel" aria-label={`Evidence for ${title(f)}`}>
      <button className="close" onClick={onClose} aria-label="Close">
        ×
      </button>
      <h2>{title(f)}</h2>
      <p className="muted small">
        {f.kind === "real"
          ? "Real object from the Minor Planet Center catalogue"
          : "Simulated object, added to the raw images to test the search"}
      </p>
      <p className="verdict">{verdict}</p>
      <div className="duel">
        {arms.map(([name, s, c]) => {
          const now = s ? strength(s, step) : 0;
          return (
            <div key={name}>
              <span>
                <i className={`dot ${c}`} />
                {name}
              </span>
              <b className="mono">{s ? sigma(now) : "–"}</b>
              <em>
                <u className={c} style={{ width: `${(Math.max(0, now) / top) * 100}%` }} />
                <s style={{ left: `${(LINE / top) * 100}%` }} />
              </em>
            </div>
          );
        })}
        <p className="muted small">
          Summed signal at the object. The white line is 6.5σ. Both searches are allowed the same number of false
          alarms, so the level at which each counts a find can sit a little below that line.
        </p>
      </div>
      <h3>Where it moved</h3>
      <SkyCrop f={f} />
      <p className="muted small">Real TESS image, {sector(f.ccd)}. The object itself is far too faint to see here.</p>
      <dl>
        <dt>Brightness</dt>
        <dd>
          {f.mag.toFixed(2)} {f.kind === "real" ? "V" : "T"} mag
        </dd>
        <dt>Distance from Earth</dt>
        <dd>{f.au.toFixed(1)} AU</dd>
        <dt>Motion</dt>
        <dd>{perDay.toFixed(1)} pixels a day</dd>
        {f.err !== null && (
          <>
            <dt>Position error</dt>
            <dd>{f.err.toFixed(1)} pixels</dd>
          </>
        )}
        <dt>{gain >= 0 ? "Gain over PCA" : "Loss to PCA"}</dt>
        <dd>{Math.abs(gain).toFixed(2)} mag</dd>
        <dt>Images combined</dt>
        <dd>
          {field.frames} over {field.days.toFixed(0)} days
        </dd>
      </dl>
      <p className="muted small">
        {f.kind === "real"
          ? "Brightness and distance come from the catalogue."
          : "Brightness and distance are the values we simulated."}{" "}
        {field.unseen
          ? "The model never trained on this part of the sky."
          : "The model trained on images of this part of the sky, so this is not an unseen test."}
      </p>
      <button className="chip" onClick={onSimilar}>
        Find similar objects
      </button>
      <div className="step">
        <button className="chip" onClick={() => onGo(-1)} aria-label="Previous object">
          ‹
        </button>
        <span className="muted small">{place}</span>
        <button className="chip" onClick={() => onGo(1)} aria-label="Next object">
          ›
        </button>
      </div>
    </aside>
  );
}
