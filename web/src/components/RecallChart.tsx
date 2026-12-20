import { useMemo, useState } from "react";
import { recall, sector, type Field } from "../lib/data";
import { count } from "./shared";

/** Share found against brightness, over every object tested. */
export function RecallChart({ field }: { field: Field }) {
  const rows = useMemo(() => recall(field.tested), [field]);
  const [hit, setHit] = useState<number | null>(null);
  if (!rows.length) return null;
  const W = 330,
    H = 170,
    L = 34,
    B = 24,
    T = 10,
    lo = rows[0]!.mag,
    hi = rows[rows.length - 1]!.mag;
  const x = (m: number) => L + ((m - lo) / (hi - lo)) * (W - L - 14),
    y = (v: number) => T + (1 - v) * (H - T - B);
  const line = (k: "model" | "pca") => rows.map((r, i) => `${i ? "L" : "M"}${x(r.mag)} ${y(r[k])}`).join("");
  const r = hit === null ? null : rows[hit]!,
    n = field.tested.length,
    pc = (v: number) => Math.round(v * 100),
    share = (k: 1 | 2) => pc(field.tested.filter((t) => t[k]).length / n);
  return (
    <figure>
      <figcaption>
        <b>{sector(field.ccd)}</b> Model found {share(1)}%, PCA {share(2)}% of {count(n)}
      </figcaption>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="chart"
        role="img"
        onPointerLeave={() => setHit(null)}
        aria-label={`Share found by brightness: ${rows.map((q) => `${q.mag} mag, model ${pc(q.model)}%, PCA ${pc(q.pca)}%`).join("; ")}`}
        onPointerMove={(e) => {
          const b = e.currentTarget.getBoundingClientRect(),
            p = ((e.clientX - b.left) / b.width) * W;
          setHit(rows.reduce((a, q, i) => (Math.abs(x(q.mag) - p) < Math.abs(x(rows[a]!.mag) - p) ? i : a), 0));
        }}
      >
        {[0, 0.5, 1].map((v) => (
          <g key={v}>
            <line className="grid" x1={L} x2={W - 8} y1={y(v)} y2={y(v)} />
            <text x={L - 6} y={y(v) + 4} textAnchor="end">
              {v * 100}%
            </text>
          </g>
        ))}
        {rows
          .filter((_, i) => i % 2 === 0)
          .map((q) => (
            <text key={q.mag} x={x(q.mag)} y={H - 6} textAnchor="middle">
              {q.mag}
            </text>
          ))}
        {r && <line className="cross" x1={x(r.mag)} x2={x(r.mag)} y1={T} y2={H - B} />}
        <path className="pca" d={line("pca")} />
        <path className="model" d={line("model")} />
        {r && (
          <>
            <circle className="pca" r="4" cx={x(r.mag)} cy={y(r.pca)} />
            <circle className="model" r="4" cx={x(r.mag)} cy={y(r.model)} />
          </>
        )}
      </svg>
      <p className="muted small readout">
        {r
          ? `At ${r.mag} mag: model ${pc(r.model)}%, PCA ${pc(r.pca)}%, of ${r.n} tested`
          : "Brightness in TESS magnitudes. Fainter is to the right."}
      </p>
    </figure>
  );
}
