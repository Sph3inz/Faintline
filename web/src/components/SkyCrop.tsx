import { useEffect, useRef } from "react";
import { asset, type Found } from "../lib/data";

/** The part of the real image the object crossed, with its path. */
export function SkyCrop({ f }: { f: Found }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    let live = true;
    const img = new Image();
    img.src = asset(`sky_${f.ccd}.jpg`);
    img.onload = () => {
      const c = ref.current;
      if (!live || !c) return;
      const g = c.getContext("2d")!,
        W = c.width,
        H = c.height,
        xs = f.path.map((p) => p[0]),
        ys = f.path.map((p) => p[1]);
      const x0 = Math.min(...xs),
        x1 = Math.max(...xs),
        y0 = Math.min(...ys),
        y1 = Math.max(...ys),
        mx = f.x + (x0 + x1) / 2,
        my = f.y + (y0 + y1) / 2;
      const s = Math.min(W / Math.max(110, x1 - x0 + 40), H / Math.max(60, y1 - y0 + 30));
      const to = (p: [number, number]) => [(f.x + p[0] - mx) * s + W / 2, (f.y + p[1] - my) * s + H / 2] as const;
      g.fillStyle = "#050506";
      g.fillRect(0, 0, W, H);
      g.imageSmoothingEnabled = false;
      g.drawImage(img, W / 2 - (mx + 0.5) * s, H / 2 - (my + 0.5) * s, 2048 * s, 2048 * s);
      g.strokeStyle = "#ffe922";
      g.lineWidth = 3;
      g.setLineDash([9, 7]);
      g.beginPath();
      f.path.forEach((p, i) => (i ? g.lineTo(...to(p)) : g.moveTo(...to(p))));
      g.stroke();
      g.setLineDash([]);
      g.fillStyle = "#ffe922";
      g.beginPath();
      g.arc(...to(f.path[f.path.length - 1]!), 7, 0, 7);
      g.fill();
    };
    return () => {
      live = false;
    };
  }, [f]);
  return (
    <canvas
      ref={ref}
      className="crop"
      width={660}
      height={340}
      role="img"
      aria-label="The real TESS image, with the path of this object drawn on it"
    />
  );
}
