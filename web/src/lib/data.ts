/** The detections and their evidence, as written by scripts/gather_demo.py and packed by scripts/pack_demo.py. */
export const STEPS = 20,
  SIDE = 41,
  BYTES = STEPS * SIDE * SIDE;
export type V3 = [number, number, number];

export interface Found {
  id: string;
  kind: "real" | "simulated";
  name?: string;
  ccd: string;
  index: number;
  x: number;
  y: number;
  z: number;
  zp: number;
  pca: boolean;
  /** false when the neural search misses it; older data only holds what it found */
  found?: boolean;
  quarters: number[];
  vx: number;
  vy: number;
  mag: number;
  au: number;
  err: number | null;
  pos: V3;
  ra: number;
  dec: number;
  path: [number, number][];
  scale: [number, number];
}
export interface Field {
  ccd: string;
  unseen: boolean;
  bjd: number;
  days: number;
  frames: number;
  start: number;
  earth: V3;
  corners: [number, number][];
  tested: [number, number, number][];
}
export interface Arm {
  label: string;
  V50: number | null;
  gain: number | null;
  ci: [number, number] | null;
  real: number;
}
export interface Report {
  fields: number;
  objects: number;
  catalogued: number;
  arms: Arm[];
}
export interface Data {
  fields: Field[];
  found: Found[];
  /** Sealed-field benchmark, written by scripts/pack_v2.py. */
  report?: Report;
  /** Set when this is the small sample that ships with the repository: how many detections the full set has. */
  sampleOf?: number;
}

// The full set if it has been built (public/data), else the sample in the repository (public/sample).
const FOLDERS = ["/data", "/sample"];
let folder = FOLDERS[0]!;
export const asset = (name: string) => `${folder}/${name}`;

export async function load(): Promise<Data> {
  for (const f of FOLDERS) {
    const r = await fetch(`${f}/demo.json`);
    // static servers may answer a missing file with index.html and status 200
    if (!r.ok || !r.headers.get("content-type")?.includes("json")) continue;
    folder = f;
    return r.json();
  }
  throw new Error("The detections are missing. Run scripts/pack_demo.py first.");
}

export interface Stacks {
  model: Float32Array;
  pca: Float32Array;
}

/** Running sums of the 20 time slices: step k is the signal map after k slices, and step 20 is what the search scored. */
export function cumulate(raw: Int8Array, scale: number): Float32Array {
  const n = SIDE * SIDE,
    out = new Float32Array((STEPS + 1) * n);
  for (let k = 0; k < STEPS; k++)
    for (let i = 0; i < n; i++) out[(k + 1) * n + i] = out[k * n + i]! + raw[k * n + i]! * scale;
  return out;
}

const cache = new Map<string, Stacks>();
export async function stacks(f: Found): Promise<Stacks> {
  const hit = cache.get(f.id);
  if (hit) return hit;
  const at = f.index * 2 * BYTES;
  const r = await fetch(asset(`slices_${f.ccd}.bin`), { headers: { Range: `bytes=${at}-${at + 2 * BYTES - 1}` } });
  if (!r.ok) throw new Error("The evidence for this object could not be loaded.");
  let b = await r.arrayBuffer();
  if (r.status === 200) b = b.slice(at, at + 2 * BYTES); // a server without range support sends everything
  const out = {
    model: cumulate(new Int8Array(b, 0, BYTES), f.scale[0]),
    pca: cumulate(new Int8Array(b, BYTES, BYTES), f.scale[1]),
  };
  cache.set(f.id, out);
  return out;
}

/** Share found in half-magnitude steps, for both methods. Counts every object tested, not only those shown. */
export function recall(tested: [number, number, number][], width = 0.5) {
  const bins = new Map<number, [number, number, number]>();
  for (const [m, w, p] of tested) {
    const k = Math.floor(m / width),
      b = bins.get(k) ?? [0, 0, 0];
    bins.set(k, [b[0] + 1, b[1] + w, b[2] + p]);
  }
  return [...bins]
    .sort((a, b) => a[0] - b[0])
    .filter(([, b]) => b[0] >= 20)
    .map(([k, [n, w, p]]) => ({ mag: (k + 0.5) * width, n, model: w / n, pca: p / n }));
}

export const title = (f: Found) =>
  f.name?.replace(/^\(\d+\)\s*/, "") ?? `Test object ${Number(f.ccd.slice(1, 4))}-${f.id.split("-").pop()}`;
export const sector = (ccd: string) => `Sector ${Number(ccd.slice(1, 4))}`;
/** Never rounds a signal that misses the 6.5 line up onto it. */
export const sigma = (z: number) =>
  `${z < 6.5 && z.toFixed(1) === "6.5" ? (Math.floor(z * 100) / 100).toFixed(2) : z.toFixed(1)}σ`;
