/** Reads a plain question into filters. Fixed rules, no language model: every filter it applied is shown as a tag. */
import type { Found } from "./data";

export interface Rule {
  key: string;
  text: string;
  test: (f: Found) => boolean;
}
export type Sort =
  "strongest" | "weakest" | "faintest" | "farthest" | "nearest" | "brightest" | "slowest" | "fastest" | "gain";
export interface Reading {
  question: string;
  rules: Rule[];
  sort: Sort;
  understood: boolean;
}

const speed = (f: Found) => Math.hypot(f.vx, f.vy);
const ORDER: Record<Sort, (f: Found) => number> = {
  strongest: (f) => -f.z,
  weakest: (f) => f.z,
  faintest: (f) => -f.mag,
  brightest: (f) => f.mag,
  farthest: (f) => -f.au,
  nearest: (f) => f.au,
  slowest: speed,
  fastest: (f) => -speed(f),
  gain: (f) => f.zp - f.z,
};

export function read(question: string, all: Found[]): Reading {
  const q = ` ${question.toLowerCase().replace(/[?!,]/g, " ").replace(/\s+/g, " ")} `,
    rules: Rule[] = [];
  let sort: Sort = "strongest",
    sorted = false;
  const add = (key: string, text: string, test: Rule["test"]) =>
    void (rules.some((r) => r.key === key) || rules.push({ key, text, test }));
  const by = (s: Sort) => ((sort = s), (sorted = true));
  const N = "(\\d+(?:\\.\\d+)?)",
    num = (re: string) => q.match(new RegExp(re));
  let m: RegExpMatchArray | null;

  const named = all.filter(
    (f) => f.name && (q.includes(f.name.toLowerCase().replace(/^\(\d+\)\s*/, "")) || q.includes(f.name.toLowerCase())),
  );
  if (named.length)
    add(
      "name",
      named
        .map((f) => f.name!.replace(/^\(\d+\)\s*/, ""))
        .filter((v, i, a) => a.indexOf(v) === i)
        .join(", "),
      (f) => named.some((n) => n.name === f.name),
    );
  else if (/\b(real|known|named|catalogued?|actual)\b/.test(q)) add("kind", "real objects", (f) => f.kind === "real");
  else if (/\b(simulated|injected|fake|synthetic)\b/.test(q))
    add("kind", "simulated objects", (f) => f.kind === "simulated");

  if (/\b(we missed|both missed|neither|missed by (the )?(neural|network|world model|model|our search))\b/.test(q))
    add("missed", "missed by our search", (f) => f.found === false);
  else if (/\bboth\b/.test(q)) add("pca", "found by both methods", (f) => f.pca && f.found !== false);
  else if (
    /\b(miss(ed|es)?|only (the |our )?(world )?model|not (found )?by pca|without pca|couldn't|could not)\b/.test(q)
  )
    add("pca", "missed by PCA", (f) => !f.pca && f.found !== false);

  if ((m = num(`between ${N} and ${N} ?au`))) {
    const [a, b] = [Number(m[1]), Number(m[2])].sort((x, y) => x - y) as [number, number];
    add("au", `${a} to ${b} AU away`, (f) => f.au >= a && f.au <= b);
  } else if ((m = num(`(?:beyond|farther than|further than|past|over|more than|at least) ${N} ?au`))) {
    const a = Number(m[1]);
    add("au", `beyond ${a} AU`, (f) => f.au >= a);
  } else if ((m = num(`(?:within|closer than|nearer than|under|less than|inside) ${N} ?au`))) {
    const a = Number(m[1]);
    add("au", `within ${a} AU`, (f) => f.au <= a);
  } else if (/\b(farthest|furthest|most distant)\b/.test(q)) by("farthest");
  else if (/\b(nearest|closest)\b/.test(q)) by("nearest");
  else if (/\b(far|distant)\b/.test(q)) add("au", "beyond 60 AU", (f) => f.au >= 60);

  if ((m = num(`fainter than ${N}`))) {
    const a = Number(m[1]);
    add("mag", `fainter than ${a} mag`, (f) => f.mag >= a);
  } else if ((m = num(`brighter than ${N}`))) {
    const a = Number(m[1]);
    add("mag", `brighter than ${a} mag`, (f) => f.mag <= a);
  } else if (/\b(faintest|dimmest)\b/.test(q)) by("faintest");
  else if (/\bbrightest\b/.test(q)) by("brightest");
  else if (/\b(faint|dim)\b/.test(q)) add("mag", "fainter than 21 mag", (f) => f.mag >= 21);
  else if (/\bbright\b/.test(q)) add("mag", "brighter than 20 mag", (f) => f.mag <= 20);

  if (/\b(crowded|dense|busiest)\b/.test(q))
    add("sky", "most crowded sky (Sector 13)", (f) => f.ccd.startsWith("s013"));
  else if ((m = num("sector (\\d+)"))) {
    const a = `s${m[1]!.padStart(3, "0")}`;
    add("sky", `Sector ${Number(m[1])}`, (f) => f.ccd.startsWith(a));
  }

  if (/\b(strongest|clearest|surest)\b/.test(q)) by("strongest");
  else if (/\b(weakest|barely|hardest|borderline)\b/.test(q)) by("weakest");
  else if (/\bslow(est)?\b/.test(q)) by("slowest");
  else if (/\bfast(est)?\b/.test(q)) by("fastest");
  else if (/\b(biggest (gain|improvement)|improved most|helped most)\b/.test(q)) by("gain");
  const everything = /\b(everything|all|any|show me objects)\b/.test(q);
  return { question, rules, sort, understood: rules.length > 0 || sorted || everything };
}

export const run = (r: Pick<Reading, "rules" | "sort">, all: Found[]): Found[] =>
  all.filter((f) => r.rules.every((x) => x.test(f))).sort((a, b) => ORDER[r.sort](a) - ORDER[r.sort](b));

/** Nearest in brightness, distance, motion and strength. */
export function similar(to: Found, all: Found[], n = 24): Found[] {
  const d = (f: Found) =>
    ((f.mag - to.mag) / 0.5) ** 2 +
    ((f.au - to.au) / 8) ** 2 +
    ((f.vx - to.vx) / 0.1) ** 2 +
    ((f.vy - to.vy) / 0.1) ** 2 +
    (Math.log(f.z / to.z) / 0.3) ** 2;
  return all
    .filter((f) => f.id !== to.id)
    .sort((a, b) => d(a) - d(b))
    .slice(0, n);
}
