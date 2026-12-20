import { describe, expect, it } from "vitest";
import { BYTES, SIDE, STEPS, cumulate, recall, type Found } from "./data";
import { read, run, similar } from "./search";

const make = (o: Partial<Found>): Found => ({
  id: "a",
  kind: "simulated",
  ccd: "s018-c1-4",
  index: 0,
  x: 0,
  y: 0,
  z: 8,
  zp: 7,
  pca: true,
  quarters: [],
  vx: -0.3,
  vy: 0,
  mag: 20,
  au: 40,
  err: 0,
  pos: [0, 0, 0],
  ra: 0,
  dec: 0,
  path: [],
  scale: [1, 1],
  ...o,
});
const all = [
  make({ id: "1", kind: "real", name: "(24835) 1995 SM55", z: 23 }),
  make({ id: "2", pca: false, mag: 21.4, au: 70, z: 6.7 }),
  make({ id: "3", ccd: "s013-c1-4", au: 62, mag: 20.5, z: 9 }),
  make({ id: "4", pca: false, au: 35, mag: 21.1, z: 7 }),
];
const ids = (q: string) =>
  run(read(q, all), all)
    .map((f) => f.id)
    .join("");

describe("search", () => {
  it("reads filters", () => {
    expect(ids("Faint objects PCA missed")).toBe("42");
    expect(ids("missed by PCA beyond 60 AU")).toBe("2");
    expect(ids("real known objects")).toBe("1");
    expect(ids("between 80 and 60 au")).toBe("32");
    expect(ids("in the crowded sky")).toBe("3");
    expect(ids("find 1995 SM55")).toBe("1");
    expect(ids("fainter than 21.2")).toBe("2");
  });
  it("sorts", () => {
    expect(ids("the farthest")).toBe("2314");
    expect(ids("weakest")).toBe("2431");
  });
  it("admits when it did not understand", () => expect(read("what is love", all).understood).toBe(false));
  it("finds similar ones without the object itself", () => expect(similar(all[1]!, all, 1)[0]!.id).toBe("3"));
});
describe("evidence", () => {
  it("adds slices up to the scored map", () => {
    const c = cumulate(new Int8Array(BYTES).fill(2), 0.5);
    expect(c[STEPS * SIDE * SIDE]).toBeCloseTo(STEPS);
    expect(c[0]).toBe(0);
  });
  it("counts every tested object", () => {
    const r = recall(
      Array.from({ length: 40 }, (_, i) => [20.1, i < 30 ? 1 : 0, i < 10 ? 1 : 0] as [number, number, number]),
    );
    expect(r).toEqual([{ mag: 20.25, n: 40, model: 0.75, pca: 0.25 }]);
  });
});
