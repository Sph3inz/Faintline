import { SIDE, STEPS, type Found } from "../lib/data";

/** Signal strength, in sigma, at which we count a find. */
export const LINE = 6.5;
const MIDDLE = (SIDE * SIDE - 1) / 2;
export const count = (n: number) => n.toLocaleString("en");
export const EXAMPLES = [
  "Faint objects that PCA missed",
  "Real known objects",
  "Beyond 60 AU in the crowded sky",
  "The weakest signals it still found",
];
/** Signal strength at the object after `step` time slices. */
export const strength = (s: Float32Array, step: number) => {
  const a = Math.min(Math.floor(step), STEPS - 1),
    f = step - a,
    n = SIDE * SIDE;
  return s[a * n + MIDDLE]! * (1 - f) + s[(a + 1) * n + MIDDLE]! * f;
};
/** Colour class of a detection: real, found by both, or only by our model. */
export const dot = (f: Found) => (f.kind === "real" ? "real" : f.pca ? "both" : "only");
