/** Coordinates and planet orbits. */
import * as THREE from "three";
import type { V3 } from "../lib/data";

export const rad = Math.PI / 180;
/** The visitor asked their system for less motion. */
export const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
/** Ecliptic x, y, z in AU to the scene, where up is north of the planets' plane. */
export const at = (p: V3) => new THREE.Vector3(p[0], p[2], -p[1]);
export const ease = (t: number) => (t < 0.5 ? 4 * t ** 3 : 1 - (-2 * t + 2) ** 3 / 2);
export function skyDir(ra: number, dec: number): V3 {
  const e = 23.439291 * rad,
    a = ra * rad,
    d = dec * rad,
    x = Math.cos(d) * Math.cos(a),
    y = Math.cos(d) * Math.sin(a),
    z = Math.sin(d);
  return [x, y * Math.cos(e) + z * Math.sin(e), -y * Math.sin(e) + z * Math.cos(e)];
}
// a (AU), e, i, mean longitude, longitude of perihelion, node, all J2000 (Standish), and degrees moved per century
export const PLANETS: [string, number, number, number, number, number, number, number, number, number][] = [
  ["Earth", 1.0, 0.0167, 0, 100.46, 102.94, 0, 35999.37, 0x7db4ff, 0.5],
  ["Jupiter", 5.203, 0.0484, 1.3, 34.4, 14.73, 100.47, 3034.75, 0xd9b48a, 0.9],
  ["Saturn", 9.537, 0.0539, 2.49, 49.95, 92.6, 113.66, 1222.49, 0xe6d3a0, 0.8],
  ["Uranus", 19.19, 0.0473, 0.77, 313.24, 170.95, 74.02, 428.48, 0x9fdfe6, 0.65],
  ["Neptune", 30.07, 0.0086, 1.77, 304.88, 44.96, 131.78, 218.46, 0x6f8fff, 0.65],
];
export function onOrbit([, a, e, i, , w, n]: (typeof PLANETS)[number], M: number): V3 {
  let E = M;
  for (let k = 0; k < 8; k++) E -= (E - e * Math.sin(E) - M) / (1 - e * Math.cos(E));
  const x = a * (Math.cos(E) - e),
    y = a * Math.sqrt(1 - e * e) * Math.sin(E),
    o = (w - n) * rad,
    O = n * rad,
    I = i * rad;
  const u = x * Math.cos(o) - y * Math.sin(o),
    v = x * Math.sin(o) + y * Math.cos(o);
  return [
    u * Math.cos(O) - v * Math.cos(I) * Math.sin(O),
    u * Math.sin(O) + v * Math.cos(I) * Math.cos(O),
    v * Math.sin(I),
  ];
}
export function rng(seed: number) {
  return () => (seed = (seed * 16807) % 2147483647) / 2147483647;
}
