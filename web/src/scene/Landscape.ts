import * as THREE from "three";
import { CSS2DObject } from "three/examples/jsm/renderers/CSS2DRenderer.js";
import { SIDE, STEPS, sigma } from "../lib/data";
import { landFragment, landVertex } from "./shaders";

const GRID = 121,
  SPAN = 5.6,
  LINE = 6.5;
/** A landscape whose height is the signal strength around the object, seen along its path. */
export class Landscape {
  group = new THREE.Group();
  private geo = new THREE.PlaneGeometry(SPAN, SPAN, GRID - 1, GRID - 1).rotateX(-Math.PI / 2);
  private h = new THREE.BufferAttribute(new Float32Array(GRID * GRID), 1);
  mat: THREE.ShaderMaterial;
  label: CSS2DObject;
  private tag = document.createElement("div");
  private ring: THREE.Mesh<THREE.RingGeometry, THREE.MeshBasicMaterial>;
  private w: { i: number; f: number[] }[];
  constructor(name: string, color: number) {
    this.mat = new THREE.ShaderMaterial({
      vertexShader: landVertex,
      fragmentShader: landFragment,
      transparent: true,
      side: THREE.DoubleSide,
      uniforms: { line: { value: LINE }, fade: { value: 0 }, tint: { value: new THREE.Color(color) } },
    });
    this.geo.setAttribute("h", this.h);
    this.ring = new THREE.Mesh(
      new THREE.RingGeometry(2.72, 2.75, 128).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0,
        side: THREE.DoubleSide,
        depthWrite: false,
      }),
    );
    this.tag.className = "land-label";
    this.tag.innerHTML = `<b></b><span></span>`;
    this.tag.querySelector("b")!.textContent = name;
    this.label = new CSS2DObject(this.tag);
    this.group.add(new THREE.Mesh(this.geo, this.mat), this.ring, this.label);
    // smooth (Catmull-Rom) interpolation of the 41 measured pixels, precomputed per grid line
    this.w = Array.from({ length: GRID }, (_, k) => {
      const p = (k / (GRID - 1)) * (SIDE - 1),
        i = Math.min(Math.floor(p), SIDE - 2),
        t = p - i;
      return {
        i,
        f: [
          (((-t + 2) * t - 1) * t) / 2,
          ((3 * t - 5) * t * t + 2) / 2,
          (((-3 * t + 4) * t + 1) * t) / 2,
          ((t - 1) * t * t) / 2,
        ],
      };
    });
  }
  set(stack: Float32Array, step: number, tall: number) {
    const n = SIDE * SIDE,
      a = Math.min(Math.floor(step), STEPS - 1) * n,
      f = step - a / n,
      map = new Float32Array(n),
      rows = new Float32Array(SIDE * GRID),
      pos = this.geo.attributes.position as THREE.BufferAttribute;
    for (let i = 0; i < n; i++) map[i] = stack[a + i]! * (1 - f) + stack[a + n + i]! * f;
    const cl = (v: number) => Math.max(0, Math.min(SIDE - 1, v));
    for (let y = 0; y < SIDE; y++)
      for (let k = 0; k < GRID; k++) {
        const { i, f: c } = this.w[k]!;
        let s = 0;
        for (let j = 0; j < 4; j++) s += c[j]! * map[y * SIDE + cl(i + j - 1)]!;
        rows[y * GRID + k] = s;
      }
    for (let q = 0; q < GRID; q++) {
      const { i, f: c } = this.w[q]!;
      for (let k = 0; k < GRID; k++) {
        let s = 0;
        for (let j = 0; j < 4; j++) s += c[j]! * rows[cl(i + j - 1) * GRID + k]!;
        const v = q * GRID + k;
        (this.h.array as Float32Array)[v] = s;
        pos.setY(v, s * tall);
      }
    }
    this.h.needsUpdate = pos.needsUpdate = true;
    const z = map[(n - 1) / 2]!;
    this.ring.position.y = LINE * tall;
    this.label.position.set(0, Math.max(z, LINE) * tall + 0.55, 0);
    const s = this.tag.querySelector("span")!;
    s.textContent = sigma(z);
    s.className = z >= LINE ? "over" : "";
  }
  fade(v: number) {
    this.mat.uniforms.fade!.value = v;
    this.ring.material.opacity = v * 0.4;
    this.group.visible = v > 0.01;
    this.tag.style.opacity = String(v);
  }
}
