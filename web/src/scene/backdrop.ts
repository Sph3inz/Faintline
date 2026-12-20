/** Everything behind the detections: stars, the Sun, the planets and the Kuiper belt. */
import * as THREE from "three";
import { at, onOrbit, PLANETS, rad, rng } from "./geometry";
import { glowTexture } from "./textures";

type Label = (text: string, style: string, at: THREE.Vector3) => void;

/** Stars are an illustration, but the bright band lies where the Milky Way really is. */
export function starField(): THREE.Points {
  const r = rng(11),
    n = 14000,
    p = new Float32Array(n * 3),
    c = new Float32Array(n * 3),
    pole = at([-0.8676, -0.0003, 0.4971]).normalize(),
    a = new THREE.Vector3(0, 1, 0).cross(pole).normalize(),
    b = pole.clone().cross(a);
  for (let i = 0; i < n; i++) {
    const band = i < n * 0.66,
      l = r() * 2 * Math.PI,
      s = band ? (r() + r() + r() - 1.5) * 0.2 : r() * 2 - 1,
      k = Math.sqrt(1 - s * s),
      v = a
        .clone()
        .multiplyScalar(Math.cos(l) * k)
        .addScaledVector(b, Math.sin(l) * k)
        .addScaledVector(pole, s)
        .multiplyScalar(1500),
      m = (band ? 0.13 : 0.09) + r() ** 7 * 0.75,
      w = r();
    p.set([v.x, v.y, v.z], i * 3);
    c.set([m * (0.85 + 0.15 * w), m * 0.9, m * (1 - 0.2 * w)], i * 3);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute("position", new THREE.BufferAttribute(p, 3));
  g.setAttribute("color", new THREE.BufferAttribute(c, 3));
  return new THREE.Points(
    g,
    new THREE.PointsMaterial({
      size: 1.5,
      sizeAttenuation: false,
      vertexColors: true,
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    }),
  );
}

/** The planets where they were in late 2019, with dust that only illustrates the Kuiper belt. */
export function solarSystem(label: Label): THREE.Group {
  const group = new THREE.Group();
  const glow = new THREE.Sprite(
    new THREE.SpriteMaterial({
      map: glowTexture(),
      color: 0xffd27a,
      transparent: true,
      blending: THREE.AdditiveBlending,
      depthWrite: false,
    }),
  );
  glow.scale.setScalar(13);
  group.add(
    glow,
    new THREE.Mesh(new THREE.SphereGeometry(0.75, 32, 16), new THREE.MeshBasicMaterial({ color: 0xfff1c9 })),
  );
  label("Sun", "", new THREE.Vector3());
  for (const p of PLANETS) {
    const M = (p[4] - p[5] + (p[7] * 19.7) / 100) * rad,
      ring = Array.from({ length: 257 }, (_, k) => at(onOrbit(p, (k / 256) * 2 * Math.PI))),
      here = at(onOrbit(p, M % (2 * Math.PI)));
    group.add(
      new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(ring),
        new THREE.LineBasicMaterial({ color: p[8], transparent: true, opacity: 0.34 }),
      ),
    );
    const ball = new THREE.Mesh(new THREE.SphereGeometry(p[9], 24, 12), new THREE.MeshBasicMaterial({ color: p[8] }));
    ball.position.copy(here);
    group.add(ball);
    if (p[0] !== "Earth") label(p[0], "", here);
  }
  const r = rng(5),
    n = 5200,
    q = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    const d = 39 + (r() + r()) * 4.6,
      l = r() * 2 * Math.PI,
      v = at([d * Math.cos(l), d * Math.sin(l), d * (r() + r() + r() - 1.5) * 0.16]);
    q.set([v.x, v.y, v.z], i * 3);
  }
  group.add(
    new THREE.Points(
      new THREE.BufferGeometry().setAttribute("position", new THREE.BufferAttribute(q, 3)),
      new THREE.PointsMaterial({
        color: 0x9a93a8,
        size: 1.3,
        sizeAttenuation: false,
        transparent: true,
        opacity: 0.2,
        depthWrite: false,
      }),
    ),
  );
  label("Kuiper belt (illustration)", "quiet", at([-31, 31, 0]));
  return group;
}
