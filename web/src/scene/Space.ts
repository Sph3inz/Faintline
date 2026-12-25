/** The 3D view: the Solar System to scale with every detection in it, and the two signal landscapes of a chosen one. */
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { RenderPass } from "three/examples/jsm/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/examples/jsm/postprocessing/UnrealBloomPass.js";
import { CSS2DObject, CSS2DRenderer } from "three/examples/jsm/renderers/CSS2DRenderer.js";
import { asset, sector, STEPS, title, type Data, type Found, type Stacks } from "../lib/data";
import { solarSystem, starField } from "./backdrop";
import { at, calm, ease, skyDir } from "./geometry";
import { Landscape } from "./Landscape";
import { pointsFragment, pointsVertex } from "./shaders";
import { ringTexture } from "./textures";

export class Space {
  onPick: (f: Found) => void = () => {};
  onHover: (f: Found | null, x: number, y: number) => void = () => {};
  private renderer: THREE.WebGLRenderer;
  private labels = new CSS2DRenderer();
  private scene = new THREE.Scene();
  private world = new THREE.Group();
  private lab = new THREE.Group();
  private camera = new THREE.PerspectiveCamera(42, 1, 0.05, 4000);
  private controls: OrbitControls;
  private composer: EffectComposer;
  private bloom = new UnrealBloomPass(new THREE.Vector2(1, 1), 0.5, 0.55, 0.5);
  private cloud: THREE.Points<THREE.BufferGeometry, THREE.ShaderMaterial> | null = null;
  private found: Found[] = [];
  private goal = new Float32Array();
  private flight: {
    t: number;
    s: number;
    p0: THREE.Vector3;
    p1: THREE.Vector3;
    q0: THREE.Vector3;
    q1: THREE.Vector3;
    done?: () => void;
  } | null = null;
  private left = new Landscape("PCA", 0x5b8fd9);
  private right = new Landscape("World model", 0xffb800);
  private stack: Stacks | null = null;
  private tall = 0.2;
  private mode: "space" | "lab" = "space";
  private mix = 0;
  private step = STEPS;
  private spin = !calm;
  private marker: THREE.Sprite;
  private worldLabels: CSS2DObject[] = [];
  private raf = 0;
  private few = 0;
  private slow = 0.016;
  private drops = 0;
  private pad = [0, 0, 0];
  private want = [0, 0, 0];
  private frame = 0;
  private last = performance.now();
  private off: (() => void)[] = [];
  private caps: THREE.MeshBasicMaterial[] = [];

  constructor(private box: HTMLElement) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 1.75));
    this.renderer.setClearColor(0x000000);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.labels.domElement.className = "labels";
    box.append(this.renderer.domElement, this.labels.domElement);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    Object.assign(this.controls, {
      enableDamping: true,
      dampingFactor: 0.06,
      minDistance: 2,
      maxDistance: 330,
      zoomSpeed: 0.8,
    });
    this.controls.addEventListener("start", () => {
      this.spin = false;
      this.flight = null;
    });
    const target = new THREE.WebGLRenderTarget(1, 1, { type: THREE.HalfFloatType, samples: 2 });
    this.composer = new EffectComposer(this.renderer, target);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.composer.addPass(this.bloom);
    this.composer.addPass(new OutputPass());
    this.scene.add(this.world, this.lab);
    this.lab.add(this.left.group, this.right.group);
    this.lab.visible = false;
    this.left.group.position.x = -3.15;
    this.right.group.position.x = 3.15;
    this.left.fade(0);
    this.right.fade(0);
    this.scene.add(starField());
    this.world.add(solarSystem((text, style, at) => this.label(text, style, at)));
    this.marker = new THREE.Sprite(
      new THREE.SpriteMaterial({ map: ringTexture(), transparent: true, depthTest: false, sizeAttenuation: false }),
    );
    this.marker.scale.setScalar(0.05);
    this.marker.visible = false;
    this.world.add(this.marker);
    this.camera.position.set(-40, 190, 250);
    this.controls.target.set(0, 0, 0);
    const listen = <K extends keyof HTMLElementEventMap>(k: K, f: (e: HTMLElementEventMap[K]) => void) => {
      const el = this.renderer.domElement;
      el.addEventListener(k, f);
      this.off.push(() => el.removeEventListener(k, f));
    };
    let down = [0, 0];
    listen("pointerdown", (e) => void (down = [e.clientX, e.clientY]));
    listen("pointerup", (e) => {
      if (Math.hypot(e.clientX - down[0]!, e.clientY - down[1]!) < 5) {
        const f = this.near(e.clientX, e.clientY);
        if (f) this.onPick(f);
      }
    });
    listen("pointermove", (e) => {
      if (e.buttons) return;
      const f = this.near(e.clientX, e.clientY);
      this.renderer.domElement.style.cursor = f ? "pointer" : "grab";
      this.onHover(f, e.clientX, e.clientY);
    });
    listen("pointerleave", () => this.onHover(null, 0, 0));
    const ro = new ResizeObserver(() => this.resize());
    ro.observe(box);
    this.off.push(() => ro.disconnect());
    this.resize();
    this.loop();
  }

  private label(text: string, cls: string, p: THREE.Vector3) {
    const d = document.createElement("div");
    d.className = `space-label ${cls}`;
    d.textContent = text;
    const o = new CSS2DObject(d);
    o.position.copy(p);
    this.world.add(o);
    this.worldLabels.push(o);
    return d;
  }

  setData(d: Data) {
    this.found = d.found;
    const n = d.found.length,
      p = new Float32Array(n * 3),
      size = new Float32Array(n),
      hue = new Float32Array(n);
    this.goal = new Float32Array(n).fill(1);
    d.found.forEach((f, i) => {
      const v = at(f.pos);
      p.set([v.x, v.y, v.z], i * 3);
      hue[i] = f.kind === "real" ? 2 : f.found === false ? 3 : f.pca ? 1 : 0;
      size[i] = f.kind === "real" ? 9 : 2.6 + Math.min(Math.max(Math.log2(f.z / 6), 0), 3) * 1.1;
      if (f.kind === "real") this.label(title(f), "real", v);
    });
    const g = new THREE.BufferGeometry();
    for (const [k, a, w] of [
      ["position", p, 3],
      ["size", size, 1],
      ["hue", hue, 1],
      ["on", new Float32Array(n).fill(0), 1],
    ] as const)
      g.setAttribute(k, new THREE.BufferAttribute(a, w));
    const layer = [2, 1, 3, 0]; // grey underneath, then blue, gold, green
    g.setIndex([...d.found.keys()].sort((a, b) => layer[hue[a]!]! - layer[hue[b]!]!));
    this.cloud = new THREE.Points(
      g,
      new THREE.ShaderMaterial({
        vertexShader: pointsVertex,
        fragmentShader: pointsFragment,
        transparent: true,
        depthWrite: false,
        uniforms: { px: { value: this.renderer.getPixelRatio() }, few: { value: 0 }, beat: { value: 0 } },
      }),
    );
    this.cloud.frustumCulled = false;
    this.world.add(this.cloud);
    // each searched field: the beam TESS looked along, with its real picture hung at 86 AU
    for (const f of d.fields) {
      const e = at(f.earth),
        far = f.corners.map(([ra, dec]) => at(skyDir(ra, dec)).multiplyScalar(86).add(e)),
        edge: THREE.Vector3[] = [];
      far.forEach((v, i) => edge.push(e, v, v, far[(i + 1) % 4]!));
      this.world.add(
        new THREE.LineSegments(
          new THREE.BufferGeometry().setFromPoints(edge),
          new THREE.LineBasicMaterial({ color: 0xfec700, transparent: true, opacity: 0.3 }),
        ),
      );
      const cap = new THREE.BufferGeometry().setFromPoints(far);
      cap.setAttribute("uv", new THREE.Float32BufferAttribute([0, 1, 1, 1, 1, 0, 0, 0], 2));
      cap.setIndex([0, 1, 2, 0, 2, 3]);
      const m = new THREE.MeshBasicMaterial({
        color: new THREE.Color(2.1, 1.75, 1.25),
        transparent: true,
        opacity: 0,
        side: THREE.DoubleSide,
        depthWrite: false,
      });
      this.caps.push(m);
      this.world.add(new THREE.Mesh(cap, m));
      new THREE.TextureLoader().load(asset(`sky_${f.ccd}.jpg`), (t) => {
        t.colorSpace = THREE.SRGBColorSpace;
        t.anisotropy = 8;
        m.map = t;
        m.needsUpdate = true;
        m.opacity = 0.85;
      });
      if (f.tested.length)
        this.label(`${sector(f.ccd)}, the real TESS image`, "field", far.reduce((a, v) => (v.y < a.y ? v : a)).clone());
    }
    const f0 = d.fields[0];
    if (f0) {
      const c = f0.corners[0]!,
        ax = at(skyDir(c[0], c[1])).setY(0).normalize();
      this.side.set(-ax.z, 0, ax.x).addScaledVector(ax, 0.35).normalize();
    }
    this.home(0);
    if (!calm) {
      this.camera.position.multiplyScalar(1.7);
      this.home(3);
    }
  }

  /** Side-on to the beams, so both reach across the view; the scene sits above the search card. */
  private side = new THREE.Vector3(0, 0, 1);
  private lift = -24;
  private fly(p: THREE.Vector3, q: THREE.Vector3, s = 1.8, done?: () => void) {
    if (calm || s === 0) {
      this.camera.position.copy(p);
      this.controls.target.copy(q);
      this.flight = null;
      done?.();
    } else
      this.flight = { t: 0, s, p0: this.camera.position.clone(), p1: p, q0: this.controls.target.clone(), q1: q, done };
  }
  home(s = 1.8) {
    this.mode = "space";
    this.marker.visible = false;
    const q = new THREE.Vector3(0, this.lift, 0),
      d = 205 / Math.min(1, this.camera.aspect / 1.35);
    this.fly(
      this.side
        .clone()
        .multiplyScalar(d)
        .add(new THREE.Vector3(0, d * 0.42, 0))
        .add(q),
      q,
      s,
    );
    this.spin = !calm;
  }

  show(list: Found[] | null) {
    this.few = list && list.length < 600 ? 1 : 0;
    const on = list && new Set(list.map((f) => f.id));
    this.found.forEach((f, i) => (this.goal[i] = !on || on.has(f.id) ? 1 : 0));
  }
  mark(f: Found | null) {
    this.marker.visible = !!f && this.mode === "space";
    if (f) this.marker.position.copy(at(f.pos));
  }

  /** Fly to the object, then open its two landscapes once the evidence is here. */
  open(f: Found, stack: Promise<Stacks>): Promise<void> {
    this.spin = false;
    const enter = async () => {
      const s = await stack;
      this.stack = s;
      this.tall = 2.9 / Math.max(f.z, 9);
      this.setStep(0);
      this.mode = "lab";
      this.marker.visible = false;
      const { clientWidth: w, clientHeight: h } = this.box,
        free = Math.max(w - this.want[0]! - this.want[1]!, 260) / h,
        far = Math.max(12.5, 18.4 / free);
      this.camera.position.set(-far * 0.5, far * 0.9, far);
      this.fly(new THREE.Vector3(0, far * 0.47, far * 0.86), new THREE.Vector3(0, 0.2, 0), 1.5);
    };
    if (this.mode === "lab") return enter();
    this.mark(f);
    const p = at(f.pos),
      from = this.camera.position.clone().sub(p).normalize();
    return new Promise((ok, no) => this.fly(p.clone().addScaledVector(from, 5), p, 1.5, () => enter().then(ok, no)));
  }
  setStep(s: number) {
    this.step = s;
    if (!this.stack) return;
    this.left.set(this.stack.pca, s, this.tall);
    this.right.set(this.stack.model, s, this.tall);
  }

  private near(x: number, y: number): Found | null {
    if (this.mode !== "space" || !this.found.length) return null;
    const r = this.box.getBoundingClientRect(),
      v = new THREE.Vector3();
    let best: Found | null = null,
      d = 14;
    this.found.forEach((f, i) => {
      if (!this.goal[i]) return;
      v.copy(at(f.pos)).project(this.camera);
      if (v.z > 1) return;
      const k = Math.hypot(((v.x + 1) / 2) * r.width + r.left - x, ((1 - v.y) / 2) * r.height + r.top - y);
      if (k < d) ((d = k), (best = f));
    });
    return best;
  }
  /** Hide labels that would sit on top of one already placed. */
  private declutter() {
    const { clientWidth: w, clientHeight: h } = this.box,
      v = new THREE.Vector3(),
      put: number[][] = [];
    for (const l of [...this.worldLabels].reverse()) {
      v.copy(l.position).project(this.camera);
      const x = ((v.x + 1) / 2) * w,
        y = ((1 - v.y) / 2) * h,
        half = (l.element.textContent!.length * 7.4) / 2;
      const ok =
        this.mix < 0.1 &&
        this.world.visible &&
        v.z < 1 &&
        put.every(([a, b, c]) => Math.abs(a! - x) > c! + half || Math.abs(b! - y) > 17);
      l.visible = ok;
      if (ok) put.push([x, y, half]);
    }
  }
  /** Keep the scene centred in the part of the window that panels leave free. */
  inset(left: number, right: number, bottom = 0) {
    this.want = [left, right, bottom];
  }
  private aim(k: number) {
    const { clientWidth: w, clientHeight: h } = this.box;
    this.pad = this.pad.map((v, i) => v + (this.want[i]! - v) * k);
    const s = (this.pad[1]! - this.pad[0]!) / 2,
      u = this.pad[2]! / 2;
    if (Math.abs(s) + u > 0.5) this.camera.setViewOffset(w, h, s, u, w, h);
    else this.camera.clearViewOffset();
  }
  /** Trade sharpness for smooth motion on slower graphics chips, and take it back when there is room. */
  private pace(dt: number) {
    if (document.hidden || dt >= 0.05) return; // a browser slowing a background page says nothing about the graphics chip
    this.slow += (dt - this.slow) * 0.04;
    const q = this.renderer.getPixelRatio(),
      top = Math.min(devicePixelRatio, 1.75);
    if (this.frame % 120 !== 119) return;
    const next =
      this.slow > 0.024
        ? Math.max(Math.min(1, top), q * 0.88)
        : this.slow < 0.0175 && this.drops < 3
          ? Math.min(top, q * 1.12)
          : q;
    if (Math.abs(next - q) < 0.01) return;
    if (next < q) this.drops++;
    this.renderer.setPixelRatio(next);
    if (this.cloud) this.cloud.material.uniforms.px!.value = next;
    this.resize();
  }
  private resize() {
    const { clientWidth: w, clientHeight: h } = this.box;
    if (!w || !h) return;
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h);
    this.composer.setPixelRatio(this.renderer.getPixelRatio());
    this.composer.setSize(w, h);
    this.labels.setSize(w, h);
  }

  private loop = () => {
    this.raf = requestAnimationFrame(this.loop);
    const now = performance.now(),
      real = Math.min((now - this.last) / 1000, 0.5),
      dt = Math.min(real, 0.05);
    this.last = now;
    if (this.flight) {
      const f = this.flight;
      f.t = Math.min(1, f.t + real / f.s);
      const k = ease(f.t);
      this.camera.position.lerpVectors(f.p0, f.p1, k);
      this.controls.target.lerpVectors(f.q0, f.q1, k);
      if (f.t === 1) {
        this.flight = null;
        f.done?.();
      }
    }
    this.pace(dt);
    this.aim(calm ? 1 : Math.min(1, dt * 4));
    this.controls.autoRotate = this.spin && !this.flight && this.mode === "space";
    this.controls.autoRotateSpeed = 0.35;
    this.controls.update(dt);
    this.mix += ((this.mode === "lab" ? 1 : 0) - this.mix) * (calm ? 1 : Math.min(1, real * 5));
    this.world.visible = this.mix < 0.6;
    this.lab.visible = this.mix > 0.02;
    this.left.fade(this.mix);
    this.right.fade(this.mix);
    if (this.frame++ % 8 === 0) this.declutter();
    if (this.cloud) {
      const a = this.cloud.geometry.attributes.on as THREE.BufferAttribute,
        v = a.array as Float32Array,
        k = Math.min(1, dt * 6);
      for (let i = 0; i < v.length; i++) v[i]! += (this.goal[i]! - v[i]!) * k;
      a.needsUpdate = true;
      this.cloud.material.uniforms.few!.value += (this.few - this.cloud.material.uniforms.few!.value) * k;
      this.cloud.material.uniforms.beat!.value = calm ? 0 : Math.sin(now / 700);
    }
    this.bloom.strength = 0.55 - 0.2 * this.mix;
    this.composer.render(dt);
    this.labels.render(this.scene, this.camera);
  };
  dispose() {
    cancelAnimationFrame(this.raf);
    this.off.forEach((f) => f());
    this.controls.dispose();
    this.composer.dispose();
    this.renderer.dispose();
    this.box.replaceChildren();
  }
  get at() {
    return { mode: this.mode, step: this.step, found: this.found.length, calls: this.renderer.info.render.calls };
  }
}
