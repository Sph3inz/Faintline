/** Small textures drawn in code. */
import * as THREE from "three";

function canvas(draw: (g: CanvasRenderingContext2D) => void) {
  const c = document.createElement("canvas");
  c.width = c.height = 128;
  draw(c.getContext("2d")!);
  return new THREE.CanvasTexture(c);
}
export const glowTexture = () =>
  canvas((g) => {
    const r = g.createRadialGradient(64, 64, 0, 64, 64, 64);
    r.addColorStop(0, "rgba(255,255,255,.9)");
    r.addColorStop(0.2, "rgba(255,255,255,.28)");
    r.addColorStop(1, "rgba(255,255,255,0)");
    g.fillStyle = r;
    g.fillRect(0, 0, 128, 128);
  });
export const ringTexture = () =>
  canvas((g) => {
    g.strokeStyle = "#ffe922";
    g.lineWidth = 5;
    g.beginPath();
    g.arc(64, 64, 50, 0, Math.PI * 2);
    g.stroke();
  });
