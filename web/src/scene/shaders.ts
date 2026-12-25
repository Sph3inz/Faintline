/** GLSL for the detections and the signal landscapes. */
export const pointsVertex = `
attribute float size, on, hue; varying float vOn, vHue; uniform float px, beat, few;
void main() { vOn = on; vHue = hue; vec4 p = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * p;
  gl_PointSize = px * clamp(size * (1.0 + 0.12 * beat * on) * mix(1.0, 1.7, few * on) * 190.0 / -p.z, mix(2.6, 7.0, few * on), 24.0) * mix(0.5, 1.0, on); }`;
export const pointsFragment = `
varying float vOn, vHue; void main() { float d = length(gl_PointCoord - 0.5) * 2.0; if (d > 1.0) discard;
  vec3 c = vHue < 0.5 ? vec3(1.0, 0.80, 0.06) : vHue < 1.5 ? vec3(0.16, 0.42, 1.0) : vHue < 2.5 ? vec3(0.55, 1.0, 0.62) : vec3(0.48, 0.5, 0.6);
  float core = smoothstep(0.42, 0.2, d), halo = pow(1.0 - d, 2.4); vec3 k = c * (1.0 + 0.15 * core);
  gl_FragColor = vec4(k, (core * 0.75 + halo * 0.35) * mix(0.07, vHue < 0.5 ? 0.95 : vHue < 1.5 ? 0.42 : 1.0, vOn)); }`;
export const landVertex = `
attribute float h; varying float vH; varying vec2 vP; void main() { vH = h; vP = position.xz; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
export const landFragment = `
varying float vH; varying vec2 vP; uniform float line, fade; uniform vec3 tint;
void main() { float t = clamp(vH / line, -0.6, 2.2); vec3 low = vec3(0.028, 0.032, 0.05), mid = tint * 0.30, hot = tint * 1.15;
  vec3 c = mix(low, mid, smoothstep(0.05, 0.62, t)); c = mix(c, hot, smoothstep(0.6, 1.05, t)); c += vec3(1.0, 0.95, 0.8) * smoothstep(1.05, 2.1, t) * 0.8;
  vec2 g = abs(fract(vP * 4.0 - 0.5) - 0.5) / fwidth(vP * 4.0); float w = 1.0 - min(min(g.x, g.y), 1.0); c += tint * w * (0.10 + 0.25 * clamp(t, 0.0, 1.0));
  float ring = 1.0 - min(abs(vH - line) / max(fwidth(vH), 0.0001) / 1.6, 1.0); c = mix(c, vec3(1.0), ring * 0.85);
  float r = length(vP) / 2.9; gl_FragColor = vec4(c, (1.0 - smoothstep(0.72, 1.0, r)) * fade); }`;
