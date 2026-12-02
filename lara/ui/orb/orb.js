// WebGL Orb component with monochrome grey theme, flat taskbar line mode & 15s inactivity timer.
//
// Behaviour per state:
//   idle      → floating silver orb, morphs to flat taskbar line after 15s of inactivity
//   listening → unrolls/morphs back from taskbar line to full circle, strong fluid surface distortion
//   thinking  → high-frequency liquid shimmer & rapid rotation
//   speaking  → pulsing energy waves & speech-reactive ripple expansion

'use strict';

const VERTEX_SHADER = `
precision highp float;
attribute vec2 position;
attribute vec2 uv;
varying vec2 vUv;
void main() {
  vUv = uv;
  gl_Position = vec4(position, 0.0, 1.0);
}
`;

const FRAGMENT_SHADER = `
precision highp float;

uniform float iTime;
uniform vec3 iResolution;
uniform float hue;
uniform float hover;
uniform float rot;
uniform float hoverIntensity;
uniform vec3 backgroundColor;
uniform float opacity;
uniform float pulse;
uniform float flatProgress; // 0.0 = circle orb, 1.0 = flat line on taskbar border
varying vec2 vUv;

vec3 hash33(vec3 p3) {
  p3 = fract(p3 * vec3(0.1031, 0.11369, 0.13787));
  p3 += dot(p3, p3.yxz + 19.19);
  return -1.0 + 2.0 * fract(vec3(
    p3.x + p3.y,
    p3.x + p3.z,
    p3.y + p3.z
  ) * p3.zyx);
}

float snoise3(vec3 p) {
  const float K1 = 0.333333333;
  const float K2 = 0.166666667;
  vec3 i = floor(p + (p.x + p.y + p.z) * K1);
  vec3 d0 = p - (i - (i.x + i.y + i.z) * K2);
  vec3 e = step(vec3(0.0), d0 - d0.yzx);
  vec3 i1 = e * (1.0 - e.zxy);
  vec3 i2 = 1.0 - e.zxy * (1.0 - e);
  vec3 d1 = d0 - (i1 - K2);
  vec3 d2 = d0 - (i2 - K1);
  vec3 d3 = d0 - 0.5;
  vec4 h = max(0.6 - vec4(
    dot(d0, d0),
    dot(d1, d1),
    dot(d2, d2),
    dot(d3, d3)
  ), 0.0);
  vec4 n = h * h * h * h * vec4(
    dot(d0, hash33(i)),
    dot(d1, hash33(i + i1)),
    dot(d2, hash33(i + i2)),
    dot(d3, hash33(i + 1.0))
  );
  return dot(vec4(31.316), n);
}

vec4 extractAlpha(vec3 colorIn) {
  float a = max(max(colorIn.r, colorIn.g), colorIn.b);
  return vec4(colorIn.rgb / (a + 1e-5), a);
}

// ── Color Palette ─────────────────────────────────────────────────────────────
const vec3 baseColor1 = vec3(0.95, 0.96, 0.98); // Bright Metallic Silver / White
const vec3 baseColor2 = vec3(0.55, 0.58, 0.62); // Slate Grey
const vec3 baseColor3 = vec3(0.12, 0.14, 0.18); // Dark Charcoal Shadow

const float innerRadius = 0.6;
const float noiseScale = 0.65;

float light1(float intensity, float attenuation, float dist) {
  return intensity / (1.0 + dist * attenuation);
}
float light2(float intensity, float attenuation, float dist) {
  return intensity / (1.0 + dist * dist * attenuation);
}

vec4 draw(vec2 uv) {
  vec3 color1 = baseColor1;
  vec3 color2 = baseColor2;
  vec3 color3 = baseColor3;

  float ang = atan(uv.y, uv.x);
  float len = length(uv);
  float invLen = len > 0.0 ? 1.0 / len : 0.0;

  float bgLuminance = dot(backgroundColor, vec3(0.299, 0.587, 0.114));

  float n0 = snoise3(vec3(uv * noiseScale, iTime * 0.5)) * 0.5 + 0.5;
  
  float effectiveRadius = mix(innerRadius, innerRadius + 0.15 * pulse, 0.5 + 0.5 * sin(iTime * 4.0));
  float r0 = mix(mix(effectiveRadius, 1.0, 0.4), mix(effectiveRadius, 1.0, 0.6), n0);
  
  float d0 = distance(uv, (r0 * invLen) * uv);
  float v0 = light1(1.0 + pulse * 0.5, 10.0, d0);
  v0 *= smoothstep(r0 * 1.05, r0, len);
  float innerFade = smoothstep(r0 * 0.8, r0 * 0.95, len);
  v0 *= mix(innerFade, 1.0, bgLuminance * 0.7);
  float cl = cos(ang + iTime * 2.0) * 0.5 + 0.5;

  float a = iTime * -1.0;
  vec2 pos = vec2(cos(a), sin(a)) * r0;
  float d = distance(uv, pos);
  float v1 = light2(1.5 + pulse, 5.0, d);
  v1 *= light1(1.0, 50.0, d0);

  float v2 = smoothstep(1.0, mix(effectiveRadius, 1.0, n0 * 0.5), len);
  float v3 = smoothstep(effectiveRadius, mix(effectiveRadius, 1.0, 0.5), len);

  vec3 colBase = mix(color1, color2, cl);
  float fadeAmount = mix(1.0, 0.1, bgLuminance);

  vec3 darkCol = mix(color3, colBase, v0);
  darkCol = (darkCol + v1) * v2 * v3;
  darkCol = clamp(darkCol, 0.0, 1.0);

  vec3 lightCol = (colBase + v1) * mix(1.0, v2 * v3, fadeAmount);
  lightCol = mix(backgroundColor, lightCol, v0);
  lightCol = clamp(lightCol, 0.0, 1.0);

  vec3 finalCol = mix(darkCol, lightCol, bgLuminance);

  float gray = dot(finalCol, vec3(0.299, 0.587, 0.114));
  vec3 monoCol = vec3(gray);

  return extractAlpha(monoCol);
}

vec4 mainImage(vec2 fragCoord) {
  vec2 center = iResolution.xy * 0.5;
  float size = min(iResolution.x, iResolution.y);
  vec2 rawUv = (fragCoord - center) / size * 2.0;

  // Position & scale transformation: morphs from circle to flat line sitting on taskbar
  float posY = mix(0.0, -0.78, flatProgress);
  vec2 baseUv = vec2(rawUv.x, rawUv.y - posY);

  float scaleX = mix(1.0, 3.2, flatProgress);
  float scaleY = mix(1.0, 0.07, flatProgress);

  vec2 uv = vec2(baseUv.x / scaleX, baseUv.y / scaleY);

  float angle = rot * (1.0 - flatProgress);
  float s = sin(angle);
  float c = cos(angle);
  uv = vec2(c * uv.x - s * uv.y, s * uv.x + c * uv.y);

  float effectiveHover = hover * (1.0 - flatProgress);
  uv.x += effectiveHover * hoverIntensity * 0.12 * sin(uv.y * 12.0 + iTime * 3.0);
  uv.y += effectiveHover * hoverIntensity * 0.12 * sin(uv.x * 12.0 + iTime * 3.0);

  vec4 col = draw(uv);

  // Boost to pure glowing metallic white line when flattened along taskbar
  if (flatProgress > 0.01) {
    vec3 brightWhite = vec3(0.98, 0.99, 1.0);
    col.rgb = mix(col.rgb, brightWhite * col.a, flatProgress * 0.65);
  }

  return col;
}

void main() {
  vec2 fragCoord = vUv * iResolution.xy;
  vec4 col = mainImage(fragCoord);
  gl_FragColor = vec4(col.rgb * col.a * opacity, col.a * opacity);
}
`;

// ── State Configuration ──────────────────────────────────────────────────────

const STATE_OPACITY = {
  idle: 0.85,
  listening: 1.0,
  thinking: 1.0,
  speaking: 1.0,
};

const HOVER_INTENSITY = {
  idle: 0.1,
  listening: 1.8,
  thinking: 0.8,
  speaking: 1.2,
};

const EASE = 0.12;
const OPACITY_EASE = 0.10;
const FLAT_EASE = 0.08;
const BASE_ROTATION_SPEED = 0.3;

const BG_COLOR = [0.0, 0.0, 0.0];

// ── WebGL Setup ──────────────────────────────────────────────────────────────

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
    throw new Error(gl.getShaderInfoLog(shader) || 'shader compile failed');
  }
  return shader;
}

function createProgram(gl) {
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX_SHADER));
  gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) {
    throw new Error(gl.getProgramInfoLog(program) || 'program link failed');
  }
  return program;
}

// ── Inactivity Timer ────────────────────────────────────────────────────────
const INACTIVITY_DELAY_MS = 5000; // 5 seconds
let inactivityTimer = null;

class Orb {
  constructor(canvas) {
    this.canvas = canvas;
    this.gl = canvas.getContext('webgl', {
      alpha: true,
      premultipliedAlpha: true,
      antialias: true,
    });
    if (!this.gl) throw new Error('WebGL unavailable');

    const gl = this.gl;
    gl.clearColor(0, 0, 0, 0);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);

    this.program = createProgram(gl);
    gl.useProgram(this.program);

    const buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
      -1, -1, 0, 0,
       3, -1, 2, 0,
      -1,  3, 0, 2,
    ]), gl.STATIC_DRAW);

    const stride = 4 * 4;
    const pos = gl.getAttribLocation(this.program, 'position');
    gl.enableVertexAttribArray(pos);
    gl.vertexAttribPointer(pos, 2, gl.FLOAT, false, stride, 0);

    const uv = gl.getAttribLocation(this.program, 'uv');
    gl.enableVertexAttribArray(uv);
    gl.vertexAttribPointer(uv, 2, gl.FLOAT, false, stride, 2 * 4);

    this.u = {};
    for (const name of [
      'iTime', 'iResolution', 'hue', 'hover', 'rot',
      'hoverIntensity', 'backgroundColor', 'opacity', 'pulse', 'flatProgress',
    ]) {
      this.u[name] = gl.getUniformLocation(this.program, name);
    }

    this.target = { state: 'idle', input: 0, output: 0 };
    this.targetFlat = 1.0;

    this.shown = {
      hover: 0,
      hoverIntensity: 0.1,
      opacity: 0.85,
      pulse: 0,
      flatProgress: 1.0,
    };

    this.rotation = 0;
    this.lastFrame = 0;

    window.addEventListener('resize', () => this.resize());
    this.resize();

    this.startInactivityTimer();
  }

  startInactivityTimer() {
    this.resetInactivityTimer();
    inactivityTimer = setTimeout(() => {
      this.targetFlat = 1.0; // Lay flat on taskbar after 15s inactivity
    }, INACTIVITY_DELAY_MS);
  }

  resetInactivityTimer() {
    if (inactivityTimer) {
      clearTimeout(inactivityTimer);
      inactivityTimer = null;
    }
  }

  update(message) {
    if (typeof message.state === 'string' && message.state in STATE_OPACITY) {
      this.target.state = message.state;

      if (message.state === 'idle') {
        this.startInactivityTimer();
      } else {
        // Any non-idle state (listening, thinking, speaking) wakes orb up immediately
        this.resetInactivityTimer();
        this.targetFlat = 0.0;
      }
    }
    if (typeof message.input === 'number') {
      this.target.input = Math.min(1, Math.max(0, message.input));
      if (message.input > 0.05) {
        this.resetInactivityTimer();
        this.targetFlat = 0.0;
      }
    }
    if (typeof message.output === 'number') {
      this.target.output = Math.min(1, Math.max(0, message.output));
      if (message.output > 0.05) {
        this.resetInactivityTimer();
        this.targetFlat = 0.0;
      }
    }
  }

  resize() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(window.innerWidth * dpr));
    const h = Math.max(1, Math.round(window.innerHeight * dpr));
    if (this.canvas.width === w && this.canvas.height === h) return;
    this.canvas.width = w;
    this.canvas.height = h;
    this.canvas.style.width = window.innerWidth + 'px';
    this.canvas.style.height = window.innerHeight + 'px';
    this.gl.viewport(0, 0, this.gl.drawingBufferWidth, this.gl.drawingBufferHeight);
  }

  frame(now) {
    const gl = this.gl;
    const dt = this.lastFrame ? (now - this.lastFrame) * 0.001 : 0;
    this.lastFrame = now;

    const state = this.target.state;
    const energy = Math.max(this.target.input, this.target.output);

    const targetHover = (state === 'listening')
      ? 1.0
      : (state === 'speaking' ? 0.7 + energy * 0.5 : 0.0);
    this.shown.hover += (targetHover - this.shown.hover) * EASE;

    const targetIntensity = HOVER_INTENSITY[state] || 0.1;
    this.shown.hoverIntensity += (targetIntensity - this.shown.hoverIntensity) * EASE;

    const targetOpacity = STATE_OPACITY[state] || 0.85;
    this.shown.opacity += (targetOpacity - this.shown.opacity) * OPACITY_EASE;

    const targetPulse = (state === 'speaking') ? 0.6 + energy * 0.8 : (state === 'thinking' ? 0.4 : 0.0);
    this.shown.pulse += (targetPulse - this.shown.pulse) * EASE;

    this.shown.flatProgress += (this.targetFlat - this.shown.flatProgress) * FLAT_EASE;

    let speed = BASE_ROTATION_SPEED;
    if (state === 'listening') speed = 0.0;
    if (state === 'thinking') speed = 2.5;
    if (state === 'speaking') speed = 1.5 + energy * 2.0;

    this.rotation += dt * speed;

    const w = gl.drawingBufferWidth;
    const h = gl.drawingBufferHeight;

    gl.uniform1f(this.u.iTime, now * 0.001);
    gl.uniform3f(this.u.iResolution, w, h, w / h);
    gl.uniform1f(this.u.hue, 0);
    gl.uniform1f(this.u.hover, this.shown.hover);
    gl.uniform1f(this.u.rot, this.rotation);
    gl.uniform1f(this.u.hoverIntensity, this.shown.hoverIntensity);
    gl.uniform3f(this.u.backgroundColor, BG_COLOR[0], BG_COLOR[1], BG_COLOR[2]);
    gl.uniform1f(this.u.opacity, this.shown.opacity);
    gl.uniform1f(this.u.pulse, this.shown.pulse);
    gl.uniform1f(this.u.flatProgress, this.shown.flatProgress);

    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  }

  start() {
    const loop = (now) => { this.frame(now); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }
}

// ── Wiring ───────────────────────────────────────────────────────────────────

const orb = new Orb(document.getElementById('orb'));
orb.start();

window.laraUpdate = (msg) => orb.update(msg);

const query = new URLSearchParams(location.search);

if (query.has('state')) {
  const held = {
    state: query.get('state'),
    input: parseFloat(query.get('input') || '0'),
    output: parseFloat(query.get('output') || '0'),
  };
  orb.update(held);
  orb.shown.opacity = STATE_OPACITY[held.state] ?? 0.85;
}

if (query.has('demo')) {
  const script = [
    { state: 'idle', hold: 2000 },
    { state: 'listening', hold: 3000 },
    { state: 'thinking', hold: 2000 },
    { state: 'speaking', hold: 4000 },
  ];
  let step = 0;
  const advance = () => {
    const { state, hold } = script[step % script.length];
    orb.update({ state });
    step += 1;
    setTimeout(advance, hold);
  };
  advance();

  setInterval(() => {
    const t = performance.now() * 0.001;
    const speaking = orb.target.state === 'speaking';
    const listening = orb.target.state === 'listening';
    const wobble = 0.5 + 0.4 * Math.sin(t * 5.0) * Math.sin(t * 1.7 + 0.4);
    orb.update({
      input: listening ? Math.max(0, wobble) : 0,
      output: speaking ? Math.max(0, wobble) : 0,
    });
  }, 50);
}
