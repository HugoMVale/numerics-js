// Chamber VI: reaction–diffusion. A square dish of Brusselator cells (see brusselator.js) is advanced
// by the implicit ode.trBdf2Adaptive with a banded Jacobian; its dense output supplies the frames
// in between solver calls, and the limit cycle in the inset comes from ode.rungeKuttaAdaptive with
// events and dense output.
import { math } from 'numerics-js';
import {
  $,
  createStage,
  onFrame,
  pointerPos,
  segmented,
  rgba,
  PALETTE,
  fmt,
  clamp,
  lineStep,
  reducedMotion
} from './util.js';
import { M, REGIMES, createField, hopfB, turingB } from './brusselator.js';

const UP = 4; // the dish is drawn from a bicubic upsampling, UP pixels per cell
const KICK = 1.6; // how hard a pointer drag pushes u, per unit of simulated time
const FPS = 60; // frames per second the interpolated playback aims at
const SLIDER = {
  waves: { min: 2.2, max: 4.4 },
  spots: { min: 2.5, max: 5.2 }
};

// colour table for the dish: deep navy → blue → cyan → near white (little-endian ABGR)
const lut = new Uint32Array(256);
{
  const stops = [
    [0, [6, 10, 24]],
    [0.3, [18, 52, 138]],
    [0.62, [70, 168, 255]],
    [0.86, [170, 236, 255]],
    [1, [255, 250, 232]]
  ];
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let k = 1;
    while (k < stops.length - 1 && t > stops[k][0]) k++;
    const [t0, c0] = stops[k - 1];
    const [t1, c1] = stops[k];
    const f = (t - t0) / (t1 - t0);
    const c = c0.map((v, j) => Math.round(v + (c1[j] - v) * f));
    lut[i] = (255 << 24) | (c[2] << 16) | (c[1] << 8) | c[0];
  }
}

// Hue of every cell in the inset: the angle around the middle of the dish.
const cellHue = Array.from({ length: M * M }, (_, c) => {
  const a = Math.atan2(Math.floor(c / M) + 0.5 - M / 2, (c % M) + 0.5 - M / 2);
  return `hsl(${Math.round((360 * (a + Math.PI)) / (2 * Math.PI))} 85% 68%)`;
});

// Catmull-Rom taps for UP × upsampling: for output pixel X the four cells idx[4X..4X+3] (clamped at
// the walls) with weights wgt[4X..4X+3]. Plain bilinear smoothing of 24 cells leaves a bead at every
// cell centre; the cubic keeps the fronts smooth.
const SM = M * UP;
const idx = new Int32Array(4 * SM);
const wgt = new Float64Array(4 * SM);
for (let X = 0; X < SM; X++) {
  const g = (X + 0.5) / UP - 0.5;
  const i = Math.floor(g);
  const f = g - i;
  const f2 = f * f;
  const f3 = f2 * f;
  const w = [
    -0.5 * f3 + f2 - 0.5 * f,
    1.5 * f3 - 2.5 * f2 + 1,
    -1.5 * f3 + 2 * f2 + 0.5 * f,
    0.5 * f3 - 0.5 * f2
  ];
  for (let k = 0; k < 4; k++) {
    idx[4 * X + k] = clamp(i - 1 + k, 0, M - 1);
    wgt[4 * X + k] = w[k];
  }
}
const rowPass = new Float64Array(M * SM);

export function mountReaction() {
  const canvas = $('#rd-canvas');
  const cycleCanvas = $('#rd-cycle');
  const hud = $('#hud-rd');
  const readout = $('#rd-readout');
  const slider = $('#rd-b');
  const sliderVal = $('#rd-b-val');
  const reseed = $('#rd-reseed');
  const st = createStage(canvas);
  const cst = createStage(cycleCanvas);

  const field = createField('waves');
  const n = field.n;
  const rnd = math.createRng(7);
  let regime = 'waves';

  // ---- dish buffer: u upsampled to UP pixels per cell, scaled to the canvas when drawn --------
  const buf = document.createElement('canvas');
  buf.width = SM;
  buf.height = SM;
  const bctx = buf.getContext('2d');
  const img = bctx.createImageData(SM, SM);
  const px32 = new Uint32Array(img.data.buffer);
  let lo = 0;
  let hi = 1;
  let umaxNow = 4; // largest u and v on screen, followed slowly: they set the inset's extent
  let vmaxNow = 5;

  // the state on screen: a frame played back from the last solver call (interpolated by its dense
  // output), or the state itself right after seeding
  const shown = new Float64Array(n);

  const paint = (jump = false) => {
    let mn = Infinity;
    let mx = -Infinity;
    let vmx = 0;
    for (let c = 0; c < M * M; c++) {
      const u = shown[2 * c];
      if (u < mn) mn = u;
      if (u > mx) mx = u;
      if (shown[2 * c + 1] > vmx) vmx = shown[2 * c + 1];
    }
    // follow the range slowly, but never stretch noise over the whole colour table
    const k = jump ? 1 : 0.03;
    lo += (mn - lo) * k;
    hi += (mx - hi) * k;
    umaxNow += (mx - umaxNow) * k;
    vmaxNow += (vmx - vmaxNow) * k;
    const span = Math.max(hi - lo, 0.8);
    const mid = (hi + lo) / 2;
    // bicubic upsampling of u: along x for every cell row, then along y
    for (let r = 0; r < M; r++) {
      for (let X = 0; X < SM; X++) {
        const o = 4 * X;
        rowPass[r * SM + X] =
          wgt[o] * shown[2 * (r * M + idx[o])] +
          wgt[o + 1] * shown[2 * (r * M + idx[o + 1])] +
          wgt[o + 2] * shown[2 * (r * M + idx[o + 2])] +
          wgt[o + 3] * shown[2 * (r * M + idx[o + 3])];
      }
    }
    const lo0 = mid - span / 2;
    for (let Y = 0; Y < SM; Y++) {
      const o = 4 * Y;
      const r0 = idx[o] * SM;
      const r1 = idx[o + 1] * SM;
      const r2 = idx[o + 2] * SM;
      const r3 = idx[o + 3] * SM;
      for (let X = 0; X < SM; X++) {
        const v =
          wgt[o] * rowPass[r0 + X] +
          wgt[o + 1] * rowPass[r1 + X] +
          wgt[o + 2] * rowPass[r2 + X] +
          wgt[o + 3] * rowPass[r3 + X];
        px32[Y * SM + X] = lut[(clamp((v - lo0) / span, 0, 1) * 255) | 0];
      }
    }
    bctx.putImageData(img, 0, 0);
  };

  // ---- regime handling ---------------------------------------------------------------------
  let acc = 0;
  let last = { steps: 0, decompositions: 0, evaluations: 0, ms: 0 };
  let queue = null; // frames of the last solver call, not yet shown
  let qi = 0;

  function seed() {
    if (regime === 'waves') {
      // off-centre, so each press gives a slightly different spiral
      field.seedSpiral(undefined, 0.4 + 0.2 * rnd(), 0.4 + 0.2 * rnd());
    } else {
      field.seedNoise(rnd, 0.06);
    }
    shown.set(field.y);
    queue = null;
    acc = 0;
    paint(true);
  }

  function describe() {
    const { A, B, Du, Dv } = field.params;
    const bH = hopfB(A);
    const bT = turingB(A, Du, Dv);
    const fp = `<span class="dim">steady state (u*, v*) = (A, B/A) = (${fmt(A, 2)}, ${fmt(B / A, 2)})</span>`;
    if (B > bH && field.cycle) {
      readout.innerHTML =
        `<b>Hopf regime</b> · <i>B</i> = ${fmt(B, 2)} &gt; 1 + <i>A</i>² = ${fmt(bH, 2)}: every cell is a ` +
        `chemical clock with period <i>T</i> = ${fmt(field.cycle.period, 3)}. Diffusion couples ` +
        `neighbours, so the clocks fall into step and a spiral wave keeps turning about its core.<br>${fp}`;
    } else if (B > bT && Dv > Du) {
      const kc = Math.sqrt(A / Math.sqrt(Du * Dv));
      readout.innerHTML =
        `<b>Turing regime</b> · ${fmt(bT, 2)} &lt; <i>B</i> = ${fmt(B, 2)} &lt; ${fmt(bH, 2)}: a quiet ` +
        `cell is stable, but fast-diffusing <i>v</i> destabilises the dish into stationary spots, ` +
        `wavelength ≈ 2π/<i>k<sub>c</sub></i> = ${fmt((2 * Math.PI) / kc, 2)}.<br>${fp}`;
    } else {
      readout.innerHTML =
        `<b>Stable</b> · <i>B</i> = ${fmt(B, 2)} is below both thresholds (Turing ${fmt(bT, 2)}, ` +
        `Hopf ${fmt(bH, 2)}): disturbances die away.<br>${fp}`;
    }
  }

  function setRegime(name) {
    regime = name;
    setSeg(name);
    field.configure(name);
    const s = SLIDER[name];
    slider.min = s.min;
    slider.max = s.max;
    slider.value = field.params.B;
    sliderVal.textContent = fmt(field.params.B, 2);
    seed();
    describe();
    drawCycle();
  }
  const setSeg = segmented($('#rd-regime'), setRegime);

  slider.addEventListener('input', () => {
    const B = +slider.value;
    sliderVal.textContent = fmt(B, 2);
    field.setB(B);
    describe();
  });
  reseed.addEventListener('click', seed);

  // ---- pointer: drag across the dish to disturb u -------------------------------------------
  const ptr = { x: -1, y: -1, down: false };
  canvas.style.touchAction = 'none';
  const setXY = (e) => {
    const p = pointerPos(e, canvas);
    ptr.x = clamp((p.x / st.w) * M, 0, M - 1e-6);
    ptr.y = clamp((p.y / st.h) * M, 0, M - 1e-6);
  };
  canvas.addEventListener('pointerdown', (e) => {
    ptr.down = true;
    canvas.setPointerCapture(e.pointerId);
    setXY(e);
  });
  canvas.addEventListener('pointermove', (e) => {
    if (ptr.down || e.pointerType === 'mouse') setXY(e);
  });
  canvas.addEventListener('pointerup', () => (ptr.down = false));
  canvas.addEventListener('pointercancel', () => (ptr.down = false));
  canvas.addEventListener('pointerleave', () => {
    if (!ptr.down) ptr.x = ptr.y = -1;
  });

  // ---- inset: the (u, v) plane with the limit cycle from rungeKuttaAdaptive -----------------
  // Axis extents follow the limit cycle when there is one, the steady state otherwise, and always
  // leave room for what is on screen.
  const extent = () => {
    const { A, B } = field.params;
    const c = field.cycle;
    const [u0, v0] = c && B > hopfB(A) ? [1.12 * c.umax, 1.12 * c.vmax] : [2.6 * A, 2.2 * (B / A)];
    return [Math.max(u0, 1.1 * umaxNow), Math.max(v0, 1.1 * vmaxNow)];
  };
  let UM = 4;
  let VM = 5;
  const IX = (u) => 12 + (u / UM) * (cst.w - 24);
  const IY = (v) => cst.h - 14 - (v / VM) * (cst.h - 26);

  function drawCycle() {
    const { ctx, w, h } = cst;
    if (!w) return;
    [UM, VM] = extent();
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = 'rgba(8,11,20,.82)';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(255,255,255,.14)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(IX(0), 8);
    ctx.lineTo(IX(0), IY(0));
    ctx.lineTo(w - 8, IY(0));
    ctx.stroke();
    const { A, B } = field.params;
    // limit cycle of an isolated cell
    if (field.cycle && B > hopfB(A)) {
      const { path, samples } = field.cycle;
      ctx.beginPath();
      for (let i = 0; i <= samples; i++)
        lineStep(ctx, i === 0, IX(path[2 * i]), IY(path[2 * i + 1]));
      ctx.setLineDash([3, 4]);
      ctx.strokeStyle = rgba(PALETTE.amber, 0.75);
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.setLineDash([]);
    }
    // steady state
    ctx.strokeStyle = 'rgba(255,255,255,.7)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.arc(IX(A), IY(B / A), 3.6, 0, 6.2832);
    ctx.stroke();
    // one dot per cell, hue follows the angle around the middle of the dish
    for (let c = 0; c < M * M; c++) {
      const u = clamp(shown[2 * c], 0, UM);
      const v = clamp(shown[2 * c + 1], 0, VM);
      ctx.fillStyle = cellHue[c];
      ctx.fillRect(IX(u) - 1.6, IY(v) - 1.6, 3.2, 3.2);
    }
    ctx.font = '10px ui-monospace, Menlo, monospace';
    ctx.fillStyle = PALETTE.dim;
    ctx.fillText('v', IX(0) + 4, 16);
    ctx.fillText('u', w - 18, IY(0) - 5);
  }

  // ---- frame ---------------------------------------------------------------------------------
  // The solver advances the dish in chunks of R.dt (a call costs tens of milliseconds, so it runs
  // a few times a second). Its dense output gives `frames` states inside every chunk, which are
  // played back at screen rate, so the motion is smooth in between.
  const framesPer = (R) => Math.max(2, Math.round((R.dt / R.rate) * FPS));
  let hudTick = 0;
  setRegime('waves');
  onFrame(st, (dt) => {
    const R = REGIMES[regime];
    const frames = framesPer(R);
    const slice = R.dt / frames; // simulated time between two frames
    acc += dt * R.rate * (reducedMotion ? 0.4 : 1);
    if (acc >= slice) {
      if (!queue || qi >= frames) {
        if (ptr.down && ptr.x >= 0) field.kick(ptr.x, ptr.y, KICK * R.dt);
        const t0 = performance.now();
        last = field.step(R.dt, frames);
        last.ms = performance.now() - t0;
        queue = last.frames;
        qi = 0;
      }
      if (queue) shown.set(queue.subarray(qi * n, (qi + 1) * n));
      else shown.set(field.y); // the solver gave up: show where it got to
      qi++;
      acc = Math.min(acc - slice, slice); // catch up a little, but never build a backlog
      paint();
    }

    const { ctx, w, h } = st;
    if (!w) return;
    ctx.clearRect(0, 0, w, h);
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(buf, 0, 0, w, h);
    ctx.fillStyle = 'rgba(6,9,18,.16)';
    ctx.fillRect(0, 0, w, h);

    // pointer
    if (ptr.x >= 0) {
      ctx.strokeStyle = rgba(PALETTE.cyan, ptr.down ? 0.9 : 0.45);
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.arc((ptr.x / M) * w, (ptr.y / M) * h, (w / M) * 2.4, 0, 6.2832);
      ctx.stroke();
    }

    drawCycle();

    if (++hudTick % 8 === 0) {
      hud.innerHTML =
        `<b>trBdf2Adaptive</b> · ${n.toLocaleString('en-US').replace(',', ' ')} ODEs · ` +
        `banded kl = ku = ${field.band} · ${last.decompositions} LU · ${fmt(last.ms, 0)} ms per call`;
    }
  });
  new ResizeObserver(drawCycle).observe(cycleCanvas);
}
