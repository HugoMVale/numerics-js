// Numerics of chamber VI: the Brusselator reaction–diffusion system on an M × M grid of cells, kept
// free of any DOM so it can also be run (and checked) in Node.
//
//   du/dt = A − (B+1) u + u² v + Du ∇²u
//   dv/dt = B u − u² v          + Dv ∇²v
//
// Discretising space (the method of lines, five-point stencil, zero-flux walls) turns the PDE into
// 2·M² coupled ODEs. The reaction terms are nonlinear and the diffusion terms are stiff on a fine
// grid, so the system is advanced with the implicit ode.trBdf2Adaptive and an analytic Jacobian.
//
// The Jacobian is banded. Unknowns are interleaved, (u, v) of cell c at 2c and 2c + 1, and cells are
// numbered row by row, so a cell only couples to unknowns at most 2M positions away: the solver is
// told so with kl = ku = 2M and works in band storage, O(n·M) memory and O(n·M²) per factorisation
// instead of O(n²) and O(n³). That is what makes a 2D grid affordable in a browser.
import { ode } from 'numerics-js';

export const M = 24;

/**
 * Parameter sets. Spatially uniform steady state: (u*, v*) = (A, B/A).
 *  - Hopf (oscillation) when B > 1 + A².
 *  - Turing (stationary spots) when B > (1 + A·√(Du/Dv))² while B < 1 + A², needs Dv ≫ Du.
 */
export const REGIMES = {
  // rate: simulated time units per second of wall clock; dt: simulated time per solver call.
  // L is the side of the dish. On 24 cells a front needs about two cells, hence the small Du = Dv
  // (waves) and the modest L (spots): the spots are about 7.5 long and must span several cells.
  // wavelength is only the pitch of the seeded spiral; the wave settles on its own after a while.
  waves: {
    label: 'Waves',
    A: 1,
    B: 3,
    Du: 0.15,
    Dv: 0.15,
    L: 40,
    wavelength: 12,
    rate: 2.6,
    dt: 0.5
  },
  spots: { label: 'Spots', A: 2, B: 4.2, Du: 1, Dv: 8, L: 28, rate: 8, dt: 1 }
};

export const hopfB = (A) => 1 + A * A;
export const turingB = (A, Du, Dv) => (1 + A * Math.sqrt(Du / Dv)) ** 2;

/**
 * The limit cycle of a single, well-stirred cell (no diffusion). It is found by letting
 * rungeKuttaAdaptive settle, then asking it for upward crossings of u = A (an event), which give the
 * period, and for the dense output over one period, which lets us sample the cycle at any phase.
 */
export function limitCycle(A, B, samples = 160) {
  const f = (_t, y, d) => {
    const u = y.data[0];
    const v = y.data[1];
    d.data[0] = A - (B + 1) * u + u * u * v;
    d.data[1] = B * u - u * u * v;
    return d;
  };
  const tol = { rtol: 1e-9, atol: 1e-11 };
  const settle = ode.rungeKuttaAdaptive('rk45', f, 0, 120, [A + 0.5, B / A], tol);
  const k = settle.t.size - 1;
  const y1 = [settle.y.get(k, 0), settle.y.get(k, 1)];
  const run = ode.rungeKuttaAdaptive('rk45', f, 0, 60, y1, {
    ...tol,
    denseOutput: true,
    events: [{ fn: (_t, y) => y.data[0] - A, direction: 'rising' }]
  });
  const hits = run.events.map((e) => e.t);
  let amplitude = 0;
  for (let i = 0; i < run.t.size; i++)
    amplitude = Math.max(amplitude, Math.abs(run.y.get(i, 0) - A));
  // no oscillation: the uniform state is stable (and "crossings" would only be round-off noise)
  if (hits.length < 2 || amplitude < 1e-3) return null;
  const t0 = hits[0];
  const period = hits[1] - hits[0];
  const grid = Array.from({ length: samples + 1 }, (_, i) => t0 + (period * i) / samples);
  const pts = run.denseOutput.eval(grid);
  const path = new Float64Array(2 * (samples + 1));
  let umax = -Infinity;
  let vmax = -Infinity;
  for (let i = 0; i <= samples; i++) {
    path[2 * i] = pts.get(i, 0);
    path[2 * i + 1] = pts.get(i, 1);
    umax = Math.max(umax, path[2 * i]);
    vmax = Math.max(vmax, path[2 * i + 1]);
  }
  return { period, path, samples, umax, vmax };
}

/**
 * An m × m grid of cells advanced with banded TR-BDF2. Cell (row, col) is c = row·m + col; the
 * state is interleaved, y[2c] = u and y[2c + 1] = v, which keeps the Jacobian within 2m of the
 * diagonal. Walls are zero-flux (a periodic wrap would add corner entries and break the band).
 */
export function createField(regime = 'waves', m = M) {
  const p = { ...REGIMES[regime] };
  const cells = m * m;
  const n = 2 * cells;
  const band = 2 * m;
  const y = new Float64Array(n);
  let cycle = null;
  let dx2 = (p.L / m) ** 2;
  let hGuess = 0;

  const rhs = (_t, s, d) => {
    const a = p.Du / dx2;
    const b = p.Dv / dx2;
    const sd = s.data;
    const dd = d.data;
    for (let r = 0; r < m; r++) {
      for (let q = 0; q < m; q++) {
        const i = 2 * (r * m + q);
        const u = sd[i];
        const v = sd[i + 1];
        let lu = 0;
        let lv = 0;
        if (q > 0) {
          lu += sd[i - 2] - u;
          lv += sd[i - 1] - v;
        }
        if (q < m - 1) {
          lu += sd[i + 2] - u;
          lv += sd[i + 3] - v;
        }
        if (r > 0) {
          lu += sd[i - band] - u;
          lv += sd[i - band + 1] - v;
        }
        if (r < m - 1) {
          lu += sd[i + band] - u;
          lv += sd[i + band + 1] - v;
        }
        const w = u * u * v;
        dd[i] = p.A - (p.B + 1) * u + w + a * lu;
        dd[i + 1] = p.B * u - w + b * lv;
      }
    }
    return d;
  };

  // Banded Jacobian: BandedMatrix.set throws outside the band, and every entry below is inside it.
  const jac = (_t, s, J) => {
    const a = p.Du / dx2;
    const b = p.Dv / dx2;
    const sd = s.data;
    for (let r = 0; r < m; r++) {
      for (let q = 0; q < m; q++) {
        const i = 2 * (r * m + q);
        const u = sd[i];
        const v = sd[i + 1];
        const neighbours = (q > 0) + (q < m - 1) + (r > 0) + (r < m - 1);
        J.set(i, i, -(p.B + 1) + 2 * u * v - neighbours * a);
        J.set(i, i + 1, u * u);
        J.set(i + 1, i, p.B - 2 * u * v);
        J.set(i + 1, i + 1, -u * u - neighbours * b);
        if (q > 0) {
          J.set(i, i - 2, a);
          J.set(i + 1, i - 1, b);
        }
        if (q < m - 1) {
          J.set(i, i + 2, a);
          J.set(i + 1, i + 3, b);
        }
        if (r > 0) {
          J.set(i, i - band, a);
          J.set(i + 1, i - band + 1, b);
        }
        if (r < m - 1) {
          J.set(i, i + band, a);
          J.set(i + 1, i + band + 1, b);
        }
      }
    }
    return J;
  };

  const field = {
    m,
    n,
    y,
    band,
    params: p,
    rhs,
    jac,
    get cycle() {
      return cycle;
    },
    /** Switch regime (or tweak a parameter) and re-seed the field. */
    configure(name, overrides = {}) {
      Object.assign(p, REGIMES[name], overrides);
      dx2 = (p.L / m) ** 2;
      cycle = limitCycle(p.A, p.B);
    },
    /** Retune B on the fly without re-seeding. */
    setB(B) {
      p.B = B;
      cycle = limitCycle(p.A, p.B);
    },
    /**
     * A spiral wave. Cell (x, y) sits at phase θ − 2π·ρ/λ of the limit cycle, with (ρ, θ) polar
     * coordinates about (cx, cy) and λ the wavelength: the phase winds once around the centre, so
     * the winding cannot be undone smoothly, and it also advances with the radius, so the arms
     * are already there. Diffusion then lets the wave rotate about the core. (Winding in the angle
     * alone leaves every cell oscillating in place and the pattern never becomes a wave.)
     */
    seedSpiral(wavelength = p.wavelength, cx = 0.5, cy = 0.5) {
      for (let r = 0; r < m; r++) {
        for (let q = 0; q < m; q++) {
          const i = 2 * (r * m + q);
          if (!cycle) {
            y[i] = p.A;
            y[i + 1] = p.B / p.A;
            continue;
          }
          const dx = (q + 0.5) / m - cx;
          const dy = (r + 0.5) / m - cy;
          const turn = Math.atan2(dy, dx) / (2 * Math.PI) - (Math.hypot(dx, dy) * p.L) / wavelength;
          const phase = turn - Math.floor(turn);
          const k = Math.round(phase * cycle.samples) % cycle.samples;
          y[i] = cycle.path[2 * k];
          y[i + 1] = cycle.path[2 * k + 1];
        }
      }
    },
    /** The uniform steady state with small seeded noise: Turing spots grow out of it. */
    seedNoise(rnd, amp = 0.05) {
      for (let c = 0; c < cells; c++) {
        y[2 * c] = p.A + amp * (rnd() - 0.5);
        y[2 * c + 1] = p.B / p.A + amp * (rnd() - 0.5);
      }
    },
    /** Add a Gaussian bump of width w (in cells) to u around the point (x0, y0), in cell units. */
    kick(x0, y0, amp, w = 1.8) {
      const reach = Math.ceil(3 * w);
      const r0 = Math.max(0, Math.floor(y0 - reach));
      const r1 = Math.min(m - 1, Math.ceil(y0 + reach));
      const q0 = Math.max(0, Math.floor(x0 - reach));
      const q1 = Math.min(m - 1, Math.ceil(x0 + reach));
      for (let r = r0; r <= r1; r++) {
        for (let q = q0; q <= q1; q++) {
          const d2 = (q + 0.5 - x0) ** 2 + (r + 0.5 - y0) ** 2;
          const i = 2 * (r * m + q);
          y[i] = Math.max(0, y[i] + amp * Math.exp(-d2 / (2 * w * w)));
        }
      }
    },
    /**
     * Advance the whole grid by dt and report what the solver did. Every call starts the step-size
     * control afresh, so the largest step of the previous call is handed over as the first guess:
     * on a short call that alone saves a third of the factorisations.
     *
     * With frames > 1 the solver also records its dense output, and `frames` in the result holds
     * the states at dt/frames, 2·dt/frames … dt (the last one is the new state), `frames` rows of
     * n numbers: a solver call is expensive, so the display can play these back in between calls
     * and stay smooth. `frames` is null when the solver failed.
     */
    step(dt, frames = 1) {
      const res = ode.trBdf2AdaptiveBanded(rhs, 0, dt, y, {
        rtol: 1e-4,
        atol: 1e-6,
        kl: band,
        ku: band,
        jac,
        denseOutput: frames > 1,
        ...(hGuess > 0 && { h0: hGuess })
      });
      const last = res.t.size - 1;
      for (let k = 0; k < n; k++) y[k] = res.y.get(last, k);
      hGuess = 0;
      for (let i = 1; i <= last; i++) hGuess = Math.max(hGuess, res.t.get(i) - res.t.get(i - 1));
      let snapshots = null;
      if (res.success) {
        snapshots = new Float64Array(frames * n);
        if (frames > 1) {
          const tEnd = res.denseOutput.tEnd;
          const times = Array.from({ length: frames }, (_, j) =>
            Math.min((dt * (j + 1)) / frames, tEnd)
          );
          snapshots.set(res.denseOutput.eval(times).data);
        }
        snapshots.set(y, (frames - 1) * n); // the last frame is the state itself, exactly
      }
      return {
        success: res.success,
        steps: last,
        evaluations: res.evaluations,
        decompositions: res.decompositions,
        frames: snapshots
      };
    }
  };
  field.configure(regime);
  return field;
}
