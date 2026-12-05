# numerics-js

[![CI](https://github.com/HugoMVale/numerics-js/actions/workflows/ci.yml/badge.svg)](https://github.com/HugoMVale/numerics-js/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/HugoMVale/numerics-js/graph/badge.svg?token=WrJkecJXR0)](https://codecov.io/gh/HugoMVale/numerics-js)
[![npm license](https://img.shields.io/npm/l/numerics-js)](https://www.npmjs.com/package/numerics-js)
[![npm version](https://img.shields.io/npm/v/numerics-js)](https://www.npmjs.com/package/numerics-js)
[![npm weekly downloads](https://img.shields.io/npm/dw/numerics-js)](https://www.npmjs.com/package/numerics-js)

A small, dependency-free numerical methods library for JavaScript and TypeScript.

## Why?

numerics-js started with a science blog post. Live, interactive animations of a
physical system need real numerics running in the reader's browser: integrating
differential equations, finding roots, fitting and interpolating data. In Python,
NumPy and SciPy cover this ground. In JavaScript and TypeScript, no equivalent
turned up that was both well maintained and coherent, so numerics-js was written
to fill the gap.

It aims to be a small, dependable scientific toolbox that runs wherever
JavaScript does: pure TypeScript, no dependencies, and native ESM for the browser
and Node.js. The modules share `Vector` and `Matrix` and are designed to compose;
the pendulum example below combines an ODE solver, adaptive quadrature, and a root finder
in a few lines of ordinary TypeScript. Names and conventions follow NumPy and
SciPy where that makes sense (`linspace`, `curveFit`, ODE events), and key
algorithms are validated against SciPy.

## Install

```bash
npm install numerics-js
```

## Examples

### Pendulum

The period of a pendulum is a classic: it is constant for small swings, but grows with
the amplitude through an elliptic integral. This example computes it in two independent ways,
by integrating the equation of motion and by evaluating the elliptic integral with adaptive
quadrature, and then uses a root finder to invert the relation.

```ts
import { integrate, linalg, ode, roots } from 'numerics-js';

const g = 9.81; // m/s²
const L = 1; // m

// Period from the equation of motion θ'' = -(g/L) sin θ, for a pendulum released from rest at θ0.
// The solver locates the first crossing of θ = 0, a quarter period, as a terminal event.
function periodFromOde(theta0: number): number {
  const result = ode.rungeKuttaAdaptive(
    'rk45',
    (_t, y, dydt) => dydt.set([y.data[1], -(g / L) * Math.sin(y.data[0])]),
    0,
    10,
    new linalg.Vector([theta0, 0]),
    {
      rtol: 1e-10,
      atol: 1e-12,
      events: [{ fn: (_t, y) => y.data[0], direction: 'falling', terminal: true }]
    }
  );
  return 4 * result.events![0].t;
}

// Exact period, 4 √(L/g) K(k), where K(k) = ∫₀^{π/2} dφ / √(1 − k² sin²φ) is the complete
// elliptic integral of the first kind and k = sin(θ0/2).
function periodFromIntegral(theta0: number): number {
  const k = Math.sin(theta0 / 2);
  const K = integrate.quad((phi) => 1 / Math.sqrt(1 - (k * Math.sin(phi)) ** 2), 0, Math.PI / 2);
  return 4 * Math.sqrt(L / g) * K.value;
}

const T0 = 2 * Math.PI * Math.sqrt(L / g); // small-angle period
const theta0 = Math.PI / 3; // 60°

console.log('small-angle period:', T0);
console.log('60° period, ODE:   ', periodFromOde(theta0));
console.log('60° period, quad:  ', periodFromIntegral(theta0));

// Which amplitude makes the period 10 % longer than the small-angle one?
const amplitude = roots.brent((theta) => periodFromIntegral(theta) / T0 - 1.1, 0.1, 3);
const degrees = (amplitude.x * 180) / Math.PI;
console.log('amplitude for +10 % (deg):', degrees.toFixed(2));
```

Output:

```text
small-angle period: 2.0060666807106475
60° period, ODE:    2.152874666881198
60° period, quad:   2.1528746668805154
amplitude for +10 % (deg): 69.33
```

### PDEs by the method of lines

Discretizing a PDE in space turns it into a large, stiff, banded system of ODEs. The grid
operators of `numdiff` build the spatial operator in band storage, and `ode.trBdf2AdaptiveBanded`
takes its bandwidth through `kl` and `ku`, so the Jacobian, the Newton iteration and the linear
solves all work on the band instead of an `n × n` matrix. The example solves the 1D heat equation
`u_t = D u_xx` on `[0, 1]` with `u = 0` at both ends and compares it with the exact solution.

```ts
import { linalg, numdiff, ode } from 'numerics-js';

const D = 0.01; // diffusivity
const n = 101; // grid points on [0, 1]; the two end values are held at 0
const h = 1 / (n - 1);
const m = n - 2; // unknowns: the interior values

// Spatial operator: second-derivative matrix in band storage. Its interior rows are
// tridiagonal, so the Jacobian of the system has one sub- and one superdiagonal.
const L = numdiff.derivativeGridBanded(n, { order: 2, h });

const u = new linalg.Vector(n); // whole grid, end values stay 0
const Lu = new linalg.Vector(n);
const f: ode.DerivativeFunction = (_t, y, out) => {
  u.data.set(y.data, 1);
  L.mulVec(u, Lu);
  for (let i = 0; i < m; i++) out.data[i] = D * Lu.data[i + 1];
  return out;
};

// The system is linear, so the banded Jacobian is D times the interior block of L.
const jac: ode.BandedJacobianFunction = (_t, _y, J) => {
  for (let i = 0; i < m; i++) {
    for (let j = Math.max(0, i - 1); j <= Math.min(m - 1, i + 1); j++) {
      J.set(i, j, D * L.get(i + 1, j + 1));
    }
  }
  return J;
};

const u0 = Array.from({ length: m }, (_, i) => Math.sin(Math.PI * (i + 1) * h));
const result = ode.trBdf2AdaptiveBanded(f, 0, 1, u0, { rtol: 1e-6, atol: 1e-8, kl: 1, ku: 1, jac });

// The exact solution is sin(πx) exp(-D π² t); compare at the midpoint at t = 1.
const middle = result.y.get(result.y.rows - 1, (m - 1) / 2);
console.log('success:', result.success, 'steps:', result.t.size - 1);
console.log('u(0.5, 1):', middle, 'exact:', Math.exp(-D * Math.PI ** 2));
```

Output:

```text
success: true steps: 6
u(0.5, 1): 0.9060232541174655 exact: 0.906018055788923
```

As an order of magnitude only (it depends on the machine and the problem), banded mode was more
than ten times faster than the dense one on a 2D reaction-diffusion problem with 2,500
unknowns. The API reference shows the Neumann (zero-flux) case and a 2D Laplacian.

## What’s included

- `linalg`: `Vector`, `Matrix`, and `Vec3`, with solvers, factorizations (LU, QR, Cholesky, SVD), least squares and pseudoinverse, and eigenvalue methods; banded (`BandedMatrix`) and tridiagonal solvers.
- `integrate`: sampled-data rules and adaptive quadrature, including infinite intervals.
- `interpolate`: linear, shape-preserving (PCHIP) and cubic spline interpolation for scalar and vector-valued data.
- `numdiff`: finite-difference derivatives, gradients, Jacobians and Hessians; stencils and grid derivative operators, and banded Jacobians.
- `ode`: fixed-step and adaptive Runge-Kutta solvers, an adaptive implicit solver for stiff problems, banded Jacobians for method-of-lines systems, plus velocity Verlet integration.
- `optimize`: scalar and multidimensional derivative-free optimization, gradient-based quasi-Newton minimization, Levenberg-Marquardt nonlinear least squares, and nonlinear curve fitting with parameter uncertainties.
- `roots`: scalar bisection, Brent, and secant methods, plus quasi-Newton system solving.
- `special`: Bessel functions `J_n`, `Y_n`, `I_n` and `K_n` of integer order (with exponentially scaled `I_n` and `K_n`), the positive zeros of `J_n` and `Y_n`, the error function and its complement, and the gamma function and its logarithm.
- `math`: clipping, signed magnitude, approximate equality, and seeded random numbers.

The package exposes both the package root and focused module subpaths such as
`numerics-js/linalg`, `numerics-js/ode`, and `numerics-js/special/bessel`.

## Requirements

numerics-js is **ESM only**: it ships native ES modules and no CommonJS build.

- **Node.js 22 or later.** Use `import`; Node 22.12 and later can also load the package
  with `require()`. Older CommonJS-only toolchains need a dynamic `import('numerics-js')`.
- **Browsers.** Any browser with native ES module support, directly through
  `<script type="module">` and an import map, or through a bundler. The package is marked
  side-effect free, so bundlers can tree-shake unused modules.
- **TypeScript.** Type declarations are bundled. To import subpaths such as
  `numerics-js/linalg`, set `moduleResolution` to `node16`, `nodenext` or `bundler` in
  your `tsconfig.json`. The legacy `node`/`node10` resolution does not read the package
  `exports` map and can only resolve the package root.

## Documentation

Read the [API reference](https://hugomvale.github.io/numerics-js/) for complete
signatures, options, guarantees, and examples. Every example there has a **Run**
button that opens it in the [playground](https://hugomvale.github.io/numerics-js/playground/),
where you can edit and run numerics-js code directly in your browser.

For a more playful tour, the [gallery](https://hugomvale.github.io/numerics-js/gallery/) puts
seven of the library's methods in motion: a Lorenz attractor, a Bessel-mode drum, symplectic
orbits, Nelder–Mead basins, an interpolation atelier, phase portraits and a stiff
reaction–diffusion system.

## Development

```bash
npm install
npm test
npm run typecheck
npm run lint
npm run build
npm run docs
```

The generated API site is written to `docs/`.
