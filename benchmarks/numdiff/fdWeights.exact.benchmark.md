# Finite-difference weights and grid operators vs exact rational arithmetic

Reference values are exact rationals computed with Python's `fractions`. Every node and every data
value is an exactly representable double, so the reference weight is the correctly rounded
rational. Regenerate them with `uv run benchmarks/numdiff/generate_fd_weights_fixtures.py`.

For every case, the generator computes the weights in three independent ways and stops if they differ
in even one digit:

1. Fornberg's recurrence in rational arithmetic (the algorithm of the library, without rounding);
2. the solution of the Vandermonde system `sum_j w_j (x_j - x0)^k = k! [k = m]` by Gauss-Jordan
   elimination in rational arithmetic;
3. `sympy.calculus.finite_diff.finite_diff_weights`.

A floating-point Vandermonde solve with NumPy is also compared for stencils of up to 9 nodes, as a
sanity check of the fixture. `scipy.misc.central_diff_weights` was removed in SciPy 1.12; the
centered stencils it returned are among the cases.

The comparison suite (`fdWeights.exact.test.ts`) checks:

- `weightsFornberg` on 28 cases: textbook central, forward and backward stencils for derivative
  orders 0 to 4, a point that is not a node, unsorted nodes, non-uniform nodes, a sudden refinement,
  a stencil far from the origin and a tiny spacing. The exactly representable weights of stencils
  of up to 5 nodes (12 cases) must be reproduced to the last bit;
- `weightsFornberg` on wide stencils: centered ones of 3 to 41 nodes and one-sided ones of 3 to 31
  nodes, for the first and second derivative (98 stencils);
- `derivativeGridBanded` and `derivativeGrid` on 16 operators (uniform and non-uniform grids, derivative
  orders 1 to 4, accuracy 2, 4 and 6, and the smallest grid `n = order + accuracy`, where every row
  is a one-sided row): the entries of the matrix, the bandwidth `kl`, `ku` (derived independently
  from the exact matrix and equal to `order + accuracy - 1`), the applied operator, and the equality of `mulVec` and
  `derivativeGrid` to the last bit.

Largest deviation from the reference (Node 24, `eps` = machine epsilon):

| Quantity                                                      | Largest deviation  |
| ------------------------------------------------------------- | ------------------ |
| Weights, 28 cases, relative to the largest weight             | 2.8 eps            |
| Weights, 28 cases, each weight relative to itself             | 2.8 eps            |
| Representable weights of stencils of up to 5 nodes (12 of 12) | exact              |
| Centered stencils up to 41 nodes, relative to the largest     | 7.6 eps            |
| Centered stencils up to 41 nodes, each weight relative to itself | 124 eps         |
| One-sided stencils up to 31 nodes, relative to the largest    | 2.3 eps            |
| One-sided stencils up to 31 nodes, each weight relative to itself | 3.6 eps        |
| Operator matrix entries, relative to the largest of the row   | 1.6 eps            |
| Applied operator `D u`, relative to the largest entry         | 0.9 eps            |
| `mulVec` equal to `derivativeGrid` (16 of 16 operators)       | exact              |

The relative error of an individual small weight of a wide centered stencil is larger than that of
the stencil as a whole: the weights of the second-derivative stencil decay quickly away from the
center, and each of them is computed with an absolute error set by the largest ones. The weights of
one-sided stencils do not decay and are accurate entry by entry. As the sums of the absolute weights
in the same fixture show (8.3 for the centered second-derivative stencil on 41 nodes, 7.7e2 for the
one-sided first-derivative stencil on 13 nodes and 7.4e7 on 31 nodes), the practical limit of a wide
one-sided stencil is the amplification of the rounding error of the data, not the weights.
