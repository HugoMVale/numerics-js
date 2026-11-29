# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "sympy"]
# ///
"""Generate exact rational reference values for weightsFornberg, derivativeGrid and derivativeGridBanded.

Run with: uv run benchmarks/numdiff/generate_fd_weights_fixtures.py

Each case here must have a matching entry in benchmarks/numdiff/fdWeights.exact.test.ts (same id).
The nodes and data of every case are exactly representable doubles (integers and dyadic
rationals), so the exact value of every weight is a rational number computed with `fractions`.
The fixture stores each weight as a string `"p/q"` (the exact value) and as the nearest double
(`float(Fraction)` rounds correctly).

Three exact algorithms must agree to the last digit, otherwise the script stops:

1. Fornberg's recurrence in rational arithmetic (the algorithm of the library, without rounding),
2. the solution of the Vandermonde system `sum_j w_j (x_j - x0)^k = k! * [k == m]`, k = 0..n-1, by
   Gauss-Jordan elimination in rational arithmetic (a different algorithm, no recurrence),
3. `sympy.calculus.finite_diff.finite_diff_weights` (an independent implementation).

A floating-point Vandermonde solve with NumPy is also compared, as a sanity check of the
fixture (it loses digits for wide stencils, so it only covers stencils up to 9 nodes). The
operator cases build the rows of the grid operator from the rules documented for
`derivativeGrid` (interior width `2 * floor((d + 1) / 2) - 1 + p`, one-sided rows on the `d + p`
end nodes), written here independently of the TypeScript code, with the exact true bandwidth.

SciPy's `scipy.misc.central_diff_weights` (removed in SciPy 1.12) is therefore not needed: the
central stencils are among the cases.
"""

import json
from fractions import Fraction
from math import factorial
from pathlib import Path

import numpy as np
from sympy import Rational
from sympy.calculus.finite_diff import finite_diff_weights


def F(*args) -> Fraction:
    return Fraction(*args)


def fornberg_exact(x0: Fraction, nodes: list[Fraction], m: int) -> list[Fraction]:
    """Fornberg (1988), all arithmetic exact. Returns the weights of the derivative of order m."""
    n = len(nodes)
    c = [[Fraction(0)] * (m + 1) for _ in range(n)]
    c1 = Fraction(1)
    c4 = nodes[0] - x0
    c[0][0] = Fraction(1)
    for i in range(1, n):
        mn = min(i, m)
        c2 = Fraction(1)
        c5 = c4
        c4 = nodes[i] - x0
        for j in range(i):
            c3 = nodes[i] - nodes[j]
            c2 *= c3
            if j == i - 1:
                for k in range(mn, 0, -1):
                    c[i][k] = c1 * (k * c[i - 1][k - 1] - c5 * c[i - 1][k]) / c2
                c[i][0] = -c1 * c5 * c[i - 1][0] / c2
            for k in range(mn, 0, -1):
                c[j][k] = (c4 * c[j][k] - k * c[j][k - 1]) / c3
            c[j][0] = c4 * c[j][0] / c3
        c1 = c2
    return [c[j][m] for j in range(n)]


def vandermonde_exact(x0: Fraction, nodes: list[Fraction], m: int) -> list[Fraction]:
    """Solves sum_j w_j (x_j - x0)^k = k! [k == m] exactly (Gauss-Jordan on the rationals)."""
    n = len(nodes)
    a = [[(nodes[j] - x0) ** k for j in range(n)] + [Fraction(factorial(k) if k == m else 0)] for k in range(n)]
    for col in range(n):
        piv = next(r for r in range(col, n) if a[r][col] != 0)
        a[col], a[piv] = a[piv], a[col]
        p = a[col][col]
        a[col] = [v / p for v in a[col]]
        for r in range(n):
            if r != col and a[r][col] != 0:
                f = a[r][col]
                a[r] = [vr - f * vc for vr, vc in zip(a[r], a[col])]
    return [a[j][n] for j in range(n)]


def sympy_weights(x0: Fraction, nodes: list[Fraction], m: int) -> list[Fraction]:
    r = lambda q: Rational(q.numerator, q.denominator)
    table = finite_diff_weights(m, [r(v) for v in nodes], r(x0))
    return [Fraction(int(w.p), int(w.q)) for w in table[m][-1]]


def exact_weights(x0: Fraction, nodes: list[Fraction], m: int, check_numpy: bool = True) -> list[Fraction]:
    w = fornberg_exact(x0, nodes, m)
    assert w == vandermonde_exact(x0, nodes, m), "Fornberg and Vandermonde (fractions) disagree"
    assert w == sympy_weights(x0, nodes, m), "Fornberg and sympy disagree"
    if check_numpy and len(nodes) <= 9:
        n = len(nodes)
        xs = np.array([float(v - x0) for v in nodes])
        a = np.vander(xs, n, increasing=True).T
        b = np.zeros(n)
        b[m] = factorial(m)
        wf = np.linalg.solve(a, b)
        scale = max(abs(float(v)) for v in w)
        assert np.max(np.abs(wf - np.array([float(v) for v in w]))) <= 1e-8 * scale, "NumPy Vandermonde disagrees"
    return w


def as_json(w: list[Fraction]) -> dict:
    return {
        "weights": [float(v) for v in w],
        "exact": [f"{v.numerator}/{v.denominator}" for v in w],
        # True when every weight is a double (denominator a power of two within range).
        "representable": all(Fraction(float(v)) == v for v in w),
    }


# id, x0, nodes, derivative order
WEIGHT_CASES = [
    ("central_d1_p2", 0, [-1, 0, 1], 1),
    ("central_d2_p2", 0, [-1, 0, 1], 2),
    ("central_d1_p4", 0, [-2, -1, 0, 1, 2], 1),
    ("central_d2_p4", 0, [-2, -1, 0, 1, 2], 2),
    ("central_d3_p2", 0, [-2, -1, 0, 1, 2], 3),
    ("central_d4_p2", 0, [-2, -1, 0, 1, 2], 4),
    ("central_d1_p6", 0, [-3, -2, -1, 0, 1, 2, 3], 1),
    ("central_d2_p6", 0, [-3, -2, -1, 0, 1, 2, 3], 2),
    ("central_d1_p8", 0, [-4, -3, -2, -1, 0, 1, 2, 3, 4], 1),
    ("forward_d1_2", 0, [0, 1, 2], 1),
    ("forward_d1_3", 0, [0, 1, 2, 3], 1),
    ("forward_d1_5", 0, [0, 1, 2, 3, 4], 1),
    ("backward_d1_2", 0, [-2, -1, 0], 1),
    ("forward_d2_4", 0, [0, 1, 2, 3], 2),
    ("forward_d2_6", 0, [0, 1, 2, 3, 4, 5], 2),
    ("forward_d3_5", 0, [0, 1, 2, 3, 4], 3),
    ("biased_d1_at1", 1, [0, 1, 2, 3, 4], 1),
    ("staggered_d1", F("0.5"), [-1, 0, 1, 2], 1),
    ("interpolation_order0", F("0.5"), [0, 1, 2], 0),
    ("nonuniform_d1_x0_mid", F("0.5"), [0, 1, 3], 1),
    ("nonuniform_d1", F("1.25"), [0, F("0.5"), F("1.25"), 3], 1),
    ("nonuniform_d2", F("1.25"), [0, F("0.5"), F("1.25"), 3], 2),
    ("nonuniform_d3_node", 0, [-1, F("-0.25"), 0, F("0.125"), 2], 3),
    ("nonuniform_d4_node", 0, [-1, F("-0.25"), 0, F("0.125"), 2], 4),
    ("sudden_refinement", F("1.0625"), [0, 1, F("1.0625"), F("1.125"), 2], 2),
    ("unsorted_nodes", 0, [2, -1, 0, 1], 1),
    ("offset_far_from_origin", 1000, [999, 1000, 1001], 2),
    ("tiny_spacing", 0, [F(-1, 1024), 0, F(1, 1024)], 2),
]

# Central stencils on 3, 5, ..., 41 nodes and one-sided (forward) stencils on 3, ..., 31 nodes, for
# the accuracy study of the weights of wide stencils.
LARGE_ORDERS = (1, 2)
LARGE_RADII = range(1, 21)
LARGE_FORWARD_NODES = range(3, 32)

# Operator cases: id, n, derivative order, accuracy order, spacing (Fraction) or explicit nodes.
OPERATOR_CASES = [
    ("uniform_d1_p2", 8, 1, 2, F(1), None),
    ("uniform_d2_p2", 8, 2, 2, F(1), None),
    ("uniform_d1_p4", 12, 1, 4, F(1), None),
    ("uniform_d2_p4", 12, 2, 4, F(1), None),
    ("uniform_d3_p2", 10, 3, 2, F(1), None),
    ("uniform_d3_p4", 12, 3, 4, F(1), None),
    ("uniform_d4_p2", 10, 4, 2, F(1), None),
    ("uniform_d2_p6", 12, 2, 6, F(1), None),
    ("uniform_d2_p2_h_half", 9, 2, 2, F(1, 2), None),
    ("uniform_d1_p2_h_tenth", 9, 1, 2, Fraction(0.1), None),  # exact value of the double 0.1
    ("uniform_minimal_n", 4, 2, 2, F(1), None),  # n = d + p: every row is an end row
    ("uniform_minimal_n_d1p4", 5, 1, 4, F(1), None),
    ("nonuniform_d1_p2", 9, 1, 2, None, [0, F("0.25"), F("0.75"), 1, F("1.5"), 2, F("2.75"), 3, F("3.125")]),
    ("nonuniform_d2_p2", 9, 2, 2, None, [0, F("0.25"), F("0.75"), 1, F("1.5"), 2, F("2.75"), 3, F("3.125")]),
    ("nonuniform_d2_p4", 10, 2, 4, None, [0, F("0.125"), F("0.5"), 1, F("1.75"), 3, 4, F("4.5"), 5, F("5.25")]),
    ("nonuniform_d3_p2", 10, 3, 2, None, [0, F("0.125"), F("0.5"), 1, F("1.75"), 3, 4, F("4.5"), 5, F("5.25")]),
]


def operator_rows(n: int, d: int, p: int, x: list[Fraction]) -> list[list[Fraction]]:
    """Dense rows of the grid operator, from the rules documented for derivativeGrid."""
    nb = d + p
    w = 2 * ((d + 1) // 2) - 1 + p
    r = (w - 1) // 2
    assert n >= nb
    rows = []
    for i in range(n):
        if i < r:
            lo, hi = 0, nb
        elif i >= n - r:
            lo, hi = n - nb, n
        else:
            lo, hi = i - r, i + r + 1
        weights = exact_weights(x[i], x[lo:hi], d, check_numpy=False)
        row = [Fraction(0)] * n
        for j, v in zip(range(lo, hi), weights):
            row[j] = v
        rows.append(row)
    return rows


def operator_case(case_id, n, d, p, h, nodes) -> dict:
    x = [F(i) * h for i in range(n)] if nodes is None else [F(v) for v in nodes]
    rows = operator_rows(n, d, p, x)
    kl = max((i - j for i in range(n) for j in range(n) if rows[i][j] != 0), default=0)
    ku = max((j - i for i in range(n) for j in range(n) if rows[i][j] != 0), default=0)
    # Data: small dyadic values; the exact derivative is the exact product of the rows with them.
    u = [F((7 * i * i + 3 * i) % 17 - 8, 4) for i in range(n)]
    du = [sum((row[j] * u[j] for j in range(n)), Fraction(0)) for row in rows]
    item = {
        "id": case_id,
        "n": n,
        "order": d,
        "accuracy": p,
        "kl": kl,
        "ku": ku,
        "matrix": [[float(v) for v in row] for row in rows],
        "u": [float(v) for v in u],
        "du": [float(v) for v in du],
    }
    if nodes is None:
        item["h"] = float(h)
    else:
        item["x"] = [float(v) for v in x]
    return item


def main() -> None:
    weights = []
    for case_id, x0, nodes, m in WEIGHT_CASES:
        x0f = F(x0)
        nodesf = [F(v) for v in nodes]
        w = exact_weights(x0f, nodesf, m)
        weights.append(
            {"id": case_id, "x0": float(x0f), "nodes": [float(v) for v in nodesf], "order": m, **as_json(w)}
        )

    large = []
    for m in LARGE_ORDERS:
        for r in LARGE_RADII:
            nodes = [F(j) for j in range(-r, r + 1)]
            w = fornberg_exact(F(0), nodes, m)
            if r <= 8:  # the other exact algorithms are slow for the widest stencils
                assert w == vandermonde_exact(F(0), nodes, m)
                assert w == sympy_weights(F(0), nodes, m)
            large.append(
                {"id": f"central_d{m}_n{2 * r + 1}", "kind": "central", "order": m, "nodes": 2 * r + 1, **as_json(w)}
            )
        for count in LARGE_FORWARD_NODES:
            w = fornberg_exact(F(0), [F(j) for j in range(count)], m)
            large.append({"id": f"forward_d{m}_n{count}", "kind": "forward", "order": m, "nodes": count, **as_json(w)})

    operators = [operator_case(*case) for case in OPERATOR_CASES]

    out = {"weights": weights, "large": large, "operators": operators}
    out_path = Path(__file__).resolve().with_name("fdWeights.exact.json")
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"Wrote {len(weights)} weight cases, {len(large)} large stencils and {len(operators)} operators to {out_path}")


if __name__ == "__main__":
    main()
