"""Compact Numerov FDM and leapfrog for the unforced shelf wave.
Run: python shelf_fdm.py --n 80 --out fdm80.npz
Requires NumPy, SciPy and psutil. Outputs are sampled on the Section 5 grids.
"""

import argparse
import os
import threading
import time
from pathlib import Path

for _key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[_key] = "1"

import numpy as np
import psutil
from scipy import sparse
from scipy.linalg.lapack import dpttrf, dpttrs

T_FINAL = 0.75
N_EVAL = 160
COMMON = np.linspace(0, 1, N_EVAL + 1)
TIMES = np.linspace(0, T_FINAL, 3001)
ENERGY_TIMES = np.linspace(0, T_FINAL, 301)
SNAP_IDS = [0, 100, 200, 300]
H_D = 1.0
H_S = 0.35
X_S = 0.72
W_S = 0.04
DELTA_H_M = 0.18
X_M, Y_M = 0.56, 0.62
A_M, B_M = 0.09, 0.07

AMPLITUDE = 1.0
X0, Y0 = 0.24, 0.48
A0, B0 = 0.055, 0.080

GAUGE_NAMES = np.array(["G1", "G2", "G3", "G4"])
GAUGES = np.array(
    [
        [0.38, 0.48],
        [0.56, 0.62],
        [0.69, 0.48],
        [0.84, 0.48],
    ],
    dtype=float,
)


def coefficient_h(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Smooth shelf plus localized seamount coefficient."""
    shelf = 0.5 * (H_D - H_S) * (1.0 - np.tanh((x - X_S) / W_S))
    seamount = DELTA_H_M * np.exp(-(((x - X_M) / A_M) ** 2) - ((y - Y_M) / B_M) ** 2)
    return H_S + shelf + seamount


def initial_displacement(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Boundary-compatible asymmetric localized pulse."""
    denominator = X0 * (1.0 - X0) * Y0 * (1.0 - Y0)
    boundary_factor = x * (1.0 - x) * y * (1.0 - y) / denominator
    gaussian = np.exp(-(((x - X0) / A0) ** 2) - ((y - Y0) / B0) ** 2)
    return AMPLITUDE * boundary_factor * gaussian


def coefficient_second(values, spacing):
    """Fourth-order second derivative along the first axis on all interior nodes."""
    second = np.empty_like(values[1:-1])
    second[1:-1] = (
        -values[:-4] + 16 * values[1:-3] - 30 * values[2:-2] + 16 * values[3:-1] - values[4:]
    )
    edge = np.array([10.0, -15.0, -4.0, 14.0, -6.0, 1.0])
    second[0] = edge @ values[:6]
    second[-1] = edge @ values[-6:][::-1]
    return second / (12 * spacing**2)


class NumerovLine:
    """Factor the fixed SPD line matrix, with diagonal 10/12 and off-diagonal 1/12."""

    def __init__(self, size, spacing):
        self.spacing = spacing
        self.diag, self.off, info = dpttrf(np.full(size, 10 / 12), np.full(size - 1, 1 / 12))
        if info != 0:
            raise ArithmeticError("Factorization of the Numerov matrix failed.")

    def solve(self, rhs):
        solution, info = dpttrs(
            self.diag, self.off, np.array(rhs, order="F", copy=True), overwrite_b=True
        )
        if info != 0:
            raise ArithmeticError("Numerov line solve failed.")
        return solution

    def stiffness(self, values):
        rhs = 2 * values
        rhs[1:] -= values[:-1]
        rhs[:-1] -= values[1:]
        return self.solve(rhs) / self.spacing**2

    def boundary_load(self, lower, upper, interior_shape):
        rhs = np.zeros(interior_shape)
        rhs[0] += lower / 12
        rhs[-1] += upper / 12
        return self.solve(rhs)


class CompactWave:
    """Apply the symmetric spatial operator A and the boundary-corrected load."""

    def __init__(self, h, dx, dy, q=None):
        h = np.asarray(h, dtype=float)
        minimum_intervals = 5 if q is None else 3
        if h.ndim != 2 or min(h.shape) <= minimum_intervals:
            raise ValueError(f"Use at least {minimum_intervals} intervals per direction.")
        if not np.all(np.isfinite([dx, dy])) or dx <= 0 or dy <= 0:
            raise ValueError("Both spatial spacings must be finite and positive.")
        if not np.all(np.isfinite(h)) or np.min(h) <= 0:
            raise ValueError("The nodal coefficient must be finite and positive.")
        self.dx, self.dy = dx, dy
        self.s = np.sqrt(h)
        self.interior_s = self.s[1:-1, 1:-1]
        self.shape = self.interior_s.shape
        self.xline = NumerovLine(self.shape[0], dx)
        self.yline = NumerovLine(self.shape[1], dy)
        if q is None:
            lap_s = (
                coefficient_second(self.s, dx)[:, 1:-1]
                + coefficient_second(self.s.T, dy).T[1:-1, :]
            )
            self.q = lap_s / self.interior_s
        else:
            self.q = np.broadcast_to(np.asarray(q, dtype=float), self.shape).copy()
        if not np.all(np.isfinite(self.q)):
            raise ValueError("The transformed potential must be finite.")
        bound = np.max(h) * (6 / dx**2 + 6 / dy**2 + max(0.0, np.max(self.q)))
        self.cfl_limit = 2 / np.sqrt(bound)

    def apply(self, u):
        """A u, on the interior grid. Dirichlet values of u are zero."""
        w = self.interior_s * u
        stiffness = self.xline.stiffness(w) + self.yline.stiffness(w.T).T
        return self.interior_s * (stiffness + self.q * w)

    def load(self, f):
        """Map FULL nodal forcing, including its four side traces, to the interior."""
        if np.shape(f) != self.s.shape:
            raise ValueError("Provide forcing values at every node, including all sides.")
        g = np.asarray(f, dtype=float) / self.s
        bx = self.xline.boundary_load(g[0, 1:-1], g[-1, 1:-1], self.shape)
        by = self.yline.boundary_load(g[1:-1, 0], g[1:-1, -1], self.shape[::-1]).T
        return self.interior_s * (g[1:-1, 1:-1] + bx + by)


def cubic_weights(z, n):
    start = np.clip(np.floor(z).astype(int) - 1, 0, n - 3)
    idx = start[:, None] + np.arange(4)
    weights = np.ones(idx.shape)
    for i in range(4):
        for j in range(4):
            if i != j:
                weights[:, i] *= (z - idx[:, j]) / (i - j)
    return idx, weights


def sampler(n, pts):
    """Cubic Lagrange map from zero-boundary interior values to query points."""
    x, y = np.asarray(pts).T * n
    ix, wx = cubic_weights(x, n)
    iy, wy = cubic_weights(y, n)
    ix, iy, w = np.broadcast_arrays(ix[:, :, None], iy[:, None, :], wx[:, :, None] * wy[:, None, :])
    rows = np.broadcast_to(np.arange(len(x)).reshape((-1,) + (1,) * (w.ndim - 1)), w.shape)
    mask = (ix > 0) & (ix < n) & (iy > 0) & (iy < n) & (w != 0)
    return sparse.csr_matrix(
        (w[mask], (rows[mask], (ix[mask] - 1) * (n - 1) + iy[mask] - 1)),
        shape=(len(x), (n - 1) ** 2),
    )


def derivative(v, axis):
    """Five-point derivative; shifted degree-four rows at the first/last two nodes."""
    u = np.moveaxis(v, axis, 0)
    d = np.empty_like(u)
    d[2:-2] = u[:-4] - 8 * u[1:-3] + 8 * u[3:-1] - u[4:]
    weights = np.array([[-25, 48, -36, 16, -3], [-3, -10, 18, -6, 1]])
    d[:2] = np.tensordot(weights, u[:5], axes=1)
    d[-2:] = -np.tensordot(weights, u[:-6:-1], axes=1)[::-1]
    return np.moveaxis(d * ((len(u) - 1) / 12), 0, axis)


def physical_energy(frames, times, axis, h):
    """Common physical-energy diagnostic on uniform output grids (unit square)."""
    speed = np.gradient(frames, times[1] - times[0], axis=0, edge_order=2)
    speed[0] = 0.0
    w = np.full(len(axis), 1.0 / (len(axis) - 1))
    w[[0, -1]] *= 0.5
    area = w[:, None] * w
    return np.array(
        [
            0.5 * np.sum(area * (v * v + h * (derivative(u, 0) ** 2 + derivative(u, 1) ** 2)))
            for u, v in zip(frames, speed)
        ]
    )


XQ, YQ = np.meshgrid(COMMON, COMMON, indexing="ij")
POINTS = np.column_stack((XQ.ravel(), YQ.ravel()))


def shelf_run(n, nt):
    axis = np.linspace(0, 1, n + 1)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    op = CompactWave(coefficient_h(x, y), 1 / n, 1 / n)
    dt = T_FINAL / nt
    if dt >= op.cfl_limit:
        raise ValueError("Step exceeds sufficient CFL limit")
    prev = initial_displacement(x, y)[1:-1, 1:-1].copy()
    gauge = sampler(n, GAUGES)
    field_map = sampler(n, POINTS)

    def project(u):
        return (field_map @ u.ravel()).reshape(XQ.shape)

    acceleration = -op.apply(prev)
    curr = prev + 0.5 * dt**2 * acceleration

    def invariant(left, right, acc_left):
        return 0.5 / n**2 * np.sum(((right - left) / dt) ** 2 - acc_left * right)

    base = invariant(prev, curr, acceleration)
    drift = 0.0
    native_g = np.empty((nt + 1, len(GAUGES)))
    native_g[0] = gauge @ prev.ravel()
    frames = np.empty((len(ENERGY_TIMES), *XQ.shape))
    frames[0] = project(prev)
    emit = 1
    for j in range(1, nt + 1):
        native_g[j] = gauge @ curr.ravel()
        while emit < len(frames) and emit * nt <= j * (len(frames) - 1):
            frac = emit * nt / (len(frames) - 1) - (j - 1)
            frames[emit] = project(prev + frac * (curr - prev))
            emit += 1
        if j < nt:
            acc = -op.apply(curr)
            following = 2 * curr - prev + dt**2 * acc
            drift = max(drift, abs(invariant(curr, following, acc) / base - 1))
            prev, curr = curr, following
    native_times = np.linspace(0, T_FINAL, nt + 1)
    gauges = np.column_stack([np.interp(TIMES, native_times, v) for v in native_g.T])
    energy = physical_energy(frames, ENERGY_TIMES, COMMON, coefficient_h(XQ, YQ))
    final = frames[-1].copy()
    return dict(
        method="Compact FDM",
        N=n,
        Nt=nt,
        dt=dt,
        T=T_FINAL,
        common_x=COMMON,
        common_y=COMMON,
        final_field=final,
        final_ux=derivative(final, 0),
        final_uy=derivative(final, 1),
        gauge_names=GAUGE_NAMES,
        gauge_locations=GAUGES,
        gauge_times=TIMES,
        gauge_values=gauges,
        energy_times=ENERGY_TIMES,
        energies=energy,
        snapshot_times=ENERGY_TIMES[SNAP_IDS],
        snapshots=frames[SNAP_IDS],
        invariant_drift=drift,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=80, choices=(40, 80, 160, 320))
    parser.add_argument("--steps", type=int, help="Override the manuscript step count")
    parser.add_argument("--out", type=Path, default=Path("fdm_shelf.npz"))
    args = parser.parse_args()
    steps = {40: 213, 80: 461, 160: 922, 320: 1698}[args.n] if args.steps is None else args.steps
    if steps < 1:
        parser.error("The number of steps must be positive.")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    proc = psutil.Process()
    peak = [proc.memory_info().rss]
    stop = threading.Event()

    def sample():
        while not stop.wait(0.005):
            peak[0] = max(peak[0], proc.memory_info().rss)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    try:
        start = time.perf_counter()
        data = shelf_run(args.n, steps)
        elapsed = time.perf_counter() - start
    finally:
        stop.set()
        monitor.join()
    peak_rss = max(peak[0], proc.memory_info().rss) / 2**20
    with args.out.open("wb") as stream:
        np.savez_compressed(stream, **data, elapsed_s=elapsed, peak_RSS_MiB=peak_rss)
    print(
        f"N={args.n}, steps={steps}, solve and sample {elapsed:.3f} s, RSS {peak_rss:.1f} MiB",
        flush=True,
    )


if __name__ == "__main__":
    main()
