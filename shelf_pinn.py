"""Time-windowed strong-form PINN for the unforced shelf benchmark.
Run: python shelf_pinn.py --width 86 --out pinn86.npz --checkpoint pinn86.pt
Requires NumPy and PyTorch (the manuscript used PyTorch 2.6 CPU, float64).
Fits only the PDE, boundary and initial data. No reference is read.
"""

import argparse
from pathlib import Path
from time import perf_counter
import math
import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

D = torch.float64
T = 0.75


def depth(x, y):
    return (
        0.35
        + 0.325 * (1 - torch.tanh((x - 0.72) / 0.04))
        + 0.18 * torch.exp(-(((x - 0.56) / 0.09) ** 2) - ((y - 0.62) / 0.07) ** 2)
    )


def pulse(x, y):
    return (
        x
        * (1 - x)
        * y
        * (1 - y)
        * torch.exp(-(((x - 0.24) / 0.055) ** 2) - ((y - 0.48) / 0.08) ** 2)
        / (0.24 * 0.76 * 0.48 * 0.52)
    )


def input_jets(function, x):
    """First two input derivatives by forward automatic differentiation."""
    ones = torch.ones_like(x)

    def first(v):
        return torch.func.jvp(function, (v,), (ones,))[1]

    value, dx = torch.func.jvp(function, (x,), (ones,))
    dxx = torch.func.jvp(first, (x,), (ones,))[1]
    return value, dx, dxx


def grid_physics(axis):
    x, y = [a.detach().requires_grad_() for a in torch.meshgrid(axis, axis, indexing="ij")]
    h = depth(x, y)

    def jet(u):
        ux, uy = torch.autograd.grad(u.sum(), (x, y), create_graph=True)
        return (
            torch.autograd.grad((h * ux).sum(), x, retain_graph=True)[0]
            + torch.autograd.grad((h * uy).sum(), y)[0]
        ).detach()

    initial_div = jet(pulse(x, y))
    hx, hy = torch.autograd.grad(depth(x, y).sum(), (x, y))
    return (h.detach(), hx.detach(), hy.detach()), initial_div


class AxisNet(nn.Module):
    """A 1-D tanh hidden layer with trainable centres and slopes.
    Subtracting the linear interpolant of the endpoint values enforces zero trace.
    """

    def __init__(self, centers, spacing, width):
        super().__init__()
        self.register_buffer("base", centers)
        self.spacing, self.width = spacing, width
        self.shift = nn.Parameter(torch.zeros_like(centers))
        self.stretch = nn.Parameter(torch.zeros_like(centers))

    def forward(self, x):
        c = self.base + self.spacing * self.shift
        inv = self.stretch.exp() / (self.width * self.spacing)
        z = x[:, None]

        def bump(v, center):
            arg = (v - center) * inv
            return torch.tanh(arg + 0.4) - torch.tanh(arg - 0.4)

        def reflected(v):
            return bump(v, c) - bump(v, -c) - bump(v, 2 - c)

        return reflected(z) - (1 - z) * reflected(0.0) - z * reflected(1.0)


class TimeNet(nn.Module):
    """A bias and five tanh units; their displacement output has a double zero at z=0."""

    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.linspace(-1.5, 1.5, 5, dtype=D))
        self.log_slope = nn.Parameter(torch.full((5,), math.log(0.6), dtype=D))

    def forward(self, z):
        u = torch.tanh(z[:, None] * self.log_slope.exp() + self.bias)
        return z[:, None] ** 2 * torch.cat((torch.ones_like(z[:, None]), u), dim=1)


def left_right(a, w, b):
    return (a @ w) @ b.T


class WaveBlock(nn.Module):
    def __init__(self, k):
        super().__init__()
        d = 1 / (k + 1)
        centers = torch.arange(1, k + 1, dtype=D) * d
        self.xnet = AxisNet(centers, d, 1.65)
        self.ynet = AxisNet(centers.clone(), d, 1.65)
        self.tnet = TimeNet()
        self.output = nn.Parameter(torch.zeros(6, k, k, dtype=D))

    def readout(self, x, y):
        """Six temporal-channel amplitudes for paired spatial coordinates."""
        return ((self.xnet(x) @ self.output) * self.ynet(y)).sum(dim=-1).T

    def forward(self, z, x, y):
        return (self.tnet(z) * self.readout(x, y)).sum(dim=1)


class ShelfPINN(nn.Module):
    """Differentiable continuous predictor at paired (t,x,y) points."""

    def __init__(self, state):
        super().__init__()
        self.tau = T / state["slabs"]
        self.blocks = nn.ModuleList()
        for weights in state["blocks"]:
            block = WaveBlock(state["k"])
            block.load_state_dict(weights)
            self.blocks.append(block)

    def forward(self, t, x, y):
        t, x, y = torch.broadcast_tensors(t, x, y)
        shape = t.shape
        t, x, y = t.reshape(-1), x.reshape(-1), y.reshape(-1)
        if not torch.all((t >= 0) & (t <= T)):
            raise ValueError("Time outside [0,T]")
        displacement = pulse(x, y)
        for j, block in enumerate(self.blocks):
            z = t / self.tau - j
            amp = block.readout(x, y)
            end, end_derivative, _ = input_jets(block.tnet, t.new_ones(1))
            # Completed windows contribute their endpoint displacement plus
            # the endpoint velocity carried to the query time.
            carried = end + (z[:, None] - 1) * end_derivative
            active = block.tnet(z.clamp(0, 1))
            features = torch.where((z > 1)[:, None], carried, active)
            displacement = displacement + self.tau**2 * (amp * features).sum(dim=1)
        return displacement.reshape(shape)


def get_div(w, xs, ys, xy):
    h, hx, hy = xy
    x, dx, dxx = xs
    y, dy, dyy = ys
    return (
        h * (left_right(dxx, w, y) + left_right(x, w, dyy))
        + hx * left_right(dx, w, y)
        + hy * left_right(x, w, dy)
    )


class ScaledCoordinate(nn.Module):
    def __init__(self, base, factor):
        super().__init__()
        self.register_buffer("base", base.detach().clone())
        self.factor = factor

    def forward(self, p):
        return self.base + self.factor * (p - self.base)


def train(k=86, slabs=64, iterations=12, out=None):
    if k < 4 or slabs < 1 or iterations < 1:
        raise ValueError("Require width >= 4 and positive window and iteration counts.")
    tau = T / slabs
    # Interior collocation slightly oversamples the spatial hidden layers.
    n = k + max(6, k // 4)
    axis = torch.arange(1, n + 1, dtype=D) / (n + 1)
    z = torch.as_tensor((np.polynomial.legendre.leggauss(8)[0] + 1) / 2, dtype=D)
    xy, dp = grid_physics(axis)
    dv = torch.zeros_like(dp)
    blocks = []
    hist = []
    for j in range(slabs):
        block = WaveBlock(k)
        # Numerical scaling of the readout coordinates only. Neural derivatives
        # below are evaluated by AD on the continuous network input.
        with torch.no_grad():
            x0 = block.xnet(axis)
            px = torch.linalg.pinv(x0)
            _, _, a0 = input_jets(block.tnet, z)
            pt = torch.linalg.pinv(a0)
            # Orthonormalise the readout coordinates for gradient optimisation.
            gx = torch.linalg.inv(torch.linalg.cholesky(x0.T @ x0)).T
            gt = torch.linalg.inv(torch.linalg.cholesky(a0.T @ a0)).T
            first = px @ dp @ px.T
            raw = (pt @ torch.ones(len(z), dtype=D))[:, None, None] * first
            w0 = torch.linalg.solve(gx, raw)
            w0 = torch.linalg.solve(gx, w0.transpose(-1, -2)).transpose(-1, -2)
            w0 = torch.linalg.solve(gt, w0.flatten(1)).reshape_as(raw)
            scale = dp.square().mean().sqrt().clamp(min=1.0)
            # Output parameters are acceleration amplitudes normalised by local RMS.
            block.output.copy_(w0 / scale)
        target = dp + tau * z[:, None, None] * dv

        def raw_weights():
            return left_right(gx, (gt @ block.output.flatten(1)).reshape(6, k, k), gx) * scale

        # An output-layer L-BFGS phase uses the same pointwise PDE objective.
        # Cache only encoder values/derivatives while these encoders are frozen.
        with torch.no_grad():
            xs0 = tuple(v @ gx for v in input_jets(block.xnet, axis))
            ys0 = tuple(v @ gx for v in input_jets(block.ynet, axis))
            time0, _, acc0 = input_jets(block.tnet, z)
            time0, acc0 = time0 @ gt, acc0 @ gt
            rhs = target.flatten(1) / scale
        warm = torch.optim.LBFGS(
            [block.output],
            lr=1.0,
            max_iter=36,
            history_size=12,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-14,
            tolerance_change=1e-18,
        )

        def warm_loss():
            warm.zero_grad(set_to_none=True)
            w = block.output
            acc = acc0 @ left_right(xs0[0], w, ys0[0]).flatten(1)
            div = time0 @ get_div(w, xs0, ys0, xy).flatten(1)
            loss = (acc - tau * tau * div - rhs).square().sum() / 8
            loss.backward()
            return loss

        warm.step(warm_loss)

        def residual():
            xs = input_jets(block.xnet, axis)
            ys = input_jets(block.ynet, axis)
            t, _, tt = input_jets(block.tnet, z)
            w = raw_weights()
            acc = tt @ left_right(xs[0], w, ys[0]).flatten(1)
            div = t @ get_div(w, xs, ys, xy).flatten(1)
            return (acc - tau * tau * div - target.flatten(1)) / scale

        # Tensor-product features couple the trainable nonlinear encoders to a
        # large readout. Scale encoder coordinates to balance gradient sizes.
        for net, names, fac in [
            (block.xnet, ["shift", "stretch"], 0.05),
            (block.ynet, ["shift", "stretch"], 0.05),
            (block.tnet, ["bias", "log_slope"], 0.005),
        ]:
            for name in names:
                parametrize.register_parametrization(
                    net, name, ScaledCoordinate(getattr(net, name), fac)
                )
        opt = torch.optim.LBFGS(
            block.parameters(),
            lr=1.0,
            max_iter=iterations,
            history_size=10,
            line_search_fn="strong_wolfe",
            tolerance_grad=1e-13,
            tolerance_change=1e-16,
        )

        def closure():
            opt.zero_grad(set_to_none=True)
            loss = residual().square().sum() / 8
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            rms = residual().square().mean().sqrt().item() * scale.item()
            w = raw_weights().clone()
            block.output.copy_(w)
            for net, names in [
                (block.xnet, ["shift", "stretch"]),
                (block.ynet, ["shift", "stretch"]),
                (block.tnet, ["bias", "log_slope"]),
            ]:
                for name in names:
                    parametrize.remove_parametrizations(net, name, leave_parametrized=True)
            xs = input_jets(block.xnet, axis)
            ys = input_jets(block.ynet, axis)
            t, dt, _ = input_jets(block.tnet, torch.ones(1, dtype=D))
            delta = get_div(w, xs, ys, xy).flatten(1)
            dp = dp + tau * dv + tau**2 * (t @ delta).reshape_as(dp)
            dv = dv + tau * (dt @ delta).reshape_as(dv)
        blocks.append(block.state_dict())
        hist.append(rms)
        if not math.isfinite(rms):
            raise FloatingPointError("Nonfinite training residual")
        if j % 10 == 0 or j == slabs - 1:
            print(f"Window {j+1}/{slabs}, absolute training residual RMS {rms:.5e}", flush=True)
    state = dict(k=k, slabs=slabs, iterations=iterations, blocks=blocks, history=hist)
    if out:
        torch.save(state, out)
    return state


@torch.no_grad()
def predict(state, times, x, y, grid=True):
    """Evaluate trained displacement on an x-by-y grid or paired gauge locations."""
    times = np.atleast_1d(np.asarray(times, dtype=float))
    if np.any((times < 0) | (times > T)):
        raise ValueError("Time outside [0,T]")
    x = torch.as_tensor(x, dtype=D)
    y = torch.as_tensor(y, dtype=D)
    if not grid and x.shape != y.shape:
        raise ValueError("Paired evaluation requires matching coordinate arrays.")
    p = pulse(x[:, None], y[None, :]) if grid else pulse(x, y)
    shape = p.shape
    p = p.flatten()
    v = torch.zeros_like(p)
    result = np.empty((len(times), len(p)))
    tau = T / state["slabs"]
    js = np.minimum((times / tau).astype(int), state["slabs"] - 1)
    for j, d in enumerate(state["blocks"]):
        b = WaveBlock(state["k"])
        b.load_state_dict(d)
        sx = b.xnet(x)
        sy = b.ynet(y)
        values = left_right(sx, b.output, sy).flatten(1) if grid else ((sx @ b.output) * sy).sum(-1)
        ids = np.flatnonzero(js == j)
        if len(ids):
            z = torch.as_tensor((times[ids] - j * tau) / tau, dtype=D)
            result[ids] = (p + tau * z[:, None] * v + tau**2 * (b.tnet(z) @ values)).numpy()
        t, dt, _ = input_jets(b.tnet, torch.ones(1, dtype=D))
        p = p + tau * v + tau * tau * (t @ values)[0]
        v = v + tau * (dt @ values)[0]
    return result.reshape(len(times), *shape)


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


def evaluate(state):
    axis = np.linspace(0, 1, 161)
    energy_times = np.linspace(0, T, 301)
    gauge_times = np.linspace(0, T, 3001)
    gauges = np.array([[0.38, 0.48], [0.56, 0.62], [0.69, 0.48], [0.84, 0.48]])
    frames = predict(state, energy_times, axis, axis)
    traces = predict(state, gauge_times, gauges[:, 0], gauges[:, 1], grid=False)
    a = torch.from_numpy(axis)
    h = depth(a[:, None], a[None, :]).numpy()
    return dict(
        method="Time-windowed PINN",
        K=state["k"],
        windows=state["slabs"],
        parameters_per_window=sum(p.numel() for p in WaveBlock(state["k"]).parameters()),
        T=T,
        common_x=axis,
        common_y=axis,
        final_field=frames[-1].copy(),
        gauge_locations=gauges,
        gauge_times=gauge_times,
        gauge_values=traces,
        energy_times=energy_times,
        energies=physical_energy(frames, energy_times, axis, h),
        snapshot_times=energy_times[::100],
        snapshots=frames[::100].copy(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=86)
    parser.add_argument("--windows", type=int, default=64)
    parser.add_argument("--iterations", type=int, default=12, help="Joint L-BFGS cap per window")
    parser.add_argument("--out", type=Path, default=Path("pinn_shelf.npz"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", type=Path, help="Destination for newly fitted weights")
    group.add_argument("--load", type=Path, help="Evaluate existing weights, skipping training")
    args = parser.parse_args()
    torch.set_num_threads(1)
    weights_path = args.load or args.checkpoint or args.out.with_suffix(".pt")
    if weights_path.resolve() == args.out.resolve():
        parser.error("Choose different paths for checkpoint weights and the sampled NPZ output.")
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.load:
        state = torch.load(args.load, map_location="cpu", weights_only=True)
        training_seconds = float("nan")
    else:
        checkpoint = args.checkpoint or args.out.with_suffix(".pt")
        checkpoint.parent.mkdir(exist_ok=True, parents=True)
        start = perf_counter()
        state = train(args.width, args.windows, args.iterations, checkpoint)
        training_seconds = perf_counter() - start
        print(f"Training and checkpoint: {training_seconds:.3f} s", flush=True)
    start = perf_counter()
    results = evaluate(state)
    with args.out.open("wb") as stream:
        np.savez_compressed(
            stream,
            **results,
            training_s=training_seconds,
            evaluation_s=perf_counter() - start,
            torch_version=str(torch.__version__),
        )
    print(f"Wrote shelf predictions to {args.out}", flush=True)


if __name__ == "__main__":
    main()
