#!/usr/bin/env python3
"""Time-windowed strong-form PINN for the forced manufactured wave (T=1).
Run: python manufactured_time_windowed_pinn.py --device cpu --out figures
Requirements: torch>=2.6, numpy, matplotlib. Default computation uses float64.
On window j the trial is P_j + tau*z*V_j + tau**2*Q_j(z,x,y),
where z=(t-t_j)/tau. Q_j and its first z derivative vanish at z=0.
The next window starts from the learned endpoint displacement and velocity.
Spatial encoders are localised tanh units with a hard zero boundary trace.
The plots use a 101-by-101 field grid and 41 times on a 129-by-129 energy grid.
Training uses only the PDE, its forcing and the initial and boundary data.
"""
import argparse
import math
from pathlib import Path
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import ScalarFormatter
import numpy as np
import torch
from torch import nn
from torch.nn.utils import parametrize

D = torch.float64
T = 1.0

def initial_displacement(x, y):
    return torch.sin(torch.pi * x) * torch.sin(torch.pi * y)


def depth(x, y):
    return 1 + x.square() + y.square()


def forcing(points):
    t, x, y = points.split(1, dim=1)
    sx, sy = torch.sin(torch.pi * x), torch.sin(torch.pi * y)
    dx_phi = torch.pi * torch.cos(torch.pi * x) * sy
    dy_phi = torch.pi * sx * torch.cos(torch.pi * y)
    return torch.cos(t) * ((2 * torch.pi**2 * depth(x, y) - 1) * sx * sy
                           - 2 * x * dx_phi - 2 * y * dy_phi)


def input_jets(function, x):
    """First two input derivatives by forward automatic differentiation."""
    ones = torch.ones_like(x)
    def first(v):
        return torch.func.jvp(function, (v,), (ones,))[1]
    value, dx = torch.func.jvp(function, (x,), (ones,))
    dxx = torch.func.jvp(first, (x,), (ones,))[1]
    return value, dx, dxx


def grid_physics(axis):
    x,y = [a.detach().requires_grad_() for a in torch.meshgrid(axis,axis,indexing='ij')]
    h = depth(x,y)
    def jet(u):
        ux,uy = torch.autograd.grad(u.sum(),(x,y),create_graph=True)
        return (torch.autograd.grad((h*ux).sum(),x,retain_graph=True)[0]
                +torch.autograd.grad((h*uy).sum(),y)[0]).detach()
    initial_div = jet(initial_displacement(x,y))
    hx,hy = torch.autograd.grad(depth(x,y).sum(),(x,y))
    return (h.detach(),hx.detach(),hy.detach()), initial_div


class AxisNet(nn.Module):
    """A 1-D tanh hidden layer with trainable centres and slopes.
    Subtracting the linear interpolant of the endpoint values enforces zero trace.
    """
    def __init__(self, centers, spacing, width):
        super().__init__()
        self.register_buffer('base',centers)
        self.spacing, self.width = spacing, width
        self.shift = nn.Parameter(torch.zeros_like(centers))
        self.stretch = nn.Parameter(torch.zeros_like(centers))

    def forward(self, x):
        c = self.base + self.spacing*self.shift
        inv = self.stretch.exp()/(self.width*self.spacing)
        z=x[:,None]
        def bump(v, center):
            arg = (v-center)*inv
            return torch.tanh(arg+.4)-torch.tanh(arg-.4)
        def reflected(v):
            return bump(v,c)-bump(v,-c)-bump(v,2-c)
        return reflected(z)-(1-z)*reflected(0.)-z*reflected(1.)



class TimeNet(nn.Module):
    """A bias and five tanh units; their displacement output has a double zero at z=0."""
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.linspace(-1.5,1.5,5,dtype=D))
        self.log_slope = nn.Parameter(torch.full((5,),math.log(0.6),dtype=D))

    def forward(self,z):
        u=torch.tanh(z[:,None]*self.log_slope.exp()+self.bias)
        return z[:,None]**2*torch.cat((torch.ones_like(z[:,None]),u),dim=1)


def left_right(a,w,b):
    return (a@w)@b.T


class WaveBlock(nn.Module):
    def __init__(self, k):
        super().__init__()
        d=1/(k+1)
        centers = torch.arange(1,k+1,dtype=D)*d
        self.xnet=AxisNet(centers,d,1.65)
        self.ynet=AxisNet(centers.clone(),d,1.65)
        self.tnet=TimeNet()
        self.output=nn.Parameter(torch.zeros(6,k,k,dtype=D))


    def readout(self, x, y):
        """Six temporal-channel amplitudes for paired spatial coordinates."""
        return ((self.xnet(x) @ self.output)*self.ynet(y)).sum(dim=-1).T

    def forward(self, z, x, y):
        return (self.tnet(z)*self.readout(x,y)).sum(dim=1)


def get_div(w, xs, ys, xy):
    h,hx,hy=xy
    x,dx,dxx=xs
    y,dy,dyy=ys
    return (h*(left_right(dxx,w,y)+left_right(x,w,dyy))
            +hx*left_right(dx,w,y)+hy*left_right(x,w,dy))


class ScaledCoordinate(nn.Module):
    def __init__(self, base, factor):
        super().__init__()
        self.register_buffer('base',base.detach().clone())
        self.factor=factor
    def forward(self,p):
        return self.base + self.factor*(p-self.base)


def train(k, slabs, iterations, adam_steps, device):
    if k < 4 or slabs < 1 or iterations < 1:
        raise ValueError("Require width >= 4 and positive window and iteration counts.")
    tau=T/slabs
    # Interior collocation slightly oversamples the spatial hidden layers.
    n=k+max(6,k//4)
    axis=torch.arange(1,n+1,dtype=D,device=device)/(n+1)
    z=torch.as_tensor((np.polynomial.legendre.leggauss(8)[0]+1)/2,dtype=D,device=device)
    # dp and dv store div(h*grad(P_j)) and div(h*grad(V_j)) at collocation nodes.
    xy, dp=grid_physics(axis)
    dv=torch.zeros_like(dp)
    blocks=[]
    adam_history, lbfgs_history = [], []
    xx, yy = torch.meshgrid(axis,axis,indexing="ij")
    source_shape = forcing(torch.stack((torch.zeros_like(xx),xx,yy),dim=-1).reshape(-1,3)).reshape(n,n)
    one_z = torch.ones(1, dtype=D,device=device)
    for j in range(slabs):
        block=WaveBlock(k).to(device)
        local_adam, local_lbfgs = [], []
        # f(t,x,y) = cos(t) * source_shape(x,y) for this prescribed source.
        start_acceleration = dp + math.cos(j*tau)*source_shape
        # Numerical scaling of the readout coordinates only. Neural derivatives
        # below are evaluated by AD on the continuous network input.
        with torch.no_grad():
            x0=block.xnet(axis)
            px=torch.linalg.pinv(x0)
            _,_,a0=input_jets(block.tnet,z)
            pt=torch.linalg.pinv(a0)
            # Orthonormalise the readout coordinates for gradient optimisation.
            gx=torch.linalg.inv(torch.linalg.cholesky(x0.T@x0)).T
            gt=torch.linalg.inv(torch.linalg.cholesky(a0.T@a0)).T
            first=px@start_acceleration@px.T
            raw=(pt@torch.ones_like(z))[:,None,None]*first
            w0=torch.linalg.solve(gx,raw)
            w0=torch.linalg.solve(gx,w0.transpose(-1,-2)).transpose(-1,-2)
            w0=torch.linalg.solve(gt,w0.flatten(1)).reshape_as(raw)
            scale=start_acceleration.square().mean().sqrt().clamp(min=1.)
            # Output parameters are acceleration amplitudes normalised by local RMS.
            block.output.copy_(w0/scale)
        # In physical units the wave residual is Q_zz - tau**2*div(h*grad(Q)) - target.
        target=(dp + tau*z[:,None,None]*dv
                + torch.cos((j+z)*tau)[:,None,None]*source_shape)
        def raw_weights():
            return left_right(gx,(gt@block.output.flatten(1)).reshape(6,k,k),gx)*scale

        # Fit the output layer with Adam followed by L-BFGS, then refine all encoders.
        # Cache only encoder values/derivatives while these encoders are frozen.
        with torch.no_grad():
            xs0=tuple(v@gx for v in input_jets(block.xnet,axis))
            ys0=tuple(v@gx for v in input_jets(block.ynet,axis))
            time0,_,acc0=input_jets(block.tnet,z)
            time0,acc0=time0@gt,acc0@gt
            rhs=target.flatten(1)/scale
        warm=torch.optim.LBFGS([block.output],lr=1.,max_iter=36,history_size=12,
                               line_search_fn='strong_wolfe',tolerance_grad=1e-14,tolerance_change=1e-18)
        def head_residual():
            w=block.output
            acc=acc0@left_right(xs0[0],w,ys0[0]).flatten(1)
            div=time0@get_div(w,xs0,ys0,xy).flatten(1)
            return acc-tau*tau*div-rhs

        adam = torch.optim.Adam([block.output],lr=1e-3)
        for _ in range(adam_steps):
            adam.zero_grad(set_to_none=True)
            r = head_residual()
            local_adam.append((r.detach()*scale).square().mean().item())
            r.square().mean().backward()
            adam.step()

        def warm_loss():
            warm.zero_grad(set_to_none=True)
            r = head_residual()
            local_lbfgs.append((r.detach()*scale).square().mean().item())
            loss=r.square().sum()/len(z)
            loss.backward()
            return loss
        warm.step(warm_loss)
        def residual():
            xs=input_jets(block.xnet,axis)
            ys=input_jets(block.ynet,axis)
            t,_,tt=input_jets(block.tnet,z)
            w=raw_weights()
            acc=tt@left_right(xs[0],w,ys[0]).flatten(1)
            div=t@get_div(w,xs,ys,xy).flatten(1)
            return (acc-tau*tau*div-target.flatten(1))/scale
        # Tensor-product features couple the trainable nonlinear encoders to a
        # large readout. Scale encoder coordinates to balance gradient sizes.
        for net,names,fac in [(block.xnet,['shift','stretch'],.05),
                              (block.ynet,['shift','stretch'],.05),
                              (block.tnet,['bias','log_slope'],.005)]:
            for name in names:
                parametrize.register_parametrization(net,name,ScaledCoordinate(getattr(net,name),fac))
        opt=torch.optim.LBFGS(block.parameters(),lr=1.,max_iter=iterations,
                              history_size=10,line_search_fn='strong_wolfe',tolerance_grad=1e-13,tolerance_change=1e-16)
        def closure():
            opt.zero_grad(set_to_none=True)
            r = residual()
            local_lbfgs.append((r.detach()*scale).square().mean().item())
            loss=r.square().sum()/len(z)
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            rms=residual().square().mean().sqrt().item()*scale.item()
            w=raw_weights().clone()
            block.output.copy_(w)
            for net,names in [(block.xnet,['shift','stretch']), (block.ynet,['shift','stretch']),
                              (block.tnet,['bias','log_slope'])]:
                for name in names:
                    parametrize.remove_parametrizations(net,name,leave_parametrized=True)
            xs=input_jets(block.xnet,axis)
            ys=input_jets(block.ynet,axis)
            t,dt,_=input_jets(block.tnet,one_z)
            delta=get_div(w,xs,ys,xy).flatten(1)
            dp=dp+tau*dv+tau**2*(t@delta).reshape_as(dp)
            dv=dv+tau*(dt@delta).reshape_as(dv)
        blocks.append(block)
        adam_history.append(local_adam)
        lbfgs_history.append(local_lbfgs)
        if not math.isfinite(rms):
            raise FloatingPointError('Nonfinite training residual')
        if j%10==0 or j==slabs-1:
            print(f'Window {j+1}/{slabs}, absolute training residual RMS {rms:.5e}',flush=True)
    return blocks, adam_history, lbfgs_history


@torch.no_grad()
def evaluate_grid(blocks, axis, output_times):
    """Sample u, u_t, u_x and u_y. Differentiate the temporal and spatial encoders by AD."""
    tau = T / len(blocks)
    x, y = torch.meshgrid(axis,axis,indexing="ij")
    phi = initial_displacement(x,y)
    state = torch.stack((phi,torch.pi*torch.cos(torch.pi*x)*torch.sin(torch.pi*y),
                         torch.pi*torch.sin(torch.pi*x)*torch.cos(torch.pi*y)))
    velocity = torch.zeros_like(state)
    times = np.asarray(output_times)
    indices = np.minimum(np.floor(times/tau).astype(int),len(blocks)-1)
    records = np.empty((len(times),4,len(axis),len(axis)))
    for j,block in enumerate(blocks):
        xx,dx,_ = input_jets(block.xnet,axis)
        yy,dy,_ = input_jets(block.ynet,axis)
        amps=torch.stack((left_right(xx,block.output,yy),left_right(dx,block.output,yy),
                          left_right(xx,block.output,dy)),dim=1)
        ids=np.flatnonzero(indices==j)
        local_t=axis.new_tensor(np.r_[(times[ids]-j*tau)/tau,1.0])
        features,dt,_ = input_jets(block.tnet,local_t)
        correction=(features@amps.flatten(1)).reshape(-1,*state.shape)
        rate=(dt@amps.flatten(1)).reshape(-1,*state.shape)
        values=state+tau*local_t[:,None,None,None]*velocity+tau**2*correction
        speeds=velocity+tau*rate
        records[ids]=torch.stack((values[:-1,0],speeds[:-1,0],values[:-1,1],values[:-1,2]),dim=1).cpu().numpy()
        state,velocity=values[-1],speeds[-1]
    return records


def save_field_figure(out, exact, prediction):
    err = np.abs(prediction - exact)
    peak = max(np.abs(exact).max(), np.abs(prediction).max())
    field_norm = Normalize(vmin=-peak, vmax=peak)
    err_norm = Normalize(vmin=0, vmax=max(err.max(), np.finfo(float).tiny))
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.6), layout="constrained")
    panels = ((exact, "Exact displacement", field_norm),
              (prediction, "PINN displacement", field_norm),
              (err, "Absolute error", err_norm))
    # The samples are nodes, including both boundaries; put the pixel centres
    # at the physical nodes and clip the outside half-cells at the axes limits.
    half = 0.5 / (len(exact) - 1)
    for ax, (field, title, norm) in zip(axes, panels):
        im = ax.imshow(field.T, origin="lower", interpolation="nearest",
                       extent=(-half, 1 + half, -half, 1 + half),
                       cmap="RdBu_r", norm=norm)
        ax.set(xlabel=r"$x$", ylabel=r"$y$", title=title, xlim=(0, 1), ylim=(0, 1))
        cb = fig.colorbar(im, ax=ax, shrink=0.84)
        if norm is err_norm:
            fmt = ScalarFormatter(useMathText=True)
            fmt.set_powerlimits((0, 0))
            cb.formatter = fmt
            cb.update_ticks()
    fig.suptitle(r"Manufactured wave at $T=1$")
    fig.savefig(out / "pinn_manufactured_field.png", dpi=250)
    plt.close(fig)


def save_loss_figure(out, adam, lbfgs):
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.55), layout="constrained")
    for ax, losses, title, xlabel, color in zip(
            axes, (adam, lbfgs), ("Adam", "L-BFGS"),
            ("Optimiser step", "Closure evaluation"), ("#235f93", "#a54427")):
        offset = 0
        for window in losses:
            ax.semilogy(offset + np.arange(1,len(window)+1), window, color=color, lw=0.9)
            offset += len(window)
        ax.set(title=title, xlabel=xlabel, ylabel="Residual mean squared loss")
        ax.grid(alpha=0.22)
    fig.suptitle("Residual training history across successive windows")
    fig.savefig(out / "pinn_manufactured_loss.png", dpi=250)
    plt.close(fig)


def save_energy_figure(out, times, exact, predicted):
    relative = np.abs(predicted - exact) / exact
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.55), layout="constrained")
    left.plot(times, exact, color="#273b59", lw=1.7, label="Exact energy")
    left.plot(times[::4], predicted[::4], "o", mfc="none", mec="#b64429", ms=6,
              label="PINN (every fourth output)")
    left.set(xlabel=r"$t$", ylabel=r"$E(t)$", title="Energy of the forced wave")
    left.legend(frameon=False)
    right.plot(times, relative, "o-", color="#235f93", ms=3, lw=1.1)
    right.ticklabel_format(axis="y", style="sci", scilimits=(0, 0), useMathText=True)
    right.set(xlabel=r"$t$", ylabel=r"$|E_\theta-E_{\rm ex}|/E_{\rm ex}$",
              title="Relative error at all 41 times")
    for ax in (left, right):
        ax.grid(alpha=0.22)
    fig.savefig(out / "pinn_manufactured_energy.png", dpi=250)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",choices=("auto","cpu","cuda"),default="auto")
    parser.add_argument("--out",type=Path,default=Path("figures"))
    parser.add_argument("--threads",type=int,default=1)
    parser.add_argument("--windows",type=int,default=64)
    parser.add_argument("--width",type=int,default=48)
    parser.add_argument("--adam-steps",type=int,default=16)
    parser.add_argument("--iterations",type=int,default=12,help="Joint L-BFGS budget per window")
    args=parser.parse_args()
    if min(args.threads,args.windows,args.adam_steps,args.iterations)<1 or args.width<4:
        parser.error("Use positive counts and a width of at least four.")
    name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device=="auto" else args.device
    if name=="cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable.")
    device=torch.device(name)
    torch.set_num_threads(args.threads)
    torch.manual_seed(1234)
    args.out.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    blocks,adam,lbfgs=train(args.width,args.windows,args.iterations,args.adam_steps,device)
    print(f"Training time: {perf_counter()-start:.2f} s",flush=True)
    axis=torch.linspace(0,1,101,dtype=D,device=device)
    prediction=evaluate_grid(blocks,axis,[T])[0,0]
    x,y=np.meshgrid(axis.cpu().numpy(),axis.cpu().numpy(),indexing="ij")
    exact=np.cos(T)*np.sin(np.pi*x)*np.sin(np.pi*y)
    weights=np.ones(101); weights[[0,-1]]=0.5
    area=weights[:,None]*weights[None,:]
    rel=np.sqrt(np.sum(area*(prediction-exact)**2)/np.sum(area*exact**2))
    ts=np.linspace(0,T,41)
    axis=torch.linspace(0,1,129,dtype=D,device=device)
    _,ut,ux,uy=evaluate_grid(blocks,axis,ts).transpose(1,0,2,3)
    x,y=np.meshgrid(axis.cpu().numpy(),axis.cpu().numpy(),indexing="ij")
    weights=np.ones(129)/128; weights[[0,-1]]*=0.5
    density=.5*(ut**2+(1+x**2+y**2)*(ux**2+uy**2))
    energies=np.sum(density*weights[:,None]*weights[None,:],axis=(1,2))
    analytic=np.sin(ts)**2/8+(5*np.pi**2/12)*np.cos(ts)**2
    print(f"Relative L2 error at T=1: {rel:.8e}")
    print(f"Maximum absolute nodal error at T=1: {np.max(np.abs(prediction-exact)):.8e}")
    print(f"Maximum relative energy error over 41 times: {np.max(np.abs(energies-analytic)/analytic):.8e}")
    save_field_figure(args.out,exact,prediction)
    save_loss_figure(args.out,adam,lbfgs)
    save_energy_figure(args.out,ts,analytic,energies)
    print(f"Three figures written to {args.out.resolve()}")


if __name__=="__main__":
    main()
