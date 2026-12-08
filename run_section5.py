"""Run the shelf experiments and write the Section 5 figures, tables and CSV data.

From this directory: python run_section5.py --out section5_results
To replot and tabulate existing run NPZs: python run_section5.py --out section5_results --report-only
Requires Python 3.10+, numpy>=2, scipy, psutil, matplotlib and torch>=2.6.
The two solver scripts must be next to this file.
"""

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
FDM_LEVELS = ((40, 213), (80, 461), (160, 922))
WIDTHS = (58, 86)
REPEATS = 3


def run_jobs(out):
    """Time each FDM repeat in a fresh process. Fit each network once."""
    runs = out / "runs"
    runs.mkdir(exist_ok=True, parents=True)
    env = os.environ.copy()
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "BLIS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        env[key] = "1"

    def launch(script, args):
        subprocess.run(
            [sys.executable, "-u", str(HERE / script), *map(str, args)], check=True, env=env
        )

    launch("shelf_fdm.py", ["--n", 320, "--steps", 1698, "--out", runs / "reference.npz"])
    for n, steps in FDM_LEVELS:
        for repeat in range(1, REPEATS + 1):
            launch(
                "shelf_fdm.py",
                ["--n", n, "--steps", steps, "--out", runs / f"fdm_{n}_r{repeat}.npz"],
            )
    for k in WIDTHS:
        launch(
            "shelf_pinn.py",
            [
                "--width",
                k,
                "--windows",
                64,
                "--iterations",
                12,
                "--checkpoint",
                runs / f"pinn_{k}.pt",
                "--out",
                runs / f"pinn_{k}.npz",
            ],
        )


def load_run(path):
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def first_arrivals(times, traces, threshold=0.01):
    """Linear interpolation of the *magnitude* at its first threshold crossing."""
    arrivals = []
    for index, trace in enumerate(np.abs(traces.T), start=1):
        hits = np.flatnonzero(trace >= threshold)
        if not len(hits):
            raise ValueError(f"G{index} never reaches the arrival threshold {threshold}.")
        i = hits[0]
        if i == 0:
            arrivals.append(times[0])
        else:
            weight = (threshold - trace[i - 1]) / (trace[i] - trace[i - 1])
            arrivals.append(times[i - 1] + weight * (times[i] - times[i - 1]))
    return np.array(arrivals)


def diagnostics(data, ref):
    from shelf_fdm import derivative

    for key in (
        "common_x",
        "common_y",
        "gauge_locations",
        "gauge_times",
        "energy_times",
        "snapshot_times",
    ):
        if not np.array_equal(data[key], ref[key]):
            raise ValueError(f"{key} differs from the reference sampling.")
    for key in ("final_field", "snapshots", "gauge_values", "energies"):
        if data[key].shape != ref[key].shape or not np.all(np.isfinite(data[key])):
            raise ValueError(f"Invalid output for {key}.")
    w = np.ones(len(ref["common_x"])) / (len(ref["common_x"]) - 1)
    w[[0, -1]] *= 0.5
    area = w[:, None] * w

    def l2sq(v):
        return np.sum(area * v**2)

    def h1sq(v):
        return l2sq(v) + l2sq(derivative(v, 0)) + l2sq(derivative(v, 1))

    target = ref["final_field"]
    diff = data["final_field"] - target
    times = ref["gauge_times"]
    trace = ref["gauge_values"]
    residual = data["gauge_values"] - trace
    waves = np.sqrt(
        np.trapezoid(residual**2, x=times, axis=0) / np.trapezoid(trace**2, x=times, axis=0)
    )
    arrivals = first_arrivals(times, data["gauge_values"])
    ref_arrivals = first_arrivals(times, trace)
    energies = data["energies"]
    metrics = dict(
        relative_L2=np.sqrt(l2sq(diff) / l2sq(target)),
        max_nodal=np.max(np.abs(diff)),
        relative_H1=np.sqrt(h1sq(diff) / h1sq(target)),
        mean_gauge=np.mean(waves),
        max_arrival=np.max(np.abs(arrivals - ref_arrivals)),
        energy_drift=np.max(np.abs(energies / energies[0] - 1)),
    )
    return metrics, waves, arrivals


def write_csv(file, columns, rows):
    with file.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def sci(value):
    mantissa, exponent = f"{value:.5e}".split("e")
    return rf"${mantissa}\times 10^{{{int(exponent)}}}$"


def tex_table(labels, caption, columns, headers, rows):
    end = r" \\"
    parts = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{" + caption + "}",
        "".join(r"\label{" + label + "}" for label in labels),
        r"\small",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{@{}" + columns + "@{}}",
        r"\hline",
        " & ".join(headers) + end,
        r"\hline",
    ]
    parts.extend(" & ".join(row) + end for row in rows)
    return "\n".join([*parts, r"\hline", r"\end{tabular}", r"\end{table}", ""])


def write_figures(out, ref, fdm, pinn):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from shelf_fdm import coefficient_h, initial_displacement

    def save(fig, name):
        for extension in ("pdf", "png"):
            fig.savefig(out / f"{name}.{extension}", dpi=220)
        plt.close(fig)

    grid = ref["common_x"]
    half = (grid[1] - grid[0]) / 2
    extent = (-half, 1 + half, -half, 1 + half)

    def field(ax, values, **kwargs):
        im = ax.imshow(values.T, origin="lower", extent=extent, interpolation="nearest", **kwargs)
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, 0.5, 1], yticks=[0, 0.5, 1])
        return im

    x, y = np.meshgrid(grid, grid, indexing="ij")
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), layout="constrained")
    for ax, values, title in zip(
        axes,
        (coefficient_h(x, y), initial_displacement(x, y)),
        ("Depth coefficient", "Initial displacement"),
    ):
        im = field(ax, values, cmap="viridis")
        fig.colorbar(im, ax=ax, shrink=0.82)
        ax.set(title=title, xlabel="$x$", ylabel="$y$")
    for j, (gx, gy) in enumerate(ref["gauge_locations"], start=1):
        axes[0].plot(gx, gy, "o", mfc="white", mec="black", ms=4)
        axes[0].annotate(f"G{j}", (gx, gy), xytext=(2, 5), textcoords="offset points")
    save(fig, "heterogeneous_setup")

    fig, axes = plt.subplots(2, 4, figsize=(11, 5.25), layout="constrained")
    for j, t in enumerate(ref["snapshot_times"]):
        pair = [fdm["snapshots"][j], pinn["snapshots"][j]]
        limit = max(np.abs(u).max() for u in pair)
        norm = Normalize(-limit, limit)
        for row, ax in enumerate(axes[:, j]):
            im = field(ax, pair[row], cmap="RdBu_r", norm=norm)
            if row == 0:
                ax.set_title(f"$t={t:.2f}$")
            else:
                ax.set_xlabel("$x$")
            if j == 0:
                ax.set_ylabel(("Compact FDM" if row == 0 else "Time-windowed PINN") + "\n$y$")
        fig.colorbar(im, ax=axes[:, j], location="bottom", shrink=0.80, pad=0.03, aspect=26)
    save(fig, "shelf_wavefields")

    series = [
        (ref, "Reference ($N=320$)", "#777777", "-", 2.6),
        (fdm, "Compact ($N=80$)", "#0069a2", "--", 1.5),
        (pinn, "PINN ($K=86$)", "#b44a1f", ":", 1.6),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for j, ax in enumerate(axes.flat):
        for run, name, color, style, lw in series:
            ax.plot(run["gauge_times"], run["gauge_values"][:, j],
                    style, color=color, lw=lw, label=name)
        ax.set(title=f"$G_{j+1}$", xlabel="$t$", ylabel="$u$", xlim=(0, 0.75))
        if j == 0:
            ax.legend(fontsize=8, frameon=False)
    save(fig, "shelf_gauges")

    fig, ax = plt.subplots(figsize=(7.8, 3.3), layout="constrained")
    for run, name, color, style, lw in series:
        energy = run["energies"]
        ax.plot(
            run["energy_times"],
            100 * (energy / energy[0] - 1),
            style,
            color=color,
            lw=lw,
            label=name,
        )
    ax.set(xlabel="$t$", ylabel="Relative energy change (%)", xlim=(0, 0.75))
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.22)
    save(fig, "shelf_energy")


def report(out):
    runs = out / "runs"
    tables, figures = out / "tables", out / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    ref = load_run(runs / "reference.npz")
    if (int(ref["N"]), int(ref["Nt"])) != (320, 1698):
        raise ValueError("The reference must be the N=320, 1698-step compact run.")
    perf = []
    repeats = []
    for n, steps in FDM_LEVELS:
        costs = []
        for repeat in range(1, REPEATS + 1):
            run = load_run(runs / f"fdm_{n}_r{repeat}.npz")
            if (int(run["N"]), int(run["Nt"])) != (n, steps):
                raise ValueError(f"Inconsistent FDM run for N={n}.")
            costs.append((float(run["elapsed_s"]), float(run["peak_RSS_MiB"])))
            repeats.append((n, steps, repeat, *costs[-1]))
            if repeat == 1:
                metrics, waves, arrivals = diagnostics(run, ref)
                if n == 80:
                    fdm, f_scores, f_wave, f_arr = run, metrics, waves, arrivals
        sec, rss = np.mean(costs, axis=0)
        perf.append(("Compact", n, steps, (n - 1) ** 2, metrics["relative_L2"], sec, rss))

    for width in WIDTHS:
        run = load_run(runs / f"pinn_{width}.npz")
        if (int(run["K"]), int(run["windows"])) != (width, 64):
            raise ValueError(f"Inconsistent PINN run for K={width}.")
        metrics, waves, arrivals = diagnostics(run, ref)
        perf.append(
            (
                "PINN",
                width,
                64,
                int(run["parameters_per_window"]),
                metrics["relative_L2"],
                float(run["training_s"]),
                None,
            )
        )
        if width == 86:
            pinn, p_scores, p_wave, p_arr = run, metrics, waves, arrivals

    row_names = {
        "relative_L2": r"Relative final-time $L^2$ error",
        "max_nodal": "Maximum absolute final-time nodal error",
        "relative_H1": r"Relative final-time discrete $H^1$ error",
        "mean_gauge": "Mean relative gauge-waveform error",
        "max_arrival": "Maximum absolute arrival-time error",
        "energy_drift": "Maximum relative physical-energy drift",
    }
    acc = [(k, f_scores[k], p_scores[k]) for k in row_names]
    write_csv(tables / "accuracy.csv", ("diagnostic", "compact_N80", "pinn_K86"), acc)
    write_csv(
        tables / "performance.csv",
        ("method", "N_or_K", "steps_or_windows", "size", "relative_L2", "time_s", "peak_RSS_MiB"),
        perf,
    )
    write_csv(
        tables / "fdm_repeat_costs.csv",
        ("N", "steps", "repeat", "seconds", "peak_RSS_MiB"),
        repeats,
    )
    ref_arr = first_arrivals(ref["gauge_times"], ref["gauge_values"])
    write_csv(
        tables / "per_gauge.csv",
        (
            "gauge",
            "reference_arrival",
            "fdm_arrival",
            "pinn_arrival",
            "fdm_waveform_error",
            "pinn_waveform_error",
        ),
        zip(("G1", "G2", "G3", "G4"), ref_arr, f_arr, p_arr, f_wave, p_wave),
    )
    energy_rows = zip(ref["energy_times"], ref["energies"], fdm["energies"], pinn["energies"])
    write_csv(tables / "energy.csv", ("time", "reference", "compact_N80", "pinn_K86"), energy_rows)
    gauges = np.column_stack(
        [ref["gauge_times"], ref["gauge_values"], fdm["gauge_values"], pinn["gauge_values"]]
    )
    write_csv(
        tables / "gauge_records.csv",
        ["time"]
        + [f"{m}_G{j}" for m in ("reference", "compact_N80", "pinn_K86") for j in range(1, 5)],
        gauges,
    )

    accuracy_table = tex_table(
        ["tab:heterogeneous-accuracy", "tab:shelf-neural-architectures"],
        r"Shelf diagnostics for the representative runs. Field, waveform and arrival errors use "
        r"the compact $N=320$ reference. Each energy drift is relative to the run's initial energy.",
        "lrr",
        ["Diagnostic", r"Compact FDM ($N=80$)", r"Time-windowed PINN ($K=86$)"],
        [(row_names[k], sci(a), sci(b)) for k, a, b in acc],
    )
    performance_rows = []
    for method, n, steps, size, err, sec, rss in perf:
        symbol = "N" if method == "Compact" else "K"
        performance_rows.append(
            (
                f"{method} ${symbol}={n}$",
                str(steps),
                f"{size:,}",
                sci(err),
                f"{sec:.3f}" if rss is not None else (f"{sec:.2f}" if np.isfinite(sec) else "---"),
                "---" if rss is None else f"{rss:.1f}",
            )
        )
    performance_table = tex_table(
        ["tab:performance-scalability"],
        r"Shelf accuracy and recorded CPU costs. Compact times and peak RSS are means of three "
        r"fresh runs including integration and output evaluation. PINN times cover one fit "
        r"including checkpoint creation. PINN size is the number of parameters per window. "
        r"Peak RSS was measured only for the compact runs.",
        "lrrrrr",
        ["Configuration", "Steps or windows", "Size", r"Relative $L^2$", "Time (s)", "RSS (MiB)"],
        performance_rows,
    )
    (tables / "shelf_accuracy.tex").write_text(accuracy_table, encoding="utf-8")
    (tables / "shelf_performance.tex").write_text(performance_table, encoding="utf-8")
    write_figures(figures, ref, fdm, pinn)
    print(accuracy_table, performance_table, sep="\n")
    print(f"Section 5 tables and figures: {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("section5_results"))
    parser.add_argument(
        "--report-only",
        action="store_true",
        help="Use existing solver outputs to regenerate the tables and figures.",
    )
    args = parser.parse_args()
    if not args.report_only:
        run_jobs(args.out)
    report(args.out)


if __name__ == "__main__":
    main()
