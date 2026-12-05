"""Reproduce the three English report figures from the two unmodified ACP exports.

Written with AI assistance for the course report. Run with
    python plot_figures.py
or pass --input-dir PATH (parent of v1 and v2) and --output-dir PATH.
The figure_data directory alongside the figure output contains one CSV per
figure with one row per plotted observation or heatmap cell, in displayed
units. source_file is relative to --input-dir. Use --data-dir to override.
Dependencies: Python 3.8+, NumPy, pandas and Matplotlib 3.5+.

learning_curves.pdf: {v1,v2}/console.log supplies per-update Mean reward.
Each displayed return is the mean of the most recent 25 updates (shorter at
startup). {v1,v2}/METHOD/target_curve.csv supplies score and height_error_m
at all 81 common-bank test checkpoints. Convert height to cm.

sampling.pdf: v2/joint_{lp,alp,f}/curriculum.csv, next_probability, times
100. The column starting at t gives the distribution for [t,t+25). The final
checkpoint has no subsequent training interval. White rings mark the maximum.

task_response.pdf: v2/METHOD/curriculum.csv, all five methods. Compute
equal-weight means over the 21 probes at iterations 1500,1525,...,2000 for
each (method, lower, rho). Each input row already averages over 32 rollouts
observed until first termination or horizon. Height is in cm after conversion;
planar velocity uses the mean norm of the two-dimensional error in m/s.
Lines link observed test levels. No interpolation is used in the measurements.
"""
import argparse
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
VERSIONS = {
    "v1": ("homie", "lp", "alp", "f"),
    "v2": ("uniform5", "joint_fixed", "joint_lp", "joint_alp", "joint_f"),
}
LOWER = ["stand", "shallow", "deep", "slow", "fast"]
RHO = [0, 0.25, 0.5, 0.75, 1]
CHECKPOINTS = np.arange(0, 2001, 25)
CELLS = pd.MultiIndex.from_product([LOWER, RHO], names=["lower", "rho"])
STYLE = {  # Across figures the colors refer to the same sampling rule.
    "homie": ("Native HOMIE", "#151a23", "-", "D"),
    "uniform5": ("Uniform-5", "#3e72ac", "--", "s"),
    "joint_fixed": ("Joint fixed", "#151a23", ":", "D"),
    "lp": ("LP", "#00816f", "-", "o"),
    "alp": ("ALP", "#bc5611", "-", "^"),
    "f": ("Fail", "#804ba4", "-", "v"),
}
STYLE.update({f"joint_{m}": STYLE[m] for m in ("lp", "alp", "f")})


def appearance():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
        "axes.labelsize": 8, "axes.titlesize": 9, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "axes.labelcolor": "#202533",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": "#6d747c", "axes.linewidth": 0.55,
        "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
        "xtick.major.width": 0.55, "ytick.major.width": 0.55,
        "xtick.major.size": 2.3, "ytick.major.size": 2.3,
        "legend.fontsize": 7.8, "legend.frameon": False,
        "savefig.facecolor": "white",
    })


def load_inputs(input_dir):
    returns, target, probes = {}, {}, {}
    for version, methods in VERSIONS.items():
        root = input_dir / version
        log = (root / "console.log").read_text(encoding="utf-8", errors="replace")
        starts = list(re.finditer(r"ACL_START method=(\w+) train_envs=4096 iterations=2000", log))
        assert "ACL_SUITE_PASS" in log and sorted(m[1] for m in starts) == sorted(methods)
        for i, match in enumerate(starts):
            method = match[1]
            end = starts[i + 1].start() if i + 1 < len(starts) else len(log)
            segment = log[match.end():end]
            pairs = re.findall(
                r"Learning iteration (\d+)/2000[^\n]*\n(?:(?!Learning iteration)[^\n]*\n){0,22}?\s*Mean reward:\s*([-+.\d]+)",
                segment,
            )
            raw = pd.Series([float(v) for _, v in pairs], index=[int(t) + 1 for t, _ in pairs])
            assert raw.index.tolist() == list(range(1, 2001))
            returns[method] = raw.rolling(25, min_periods=1).mean()
            t = pd.read_csv(root / method / "target_curve.csv").set_index("iteration")
            assert np.array_equal(t.index, CHECKPOINTS) and t.rho.eq(1).all()
            assert np.isfinite(t[["score", "height_error_m"]]).all().all()
            target[method] = t
            if version == "v2":
                d = pd.read_csv(root / method / "curriculum.csv")
                idx = pd.MultiIndex.from_product([CHECKPOINTS, LOWER, RHO], names=["iteration", "lower", "rho"])
                d = d.set_index(idx.names)
                assert d.index.is_unique and d.index.sort_values().equals(idx.sort_values())
                probes[method] = d.reindex(idx)
    assert len(set(pd.concat(target.values()).command_sha256)) == 1
    return returns, target, probes


def legend(fig, methods, top=1.0, with_markers=False):
    handles = []
    for method in methods:
        label, color, linestyle, marker = STYLE[method]
        handles.append(Line2D([], [], color=color, ls=linestyle, lw=1.8, label=label,
                              marker=marker if with_markers else None, ms=3.7))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.53, top), ncol=len(handles),
               columnspacing=1.25, handlelength=2, handletextpad=0.4, borderaxespad=0)


def grid(ax):
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#d8dce0", linewidth=0.5)
    ax.yaxis.set_major_locator(MaxNLocator(4, min_n_ticks=3))


def learning_curves(returns, targets, out, data_dir):
    fig, axes = plt.subplots(2, 3, figsize=(7.05, 3.98), sharex=True, sharey="col")
    fig.subplots_adjust(left=0.095, right=0.988, top=0.80, bottom=0.145, hspace=0.43, wspace=0.25)
    groups = [("homie", "uniform5", "lp", "alp", "f"), ("joint_fixed", "joint_lp", "joint_alp", "joint_f")]
    points = []
    for i, methods in enumerate(groups):
        for j, ax in enumerate(axes[i]):
            grid(ax)
            for method in methods:
                _, color, linestyle, _ = STYLE[method]
                if j == 0:
                    values = returns[method]
                elif j == 1:
                    values = targets[method].score
                else:
                    values = 100 * targets[method].height_error_m
                ax.plot(values.index / 1000, values, color=color, ls=linestyle, lw=1.05, alpha=0.92)
                version = "v1" if method in VERSIONS["v1"] else "v2"
                dates = values.index.to_numpy()
                first = np.maximum(1, dates - 24) if j == 0 else dates
                metric = ["episode_return", "target_score", "target_height_error"][j]
                points.append(pd.DataFrame({
                    "figure": "learning_curves", "panel": ["upper", "joint"][i] + "/" + metric,
                    "method": method, "update": dates, "metric": metric,
                    "value": values.to_numpy(), "unit": ["return", "score", "cm"][j],
                    "probe_rho": "" if j == 0 else "1",
                    "first_source_update": first, "last_source_update": dates,
                    "n_source_records": dates - first + 1,
                    "source_file": (f"{version}/console.log" if j == 0
                                    else f"{version}/{method}/target_curve.csv"),
                    "source_fields": ["ACL_START method,Learning iteration,Mean reward",
                                      "iteration,rho,score", "iteration,rho,height_error_m"][j],
                    "calculation": ["Trailing mean; completed update = logged iteration + 1",
                                    "Recorded score", "100 x recorded mean height error"][j],
                }))
            ax.set(xlim=(0, 2), xticks=[0, 0.5, 1.0, 1.5, 2.0])
    for ax, title in zip(axes[0], ["Training episode return", "Fixed-bank score", "Test height error (cm)"]):
        ax.set_title(title)
    axes[0, 0].set_ylabel("Upper-body\ncurricula", fontweight="bold", labelpad=5)
    axes[1, 0].set_ylabel("Joint\ncurricula", fontweight="bold", labelpad=5)
    fig.text(0.53, 0.038, "Completed PPO updates (thousands)", ha="center")
    legend(fig, ["homie", "uniform5", "joint_fixed", "lp", "alp", "f"], top=0.985)
    fig.savefig(out / "learning_curves.pdf")
    plt.close(fig)
    table = pd.concat(points, ignore_index=True)
    assert len(table) == 9 * (2000 + 81 + 81) and not table.duplicated(["panel", "method", "update"]).any()
    table.to_csv(data_dir / "learning_curves.csv", index=False)


def sampling(probes, out, data_dir):
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 4.4), sharey=True)
    fig.subplots_adjust(left=0.162, right=0.988, top=0.90, bottom=0.248, wspace=0.12)
    norm = colors.LogNorm(vmin=0.3, vmax=30)
    tables = []
    for ax, method in zip(axes, ("joint_lp", "joint_alp", "joint_f")):
        values = probes[method].next_probability.unstack("iteration").reindex(index=CELLS, columns=CHECKPOINTS[:-1])
        pct = values.to_numpy() * 100
        assert np.allclose(pct.sum(axis=0), 100) and norm.vmin <= pct.min() <= pct.max() <= norm.vmax
        mesh = ax.pcolormesh(CHECKPOINTS / 1000, np.arange(26), pct, norm=norm,
                             cmap="viridis", shading="flat", edgecolors="face", linewidth=0.15)
        row, col = np.unravel_index(np.argmax(pct), pct.shape)
        ax.plot((CHECKPOINTS[col] + 12.5) / 1000, row + 0.5, "o", ms=4, mew=1, mfc="none", mec="white")
        marked = np.zeros_like(pct, dtype=bool)
        marked[row, col] = True
        starts = np.tile(CHECKPOINTS[:-1], len(CELLS))
        tables.append(pd.DataFrame({
            "figure": "sampling", "panel": STYLE[method][0], "method": method,
            "lower": np.repeat(CELLS.get_level_values("lower"), len(CHECKPOINTS) - 1),
            "rho": np.repeat(CELLS.get_level_values("rho"), len(CHECKPOINTS) - 1),
            "block_start_update": starts, "block_end_update_exclusive": starts + 25,
            "metric": "joint_sampling_probability", "value": pct.ravel(), "unit": "percent",
            "peak_marker": marked.ravel(), "source_file": f"v2/{method}/curriculum.csv",
            "source_fields": "iteration,lower,rho,next_probability",
            "calculation": "100 x next_probability at block start",
        }))
        for y in [5, 10, 15, 20]:
            ax.axhline(y, lw=0.65, color="white")
        ax.set(xlim=(0, 2), ylim=(25, 0), xticks=[0, 0.5, 1, 1.5, 2])
        ax.set_xticklabels(["0", "0.5", "1", "1.5", "2"])
        ax.set_title(f"{STYLE[method][0]}   {pct[row, col]:.2f}% peak", fontsize=8.5)
        ax.set_yticks(np.arange(25) + 0.5)
        ax.set_yticklabels([f"{r:g}" for _ in LOWER for r in RHO], fontsize=6.8)
        ax.tick_params(axis="y", length=0, pad=3)
        ax.spines["left"].set_visible(False)
    for i, name in enumerate(["Stand", "Shallow squat", "Deep squat", "Slow walk", "Fast walk"]):
        axes[0].text(-0.16, i * 5 + 2.5, name, transform=axes[0].get_yaxis_transform(),
                     ha="right", va="center", fontsize=7.6)
    axes[0].text(-0.16, 1.015, "Command", ha="right", va="bottom", fontsize=7.6, transform=axes[0].transAxes)
    axes[0].text(-0.043, 1.015, r"$\rho$", ha="right", va="bottom", fontsize=8, transform=axes[0].transAxes)
    fig.text(0.57, 0.161, "Completed PPO updates (thousands)", ha="center", fontsize=8)
    bar = fig.colorbar(mesh, cax=fig.add_axes([0.29, 0.102, 0.49, 0.022]), orientation="horizontal")
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    ticks = [0.3, 1, 2, 10 / 3, 5, 10, 20, 30]
    bar.set_ticks(ticks, labels=["0.3", "1", "2", "3.33", "5", "10", "20", "30"])
    bar.ax.minorticks_off()
    bar.set_label("Joint sampling probability (%, logarithmic scale)", labelpad=1)
    fig.savefig(out / "sampling.pdf")
    plt.close(fig)
    table = pd.concat(tables, ignore_index=True)
    assert len(table) == 3 * 25 * 80 and table.peak_marker.sum() == 3
    table.to_csv(data_dir / "sampling.csv", index=False)


def task_response(probes, out, data_dir):
    tasks = [("deep", "Deep squat"), ("fast", "Fast walk"), ("shallow", "Shallow squat"), ("slow", "Slow walk")]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.95), sharex=True, sharey="col")
    fig.subplots_adjust(left=0.108, right=0.988, top=0.82, bottom=0.145, wspace=0.30, hspace=0.40)
    tables = []
    for k, (ax, (lower, label)) in enumerate(zip(axes.flat, tasks)):
        grid(ax)
        height = k % 2 == 0
        field = "height_error_m" if height else "planar_error_m_s"
        for method in VERSIONS["v2"]:
            name, color, linestyle, marker = STYLE[method]
            s = probes[method].xs(lower, level="lower")[field].unstack("rho").loc[1500:2000, RHO]
            assert s.shape == (21, 5) and np.isfinite(s.to_numpy()).all()
            values = s.mean(axis=0) * (100 if height else 1)
            ax.plot(RHO, values, color=color, ls=linestyle,
                    marker=marker, ms=3.6, lw=1.25, label=name)
            tables.append(pd.DataFrame({
                "figure": "task_response", "panel": label, "method": method, "lower": lower, "rho": RHO,
                "first_probe_update": s.index.min(), "last_probe_update_inclusive": s.index.max(),
                "probe_stride": 25, "n_checkpoints": len(s), "rollouts_per_checkpoint_cell": 32,
                "metric": "height_error" if height else "planar_velocity_error",
                "value": values.to_numpy(), "unit": "cm" if height else "m/s",
                "source_file": f"v2/{method}/curriculum.csv", "source_fields": f"iteration,lower,rho,{field}",
                "calculation": "100 x mean of 21 probe means" if height else "Mean of 21 probe means",
            }))
        ax.set_title(label, pad=3)
        ax.set(xticks=RHO, xlim=(-0.035, 1.035))
        ax.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
        ax.set_ylabel("Height error (cm)" if height else "Planar velocity error (m/s)")
    legend(fig, VERSIONS["v2"], top=0.985, with_markers=True)
    fig.text(0.53, 0.035, r"Upper-body parameter $\rho$ during the probe", ha="center")
    fig.savefig(out / "task_response.pdf")
    plt.close(fig)
    table = pd.concat(tables, ignore_index=True)
    assert len(table) == 4 * 5 * 5 and not table.duplicated(["method", "lower", "rho"]).any()
    table.to_csv(data_dir / "task_response.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input-dir", type=Path, default=HERE.parent / "联合课程结果_JumR1BGt" / "输入")
    parser.add_argument("--output-dir", type=Path, help="PDF directory (default: HOMIE_TeX/figures)")
    parser.add_argument("--data-dir", type=Path, help="CSV directory (default: figure_data alongside output dir)")
    args = parser.parse_args()
    data_dir = args.data_dir or (args.output_dir.parent if args.output_dir else HERE) / "figure_data"
    args.output_dir = args.output_dir or HERE / "HOMIE_TeX" / "figures"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    appearance()
    episode_returns, target_curves, probe_curves = load_inputs(args.input_dir)
    learning_curves(episode_returns, target_curves, args.output_dir, data_dir)
    sampling(probe_curves, args.output_dir, data_dir)
    task_response(probe_curves, args.output_dir, data_dir)
