"""Reproduce the native G1 upper-target transition figure (AI-assisted report).

Run python plot_motion.py to recompute the cells from the retained ACP events
and render the figure. Use python plot_motion.py --from-csv to redraw from
the delivered cell counts and event-level mean errors. Dependencies: pandas,
NumPy and Matplotlib. No simulator or model checkpoint is required.

Selection and edges follow acl_v1/motion.py::difficulty_table(one_second=True)
and acl_v1/heatmaps.py. A is the RMS of 15 planned changes of joint angle.
J is the RMS of the 15 changes of the linearly interpolated reference slope
across the boundary, in degrees/s. Each event contributes one vote. First
average the planar-error norms of observed steps through first termination
or 1 s, then average those event means within each cell.

CSV source_file resolves relative to the report directory containing this
script. archive_member identifies the corresponding member in the v1 tarball.
Zero-event cells have zero totals and undefined rates and means.
"""
import argparse
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
EVENTS = HERE.parent / "课程难度分析_7YTlRK" / "event_features.pkl.gz"
ANGLE = np.array([0., 5., 15., 30., np.inf])
SLOPE = np.array([0., 10., 30., 60., np.inf])
FLAGS = ["pre_push", "pre_cmd_change", "window1s_push", "window1s_cmd_change", "window1s_censored"]
OUTCOMES = [
    ("failure_rate_pct", "Non-timeout termination", "Failure rate (%)", "Blues", 100),
    ("mean_planar_error_m_s", "Planar velocity error", "Planar error (m/s)", "YlGnBu", 1.4),
]


def bin_events(path):
    all_events = pd.read_pickle(path)
    sel = all_events.query("method == 'homie' and rho == 1 and it in [100, 2000]").copy()
    assert not sel.duplicated(["it", "env", "segment"]).any()
    known_history = sel.slope_change_rms_rad_s.notna()
    assert sel[FLAGS].isin([0, 1]).all().all()
    events = sel.loc[known_history & sel[FLAGS].eq(0).all(axis=1)].copy()
    assert np.isfinite(events[["plan_rms_rad", "slope_change_rms_rad_s", "window1s_planar_error_m_s"]]).all().all()
    events["a"] = np.searchsorted(ANGLE[1:-1], np.degrees(events.plan_rms_rad), side="right")
    events["j"] = np.searchsorted(SLOPE[1:-1], np.degrees(events.slope_change_rms_rad_s), side="right")
    source_name = Path(os.path.relpath(path.resolve(), HERE)).as_posix()
    records = []
    for it in (100, 2000):
        selected = events[events.it.eq(it)]
        for j in range(4):
            for a in range(4):
                cell = selected[selected.a.eq(a) & selected.j.eq(j)]
                n = len(cell)
                ended = int(cell.window1s_failed.sum())
                error_sum = cell.window1s_planar_error_m_s.sum()
                records.append(dict(
                    figure="motion_boundaries", panels=f"update {it}: failure and planar error",
                    method="homie", update=it, rho=1, a_index=a, j_index=j,
                    a_min_deg=ANGLE[a], a_max_deg_exclusive=ANGLE[a + 1],
                    j_min_deg_s=SLOPE[j], j_max_deg_s_exclusive=SLOPE[j + 1],
                    candidates_at_checkpoint=int(sel.it.eq(it).sum()), eligible_at_checkpoint=len(selected),
                    n=n, n_non_timeout_terminations=ended, n_without_non_timeout_termination=n-ended,
                    failure_rate_pct=(100 * ended / n if n else np.nan),
                    sum_event_mean_planar_error_m_s=error_sum,
                    mean_planar_error_m_s=(error_sum / n if n else np.nan),
                    source_file=source_name, archive_member=f"acl_v1_full_s1.7YTlRK/homie/motion_{it:05d}/events.csv.gz",
                    source_fields="method,it,rho,env,segment,plan_rms_rad,slope_change_rms_rad_s,"
                                  + ",".join(FLAGS) + ",window1s_failed,window1s_planar_error_m_s",
                ))
    table = pd.DataFrame(records)
    assert len(table) == 32 and table.n.sum() == len(events)
    return table


def draw(table, path):
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 8,
                         "axes.labelsize": 8, "axes.linewidth": 0.55, "xtick.labelsize": 7.5,
                         "ytick.labelsize": 7.5, "xtick.major.size": 0, "ytick.major.size": 0})
    fig, axes = plt.subplots(2, 2, figsize=(6.75, 4.85), sharex=True, sharey=True)
    fig.subplots_adjust(left=.154, right=.989, bottom=.226, top=.866, wspace=.09, hspace=.18)
    for col, (field, title, cbar_label, palette, limit) in enumerate(OUTCOMES):
        cmap = plt.get_cmap(palette).copy()
        cmap.set_bad("#dedfe1")
        scale = colors.Normalize(vmin=0, vmax=limit)
        for row, it in enumerate((100, 2000)):
            ax = axes[row, col]
            df = table[table["update"].eq(it)].sort_values(["j_index", "a_index"])
            assert len(df) == 16
            values = df[field].to_numpy().reshape(4, 4)
            counts = df.n.to_numpy().reshape(4, 4)
            assert np.nanmin(values) >= 0 and np.nanmax(values) <= limit
            mesh = ax.pcolormesh(np.arange(5), np.arange(5), values, cmap=cmap, norm=scale,
                                 edgecolors="white", linewidth=.65)
            for j, a in np.ndindex((4, 4)):
                if counts[j, a] == 0:
                    continue
                v = values[j, a]
                rgb = np.array(cmap(scale(v))[:3])
                lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
                ink = "white" if lin @ [0.2126, 0.7152, 0.0722] < 0.179 else "#11151d"
                label = f"{v:.1f}%" if col == 0 else f"{v:.2f}"
                ax.text(a+.5, j+.60, label, color=ink, ha="center", va="center", weight="bold", fontsize=8)
                ax.text(a+.5, j+.25, f"n={counts[j,a]}", color=ink, ha="center", va="center", fontsize=6.9)
            ax.set(xlim=(0, 4), ylim=(0, 4), xticks=np.arange(4)+.5, yticks=np.arange(4)+.5)
            ax.set_xticklabels(["[0, 5)", "[5, 15)", "[15, 30)", r"$\geq 30$"])
            ax.set_yticklabels(["[0, 10)", "[10, 30)", "[30, 60)", r"$\geq 60$"])
            for spine in ax.spines.values():
                spine.set_color("#acb2b9")
            if row == 0:
                ax.set_title(title, loc="left", pad=6, fontsize=9.5, weight="bold")
            if col == 0:
                ax.set_ylabel(f"Update {it:,}", weight="bold")
        bounds = axes[1, col].get_position()
        bar_ax = fig.add_axes([bounds.x0 + .025, .095, bounds.width - .05, .020])
        bar = fig.colorbar(mesh, cax=bar_ax, orientation="horizontal")
        bar.solids.set_rasterized(False)
        bar.solids.set_edgecolor("face")
        bar.set_ticks([0, 25, 50, 75, 100] if col == 0 else [0, .35, .70, 1.05, 1.4])
        bar.ax.tick_params(pad=2)
        bar.set_label(cbar_label, labelpad=1.5)
    fig.text(.155, .963, r"Vertical axis shows the RMS reference angular-velocity change $J$ (deg/s)", fontsize=8.0)
    fig.text(.986, .963, "Gray = no events", fontsize=7.3, ha="right", color="#4c535b")
    fig.text(.573, .143, r"RMS planned joint-angle change $A$ (deg)", ha="center")
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--events", type=Path, default=EVENTS)
    parser.add_argument("--from-csv", action="store_true", help="Redraw from the included figure_data table")
    args = parser.parse_args()
    csv = HERE / "figure_data" / "motion_boundaries.csv"
    pdf = HERE / "HOMIE_TeX" / "figures" / "motion_boundaries.pdf"
    pdf.parent.mkdir(parents=True, exist_ok=True)
    if args.from_csv:
        cells = pd.read_csv(csv)
    else:
        cells = bin_events(args.events)
        csv.parent.mkdir(parents=True, exist_ok=True)
        cells.to_csv(csv, index=False)
    draw(cells, pdf)
