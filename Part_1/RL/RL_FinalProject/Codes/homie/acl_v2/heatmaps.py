"""Render the two fixed-window G1 heatmaps headlessly, using the exported bins."""
import csv

import numpy as np

from curriculum import LEVELS


ANGLE_EDGES = [5., 15., 30.]
SPEED_EDGES = [10., 30., 60.]
PLOTS = ("tracking_error_1s.png", "failure_rate_1s.png")


def grids(rows):
    shape = (len(LEVELS), len(SPEED_EDGES) + 1, len(ANGLE_EDGES) + 1)
    count = np.zeros(shape, dtype=int)
    error = np.full(shape, np.nan)
    failure = np.full(shape, np.nan)
    for row in rows:
        idx = (LEVELS.index(float(row["rho"])),
               ([0.] + SPEED_EDGES).index(float(row["slope_change_min_deg_s"])),
               ([0.] + ANGLE_EDGES).index(float(row["plan_min_deg"])))
        count[idx] = int(row["n"])
        error[idx] = float(row["mean_planar_error_m_s"])
        failure[idx] = 100 * float(row["failure_rate"])
    return count, error, failure


def plot_window(path, method, iteration):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with (path / "difficulty_bins_1s.csv").open(newline="") as stream:
        count, error, failure = grids(csv.DictReader(stream))
    stage = "saved checkpoint" if iteration < 0 else "%d completed PPO updates" % iteration
    for filename, values, vmax, title in zip(PLOTS, (error, failure), (1., 100.),
                                             ("Planar velocity error (m/s)", "Failure rate (%)")):
        cmap = plt.get_cmap("viridis").copy()
        cmap.set_bad("#e6e8eb")
        fig, axes = plt.subplots(2, 3, figsize=(12.8, 8.2), constrained_layout=True)
        fig.suptitle("%s   |   first 1 s after target change\n%s   |   %s" %
                     (title, method.upper(), stage), fontsize=15)
        for k, rho in enumerate(LEVELS):
            ax = axes.flat[k]
            im = ax.imshow(values[k], cmap=cmap, origin="lower", vmin=0, vmax=vmax,
                           interpolation="nearest", aspect="auto")
            ax.set_title("Upper-body condition   ρ = %g" % rho)
            ax.set_xticks(range(4), ["0–5", "5–15", "15–30", "≥30"])
            ax.set_yticks(range(4), ["0–10", "10–30", "30–60", "≥60"])
            ax.set_xlabel("Planned joint angle RMS (deg)")
            ax.set_ylabel("Command velocity change RMS (deg/s)")
            for y, x in np.ndindex(4, 4):
                n = count[k, y, x]
                val = values[k, y, x]
                label = ("%.3f" % val if filename == PLOTS[0] else "%.1f%%" % val) if n else ""
                ax.text(x, y, (label + "\n" if n else "") + "n=%d" % n,
                        ha="center", va="center", fontsize=8.5,
                        color="white" if n and val < .52*vmax else "#13212b")
        legend = axes.flat[-1]
        legend.axis("off")
        legend.text(.05, .75, "n = eligible target changes\nGray = no observations\n"
                    "Bins include their lower bound.\nScales are fixed across checkpoints.",
                    va="top", linespacing=1.6, transform=legend.transAxes)
        bar = legend.inset_axes([.05, .23, .85, .09])
        fig.colorbar(im, cax=bar, orientation="horizontal",
                     extend="max" if filename == PLOTS[0] else "neither").set_label(title)
        try:
            fig.savefig(path / filename, dpi=140, facecolor="white")
        finally:
            plt.close(fig)
