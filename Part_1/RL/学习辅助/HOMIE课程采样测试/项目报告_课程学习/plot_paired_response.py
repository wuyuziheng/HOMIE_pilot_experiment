"""Build the first-suite paired-response figure from its two archived analyses.

Run python plot_paired_response.py beside the report. With --from-csv the
delivered figure_data/paired_response.csv suffices. Source paths in the CSV
are relative to the report directory. Selection, bootstrap and matching
are implemented in sensitivity.py:paired_conditions next to the source tables.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
SOURCE = Path("..") / "课程难度分析_7YTlRK"
CSV = HERE / "figure_data" / "paired_response.csv"
PDF = HERE / "HOMIE_TeX" / "figures" / "paired_response.pdf"
PANELS = (
    ("Squat height tracking", "height_error_m", "cm", 100.0,
     ("deep", "Deep squat"), ("other_crouch", "Shallow squat"), "Deep − shallow"),
    ("Walking velocity tracking", "window1s_planar_error_m_s", "m/s", 1.0,
     ("fast", "Fast walk"), ("other_walk", "Slow walk"), "Fast − slow"),
)


def extract():
    paired_source = SOURCE / "paired_rho.csv"
    group_source = SOURCE / "rho_interaction.csv"
    paired = pd.read_csv(HERE / paired_source).set_index(["phase", "y", "task"], verify_integrity=True)
    contrasts = pd.read_csv(HERE / group_source).set_index(["y", "a", "b"], verify_integrity=True)
    rows = []
    for panel, metric, unit, scale, first, second, contrast_label in PANELS:
        common = dict(panel=panel, metric=metric, unit=unit, phase="500-2000",
                      rho_low=0, rho_high=1, source_to_display_factor=scale)
        within = []
        for task, label in (first, second):
            r = paired.loc[("500-2000", metric, task)]
            record = dict(common, label=label, kind="within_class", task=task, comparison_task="",
                          n_pairs=int(r.n), n_pairs_other=None, contributing_replicas=int(r.ids),
                          mean_rho0=r.rho0*scale, mean_rho1=r.rho1*scale,
                          estimate=r["diff"]*scale, ci_low=r.lo*scale, ci_high=r.hi*scale,
                          source_file=paired_source.as_posix(), source_fields="rho0,rho1,diff,lo,hi,n,ids")
            assert np.isclose(record["estimate"], record["mean_rho1"]-record["mean_rho0"])
            within.append(record)
        r = contrasts.loc[(metric, first[0], second[0])]
        estimate = r.difference_of_differences*scale
        assert np.isclose(estimate, within[0]["estimate"]-within[1]["estimate"])
        assert (int(r.n_a), int(r.n_b)) == (within[0]["n_pairs"], within[1]["n_pairs"])
        rows.extend(within)
        rows.append(dict(common, label=contrast_label, kind="between_classes",
                         task=first[0], comparison_task=second[0],
                         n_pairs=int(r.n_a), n_pairs_other=int(r.n_b), contributing_replicas=None,
                         mean_rho0=None, mean_rho1=None, estimate=estimate,
                         ci_low=r.lo*scale, ci_high=r.hi*scale, source_file=group_source.as_posix(),
                         source_fields="difference_of_differences,lo,hi,n_a,n_b"))
    data = pd.DataFrame(rows)
    for col in ("n_pairs_other", "contributing_replicas"):
        data[col] = data[col].astype("Int64")
    return data


def draw(data):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":8.3, "pdf.fonttype":42,
                         "axes.spines.top":False, "axes.spines.right":False, "axes.spines.left":False,
                         "axes.edgecolor":"#7b8a93", "axes.labelcolor":"#243846",
                         "xtick.color":"#3b4b55", "ytick.color":"#243846"})
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.50))
    fig.subplots_adjust(left=.153, right=.98, top=.83, bottom=.285, wspace=.85)
    for (panel, metric, unit, *_), ax, letter in zip(PANELS, axes, "AB"):
        sub = data[data.metric.eq(metric)]
        labels = []
        for y, r in zip([2, 1, 0], sub.itertuples()):
            contrast = r.kind == "between_classes"
            color = "#973f29" if contrast else "#205b74"
            labels.append(r.label if contrast else f"{r.label}\n{r.n_pairs:,} pairs")
            ax.errorbar(r.estimate, y, xerr=[[r.estimate-r.ci_low], [r.ci_high-r.estimate]],
                        color=color, fmt="D" if contrast else "o", markersize=5,
                        capsize=3.5, elinewidth=1.55, capthick=1.15, zorder=4)
            digits = 2 if unit == "cm" else 3
            ax.annotate(f"{r.estimate:+.{digits}f}", (r.estimate, y),
                        xytext=(0, 5), textcoords="offset points", ha="center", va="bottom",
                        fontsize=8, fontweight="semibold", color=color)
        ax.set_yticks([2, 1, 0], labels)
        ax.tick_params(axis="y", length=0, pad=5, labelsize=8)
        ax.tick_params(axis="x", length=3, labelsize=7.8)
        ax.set_ylim(-.50, 2.57)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e1e6e8", linewidth=.55)
        ax.axvline(0, color="#566771", linewidth=1, linestyle="--")
        ax.axhline(.48, color="#b9c4c8", linewidth=.65)
        ax.set_title(f"{letter}   {panel}", loc="left", fontsize=9, fontweight="bold", y=1.035)
        if unit == "cm":
            ax.set_xlim(-.23, 3.16)
            ax.set_xticks([0, 1, 2, 3])
            ax.set_xlabel("Change in height error (cm)")
        else:
            ax.set_xlim(-.024, .125)
            ax.set_xticks([0, .04, .08, .12], ["0", "0.04", "0.08", "0.12"])
            ax.set_xlabel("Change in planar velocity error (m/s)")
    fig.text(.5, .035, r"Changes from $\rho=0$ to $\rho=1$   ·   Whiskers show 95% command-replica bootstrap intervals",
             fontsize=8, ha="center", color="#3b4b55")
    fig.savefig(PDF, metadata={"Title":"Lower-command dependence of the paired upper-level response"})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--from-csv", action="store_true", help="render the delivered six-point table")
    args = parser.parse_args()
    if args.from_csv:
        points = pd.read_csv(CSV)
    else:
        points = extract()
        CSV.parent.mkdir(exist_ok=True)
        points.to_csv(CSV, index=False)
    PDF.parent.mkdir(exist_ok=True)
    draw(points)
