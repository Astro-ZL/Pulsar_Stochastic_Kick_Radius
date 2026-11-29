"""Reproduce Figure 4 from the saved Maxwellian posterior draws."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator, NullFormatter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from archive_paths import run_dir
from r2_results import maxwellian_radius_rows


def main():
    rows = maxwellian_radius_rows()
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 8.5,
        "axes.labelsize": 10,
        "axes.linewidth": 0.85,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.top": True, "ytick.right": True,
        "xtick.major.size": 3.2, "ytick.major.size": 3.2,
        "xtick.minor.size": 1.8, "ytick.minor.size": 1.8,
        "pdf.fonttype": 42,
    })
    fig, ax = plt.subplots(figsize=(3.55, 2.95))
    for case, label, color, offset, face in [
        ("maxwell_fixed", r"Fixed $M,I$", "#de9629", -0.023, "#de9629"),
        ("maxwell_marginalized", r"Marginalized $M,I$", "#969696", 0.023, "white"),
    ]:
        subset = sorted((row for row in rows if row["case"] == case),
                        key=lambda row: row["zeta_upper"])
        x = np.array([row["zeta_upper"] for row in subset]) * 10**offset
        med = np.array([row["median"] for row in subset])
        lo = np.array([row["q16"] for row in subset])
        hi = np.array([row["q84"] for row in subset])
        ax.errorbar(x, med, yerr=[med-lo, hi-med], fmt="o", linestyle="none",
                    color=color, ecolor=color, markerfacecolor=face,
                    markeredgecolor=color, markeredgewidth=0.8,
                    markersize=3.5, elinewidth=0.75, capsize=1.4,
                    capthick=0.75, label=label, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.68, 1470)
    ax.set_ylim(0.18, 55)
    ax.xaxis.set_major_locator(FixedLocator([1, 10, 100, 1000]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_major_locator(FixedLocator([0.3, 1, 3, 10, 30]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
    ax.yaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.grid(axis="y", which="major", color="0.88", linewidth=0.5, zorder=0)
    ax.set_xlabel(r"Upper limit of the $\zeta_J$ prior")
    ax.set_ylabel(r"$R_{\rm eff}^{\rm kick}$ (km)")
    ax.text(0.955, 0.94, r"Maxwellian, $N=47$", transform=ax.transAxes,
            ha="right", va="top", color="#44484e")
    ax.legend(loc="lower left", frameon=True, fancybox=False,
              framealpha=1, edgecolor="0.35", fontsize=8,
              borderpad=0.4, handlelength=1.2, handletextpad=0.5)
    fig.subplots_adjust(left=0.15, right=0.97, bottom=0.16, top=0.97)
    output = run_dir("figures") / "zeta_radius_maxwellian.pdf"
    fig.savefig(output)
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    main()
