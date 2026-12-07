"""Consistent, colour-blind-safe chart style for all project figures."""
import matplotlib as mpl
import matplotlib.pyplot as plt

# Validated categorical palette (fixed order, never cycled)
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
HOTEL_COLORS = {"City Hotel": SERIES[0], "Resort Hotel": SERIES[1]}
SEQ = "Blues"
DIVERGING = ["#257de0", "#d9d9d9", "#ec4647"]


def apply():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2, "axes.titlecolor": TEXT,
        "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.labelsize": 10, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "font.size": 10,
        "axes.prop_cycle": mpl.cycler(color=SERIES), "lines.linewidth": 2,
        "legend.frameon": False, "legend.fontsize": 9,
    })


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
