"""One shared look for every chart in the project.

Calling ``set_style()`` at the top of a notebook gives all figures the same
fonts, colours and light grid, so the report looks like one piece of work.
"""
import matplotlib as mpl
import matplotlib.pyplot as plt

from ml import config

# Categorical colours, always used in this order.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SEQ_CMAP = "Blues"      # magnitude (one hue, light -> dark)
DIV_CMAP = "RdBu_r"     # correlation (-1 blue ... 0 neutral ... +1 red)


def set_style():
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 140,
        "savefig.bbox": "tight",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 13,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
        "axes.prop_cycle": mpl.cycler(color=[BLUE, ORANGE, AQUA]),
    })


def save(fig, name: str):
    """Save a figure into reports/figures/ so the README can show it."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(config.FIGURES_DIR / f"{name}.png")


def money(x, _pos=None):
    """Axis formatter: 1250000 -> '$1.25M', 450000 -> '$450K'."""
    if abs(x) >= 1e6:
        return f"${x / 1e6:.2g}M" if x % 1e6 else f"${x / 1e6:.0f}M"
    return f"${x / 1e3:.0f}K"


money_fmt = plt.FuncFormatter(money)
