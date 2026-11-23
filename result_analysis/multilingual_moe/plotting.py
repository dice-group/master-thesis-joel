"""Shared figure style, colors and saving."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from result_analysis.multilingual_moe.data import OUTPUT, ROOT

STYLE = {
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False, "font.size": 9,
    "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False,
}
TEXT_WIDTH = 453.5 / 72                     # \textwidth of the document in inches
E_MARKERS = {1: "o", 4: "s", 16: "^", 32: "D"}
SIZE_COLORS = {"A": "#2b1b5a", "B": "#8c2a6b", "C": "#e0503a", "D": "#f6a01a"}   # 93M, 190M, 349M, 590M
SIZE_MARKERS = {"A": "o", "B": "s", "C": "^", "D": "D"}


def k_colors():
    """One color per number of languages, from the inferno colormap."""
    cmap = matplotlib.colormaps["inferno"]
    return {1: cmap(.02), 12: cmap(.32), 50: cmap(.62), 200: cmap(.82)}


def sci_label(value, _=None):
    """Tick label such as 10^18 or 2x10^18."""
    exponent = int(np.floor(np.log10(value)))
    mantissa = value / 10**exponent
    if abs(mantissa - 1) < 1e-9:
        return rf"$10^{{{exponent}}}$"
    return rf"${mantissa:.0f}\times10^{{{exponent}}}$"


def save_figure(fig, name):
    path = OUTPUT / "figures" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"figure  {path.relative_to(ROOT)}")
    return path
