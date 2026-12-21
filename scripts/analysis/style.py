"""Shared visual style for plotly and seaborn figures (palette, labels, templates)."""

import matplotlib as mpl
import plotly.graph_objects as go
import plotly.io as pio
import seaborn as sns

# Categorical slots 1-3 validated all-pairs for CVD; LAMB (aqua) is low-contrast, so every
# chart also encodes the optimizer by marker symbol and direct labels.
OPTIMIZER_COLORS = {"SGD": "#2a78d6", "Adam": "#eb6834", "LAMB": "#1baf7a"}
OPTIMIZER_SYMBOLS = {"SGD": "circle", "Adam": "square", "LAMB": "diamond"}
OPTIMIZER_MARKERS = {"SGD": "o", "Adam": "s", "LAMB": "D"}

# Ordinal blue ramp for noise intensity (0 -> strongest), lightest step still >= 2:1 on white.
NOISE_LEVEL_RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
SEQUENTIAL_CMAP = mpl.colors.LinearSegmentedColormap.from_list(
    "blue_seq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
)

TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
GRID = "#e6e5e1"
SURFACE = "#ffffff"
FONT = "Arial, Helvetica, sans-serif"

SCENARIO_LABELS = {
    "no_noise": "Без шума",
    "gaussian_0.04": "Gaussian σ=0.04",
    "gaussian_0.08": "Gaussian σ=0.08",
    "gaussian_0.10": "Gaussian σ=0.10",
    "salt_pepper_0.01": "S&P 1%",
    "salt_pepper_0.03": "S&P 3%",
    "salt_pepper_0.07": "S&P 7%",
}


def register_plotly_template() -> None:
    """Minimal light template: hairline grid, recessive axes, secondary-ink ticks."""
    axis = dict(
        showgrid=True,
        gridcolor=GRID,
        gridwidth=1,
        zeroline=False,
        showline=True,
        linecolor="#c9c8c3",
        linewidth=1,
        ticks="outside",
        tickcolor="#c9c8c3",
        tickfont=dict(color=TEXT_SECONDARY, size=12),
        title=dict(font=dict(color=TEXT_SECONDARY, size=13)),
    )
    template = go.layout.Template(
        layout=dict(
            font=dict(family=FONT, color=TEXT_PRIMARY, size=13),
            paper_bgcolor=SURFACE,
            plot_bgcolor=SURFACE,
            xaxis=axis,
            yaxis=axis,
            title=dict(
                font=dict(size=17, color=TEXT_PRIMARY), x=0.5, xanchor="center", xref="paper", y=0.97, yanchor="top"
            ),
            legend=dict(
                orientation="h",
                yref="container",
                yanchor="bottom",
                y=0.02,
                xanchor="center",
                x=0.5,
                font=dict(color=TEXT_PRIMARY, size=13),
                bgcolor="rgba(0,0,0,0)",
            ),
            hoverlabel=dict(bgcolor="white", bordercolor=GRID, font=dict(family=FONT, color=TEXT_PRIMARY)),
            hovermode="closest",
            margin=dict(l=75, r=30, t=70, b=120),
        )
    )
    pio.templates["report"] = template
    pio.templates.default = "report"


def set_seaborn_theme() -> None:
    sns.set_theme(
        style="whitegrid",
        font="Arial",
        rc={
            "axes.edgecolor": "#c9c8c3",
            "axes.labelcolor": TEXT_SECONDARY,
            "axes.titlesize": 13,
            "axes.titlelocation": "center",
            "axes.titleweight": "normal",
            "axes.titlecolor": TEXT_PRIMARY,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": TEXT_SECONDARY,
            "ytick.color": TEXT_SECONDARY,
            "text.color": TEXT_PRIMARY,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 110,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "lines.linewidth": 2,
        },
    )


def hex_to_rgba(hex_color: str, alpha: float) -> str:
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return f"rgba({r},{g},{b},{alpha})"
