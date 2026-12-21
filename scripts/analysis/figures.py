"""Report figures: plotly (interactive + static export) and seaborn (static grids).

Figures follow paper conventions: a short centered title, a legend, no in-plot explanations.
Everything else goes to the figure captions (CAPTIONS), exported next to the figures.
"""

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import seaborn as sns
from plotly.subplots import make_subplots

from . import stats
from .data import NOISE_PARAM, NOISE_TYPES, OPTIMIZERS, SCENARIOS, ExperimentData, parse_scenario
from .style import (
    NOISE_LEVEL_RAMP,
    OPTIMIZER_COLORS,
    OPTIMIZER_MARKERS,
    OPTIMIZER_SYMBOLS,
    SCENARIO_LABELS,
    SEQUENTIAL_CMAP,
    TEXT_PRIMARY,
    TEXT_SECONDARY,
    hex_to_rgba,
)

logger = logging.getLogger(__name__)

NOISE_ORDER = ["gaussian", "salt_pepper"]
# Horizontal dodge per noise type so error bars of different optimizers don't overlap.
DODGE = {"gaussian": 0.0018, "salt_pepper": 0.0013}
TITLE_SIZE = 15

CAPTIONS = {
    "01_accuracy_vs_noise": (
        "Test accuracy SimpleCNN на CIFAR-10 при обучении и тестировании на данных с одинаковым уровнем шума. "
        "Точки — среднее по 5 сидам, планки погрешностей — 95% CI (t-распределение). "
        "Уровень 0 соответствует данным без шума."
    ),
    "02_accuracy_gap_heatmap": (
        "Отставание каждого оптимизатора от лучшего в сценарии, п.п. test accuracy (среднее по 5 сидам). "
        "В ячейке лучшего оптимизатора указана его accuracy, %. "
        "Значимость — парный t-test (общие сиды) с поправкой Holm: * p < 0.05, ** p < 0.01, *** p < 0.001."
    ),
    "03_per_seed_accuracy": (
        "Test accuracy отдельных запусков. Серые линии соединяют запуски с одинаковым сидом, "
        "чёрная черта — среднее по 5 сидам. Ось Y у каждой панели своя."
    ),
    "04_robustness_curves": (
        "Устойчивость к шуму: test accuracy лучшей модели, обученной на данных без шума (один сид, выбран по "
        "validation accuracy), на зашумлённых тестовых выборках. Пунктир — модель, обученная на данных с тем же "
        "уровнем шума (среднее по 5 сидам)."
    ),
    "05_robustness_retention_heatmap": (
        "Доля сохранённой точности модели, обученной на данных без шума: accuracy на зашумлённом тесте, "
        "делённая на accuracy на чистом тесте, %. В скобках — абсолютная test accuracy, %. "
        "Последний столбец — среднее по шести зашумлённым сценариям."
    ),
    "06_robustness_gap_dumbbell": (
        "Test accuracy модели, обученной на данных без шума (полые маркеры), и модели, обученной на данных с тем "
        "же шумом (закрашенные маркеры). Подпись — разница, п.п."
    ),
    "07_convergence": (
        "Скорость сходимости: число эпох (сверху) и wall-clock время (снизу) до первой эпохи с train loss ≤ {target}. "
        "Среднее ± std по 5 сидам. Adam на Gaussian σ=0.10 не достиг порога ни в одном запуске. "
        "Средняя длительность эпохи: {sec_per_epoch}."
    ),
    "08_learning_curves_gaussian": (
        "Train loss (сверху) и validation accuracy (снизу) по эпохам при разных уровнях Gaussian noise. "
        "Линия — среднее по 5 сидам, заливка — ± std. Пунктир — target loss = {target}."
    ),
    "08_learning_curves_salt_pepper": (
        "Train loss (сверху) и validation accuracy (снизу) по эпохам при разных уровнях Salt & Pepper noise. "
        "Линия — среднее по 5 сидам, заливка — ± std. Пунктир — target loss = {target}."
    ),
    "09_learning_curves_optimizers": (
        "Сравнение оптимизаторов по кривым обучения на данных без шума и при максимальном уровне каждого типа шума. "
        "Линия — среднее по 5 сидам, заливка — ± std. Пунктир — target loss = {target}."
    ),
    "10_tuned_hyperparams": (
        "Learning rate и weight decay, подобранные Optuna (30 trials) для каждой пары оптимизатор × сценарий. "
        "Логарифмическая шкала."
    ),
}


def _save_plotly(fig: go.Figure, out_dir: Path, name: str, width: int, height: int) -> None:
    fig.write_html(out_dir / f"{name}.html", include_plotlyjs="cdn")
    for ext in ("png", "pdf"):
        fig.write_image(out_dir / f"{name}.{ext}", width=width, height=height, scale=3 if ext == "png" else 1)
    logger.info("Saved %s", name)


def _save_seaborn(fig: plt.Figure, out_dir: Path, name: str) -> None:
    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{name}.{ext}")
    plt.close(fig)
    logger.info("Saved %s", name)


def _plotly_title(text: str) -> dict:
    return dict(text=text, font=dict(size=TITLE_SIZE + 2))


def _add_legend_entry(fig: go.Figure, name: str, **style: dict) -> None:
    """Legend-only trace in neutral ink, for encodings shared by all optimizers (dash, fill)."""
    fig.add_trace(go.Scatter(x=[None], y=[None], name=name, showlegend=True, hoverinfo="skip", **style))


def _with_noise_columns(df: pd.DataFrame) -> pd.DataFrame:
    parsed = df["scenario"].astype(str).map(parse_scenario)
    return df.assign(noise_type=parsed.str[0], noise_level=parsed.str[1])


def _with_clean_baseline(df: pd.DataFrame, noise_type: str) -> pd.DataFrame:
    """Rows of one noise type plus the no_noise rows as level 0."""
    return df[(df["noise_type"] == noise_type) | (df["scenario"] == "no_noise")].sort_values("noise_level")


def _noise_axis_ticks(noise_type: str) -> tuple[list[float], list[str]]:
    levels = [0.0] + sorted(float(s.rsplit("_", 1)[1]) for s in SCENARIOS if s.startswith(noise_type))
    if noise_type == "salt_pepper":
        return levels, [f"{lvl:.0%}" for lvl in levels]
    return levels, [f"{lvl:g}" for lvl in levels]


def _update_noise_xaxis(fig: go.Figure, noise_type: str, col: int, right_pad: float) -> None:
    ticks, labels = _noise_axis_ticks(noise_type)
    fig.update_xaxes(
        tickvals=ticks,
        ticktext=labels,
        title_text=f"Уровень шума, {NOISE_PARAM[noise_type]}",
        range=[-0.006, ticks[-1] + right_pad],
        row=1,
        col=col,
    )


def export_captions(out_dir: Path, target_loss: float, sec_per_epoch: str) -> None:
    lines = ["# Подписи к рисункам", ""]
    for name, caption in CAPTIONS.items():
        text = caption.format(target=target_loss, sec_per_epoch=sec_per_epoch)
        lines += [f"**Рис. {name.split('_', 1)[0]}** (`{name}`). {text}", ""]
    (out_dir / "captions.md").write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------------------------------
# 1. Accuracy vs noise level (train & test on the same scenario)
# --------------------------------------------------------------------------------------------------


def plot_accuracy_vs_noise(data: ExperimentData, out_dir: Path) -> None:
    summary = _with_noise_columns(stats.summary_table(data.runs))
    fig = make_subplots(
        rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.07, subplot_titles=[NOISE_TYPES[n] for n in NOISE_ORDER]
    )
    for col, noise_type in enumerate(NOISE_ORDER, start=1):
        subset = _with_clean_baseline(summary, noise_type)
        for i, opt in enumerate(OPTIMIZERS):
            s = subset[subset["optimizer"] == opt]
            color = OPTIMIZER_COLORS[opt]
            fig.add_trace(
                go.Scatter(
                    x=s["noise_level"] + (i - 1) * DODGE[noise_type],
                    y=s["mean"],
                    mode="lines+markers",
                    name=opt,
                    legendgroup=opt,
                    showlegend=col == 1,
                    line=dict(color=color, width=2),
                    marker=dict(symbol=OPTIMIZER_SYMBOLS[opt], size=9, color=color, line=dict(color="white", width=2)),
                    error_y=dict(
                        type="data",
                        symmetric=False,
                        array=s["ci_high"] - s["mean"],
                        arrayminus=s["mean"] - s["ci_low"],
                        color=hex_to_rgba(color, 0.6),
                        thickness=1.5,
                        width=4,
                    ),
                    customdata=np.stack([s["scenario"].map(SCENARIO_LABELS), s["ci_low"], s["ci_high"], s["std"]], -1),
                    hovertemplate=(
                        f"<b>{opt}</b> · %{{customdata[0]}}<br>"
                        "Accuracy: %{y:.2f}%<br>95% CI: [%{customdata[1]:.2f}; %{customdata[2]:.2f}]<br>"
                        "std: %{customdata[3]:.2f}<extra></extra>"
                    ),
                ),
                row=1,
                col=col,
            )
        _update_noise_xaxis(fig, noise_type, col, right_pad=0.006)
    fig.update_yaxes(title_text="Test accuracy, %", row=1, col=1)
    fig.update_layout(title=_plotly_title("Точность в зависимости от уровня шума"))
    _save_plotly(fig, out_dir, "01_accuracy_vs_noise", width=1200, height=540)


def plot_accuracy_gap_heatmap(data: ExperimentData, out_dir: Path) -> None:
    """Gap to the best optimizer in each scenario with significance stars (paired t-test, Holm)."""
    means = data.runs.groupby(["scenario", "optimizer"], observed=True)["test_accuracy"].mean().unstack()[OPTIMIZERS]
    gap = means.sub(means.max(axis=1), axis=0)
    tests = stats.pairwise_tests(data.runs)

    def stars(p: float) -> str:
        return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""

    annot = gap.copy().astype(str)
    best_cells = []
    for r, scenario in enumerate(means.index):
        best = means.loc[scenario].idxmax()
        for c, opt in enumerate(OPTIMIZERS):
            if opt == best:
                annot.loc[scenario, opt] = f"{means.loc[scenario, opt]:.2f}%"
                best_cells.append(r * len(OPTIMIZERS) + c)
                continue
            row = tests[
                (tests["scenario"] == scenario) & tests["pair"].isin([f"{best} − {opt}", f"{opt} − {best}"])
            ].iloc[0]
            annot.loc[scenario, opt] = f"−{abs(gap.loc[scenario, opt]):.2f}{stars(row['p_holm'])}"

    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    sns.heatmap(
        -gap,
        annot=annot.values,
        fmt="",
        cmap=SEQUENTIAL_CMAP,
        vmin=0,
        vmax=1.2,
        linewidths=2,
        linecolor="white",
        cbar_kws={"label": "Отставание от лучшего, п.п.", "shrink": 0.8},
        annot_kws={"fontsize": 11},
        ax=ax,
    )
    for idx in best_cells:
        ax.texts[idx].set_fontweight("bold")
    ax.set_yticklabels([SCENARIO_LABELS[s] for s in means.index], rotation=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.xaxis.tick_top()
    ax.tick_params(axis="x", length=0)
    ax.set_title("Отставание от лучшего оптимизатора", fontsize=TITLE_SIZE, pad=32)
    _save_seaborn(fig, out_dir, "02_accuracy_gap_heatmap")


def plot_per_seed(data: ExperimentData, out_dir: Path) -> None:
    """Per-seed accuracies; grey lines connect runs with the same seed (paired design)."""
    runs = data.runs
    grid = sns.FacetGrid(runs, col="scenario", col_order=SCENARIOS, col_wrap=4, sharey=False, height=3.0, aspect=0.85)
    for scenario, ax in grid.axes_dict.items():
        s = runs[runs["scenario"] == scenario]
        for _, seed_runs in s.groupby("seed"):
            seed_runs = seed_runs.sort_values("optimizer")
            ax.plot(seed_runs["optimizer"].astype(str), seed_runs["test_accuracy"], color="#c9c8c3", lw=0.8, zorder=1)
        for i, opt in enumerate(OPTIMIZERS):
            o = s[s["optimizer"] == opt]
            ax.scatter(
                [opt] * len(o),
                o["test_accuracy"],
                color=OPTIMIZER_COLORS[opt],
                marker=OPTIMIZER_MARKERS[opt],
                s=42,
                edgecolor="white",
                linewidth=1,
                zorder=3,
                label=opt,
            )
            ax.hlines(o["test_accuracy"].mean(), i - 0.25, i + 0.25, color=TEXT_PRIMARY, lw=1.6, zorder=4)
        ax.set_title(SCENARIO_LABELS[scenario])
        ax.set_xlabel("")
    grid.set_ylabels("Test accuracy, %")
    grid.figure.suptitle("Точность по отдельным сидам", fontsize=TITLE_SIZE, y=1.03)
    _save_seaborn(grid.figure, out_dir, "03_per_seed_accuracy")


# --------------------------------------------------------------------------------------------------
# 2. Robustness: clean-trained model on noisy test sets
# --------------------------------------------------------------------------------------------------


def plot_robustness(data: ExperimentData, out_dir: Path) -> None:
    table = _with_noise_columns(stats.robustness_table(data.runs, data.robustness))
    fig = make_subplots(
        rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.07, subplot_titles=[NOISE_TYPES[n] for n in NOISE_ORDER]
    )
    for col, noise_type in enumerate(NOISE_ORDER, start=1):
        subset = _with_clean_baseline(table, noise_type)
        for opt in OPTIMIZERS:
            s = subset[subset["optimizer"] == opt]
            color = OPTIMIZER_COLORS[opt]
            fig.add_trace(
                go.Scatter(
                    x=s["noise_level"],
                    y=s["clean_trained"],
                    mode="lines+markers",
                    name=opt,
                    legendgroup=opt,
                    showlegend=col == 1,
                    line=dict(color=color, width=2.5),
                    marker=dict(symbol=OPTIMIZER_SYMBOLS[opt], size=9, color=color, line=dict(color="white", width=2)),
                    customdata=np.stack([s["retention_pct"], s["gap"], s["scenario"].map(SCENARIO_LABELS)], -1),
                    hovertemplate=(
                        f"<b>{opt}</b> · %{{customdata[2]}}<br>Accuracy: %{{y:.2f}}%<br>"
                        "Сохранено: %{customdata[0]:.1f}%<br>"
                        "Отставание от обучения на шуме: %{customdata[1]:.1f} п.п.<extra></extra>"
                    ),
                ),
                row=1,
                col=col,
            )
            fig.add_trace(
                go.Scatter(
                    x=s["noise_level"],
                    y=s["matched"],
                    mode="lines",
                    showlegend=False,
                    line=dict(color=hex_to_rgba(color, 0.55), width=1.5, dash="dot"),
                    hovertemplate=f"<b>{opt}</b>, обучение на зашумлённых данных<br>%{{y:.2f}}%<extra></extra>",
                ),
                row=1,
                col=col,
            )
        _update_noise_xaxis(fig, noise_type, col, right_pad=0.004)
    _add_legend_entry(
        fig, "Обучение на зашумлённых данных", mode="lines", line=dict(color=TEXT_SECONDARY, width=1.5, dash="dot")
    )
    fig.update_yaxes(title_text="Test accuracy, %", range=[25, 82], row=1, col=1)
    fig.update_layout(title=_plotly_title("Устойчивость модели, обученной на данных без шума"))
    _save_plotly(fig, out_dir, "04_robustness_curves", width=1200, height=540)


def plot_retention_heatmap(data: ExperimentData, out_dir: Path) -> None:
    table = stats.robustness_table(data.runs, data.robustness)
    noisy = [s for s in SCENARIOS if s != "no_noise"]
    wide = table.pivot(index="optimizer", columns="scenario", values="retention_pct").loc[OPTIMIZERS, noisy]
    wide["mean"] = wide.mean(axis=1)
    acc = table.pivot(index="optimizer", columns="scenario", values="clean_trained").loc[OPTIMIZERS, noisy]
    annot = wide.map(lambda v: f"{v:.1f}%").astype(object)
    for opt in OPTIMIZERS:
        for s in noisy:
            annot.loc[opt, s] = f"{wide.loc[opt, s]:.1f}%\n({acc.loc[opt, s]:.1f})"

    fig, ax = plt.subplots(figsize=(10, 3.4))
    sns.heatmap(
        wide,
        annot=annot.values,
        fmt="",
        cmap=SEQUENTIAL_CMAP.reversed(),
        vmin=35,
        vmax=100,
        linewidths=2,
        linecolor="white",
        cbar_kws={"label": "Сохранённая точность, %"},
        annot_kws={"fontsize": 10},
        ax=ax,
    )
    ax.axvline(len(noisy), color="white", lw=6)
    ax.set_xticklabels([SCENARIO_LABELS[s].replace(" ", "\n", 1) for s in noisy] + ["Среднее"], rotation=0)
    ax.set_yticklabels(OPTIMIZERS, rotation=0)
    ax.tick_params(length=0)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_title("Сохранённая точность на зашумлённом тесте", fontsize=TITLE_SIZE, pad=12)
    _save_seaborn(fig, out_dir, "05_robustness_retention_heatmap")


def plot_robustness_gap(data: ExperimentData, out_dir: Path) -> None:
    """Dumbbell: accuracy when trained on the noise vs clean-trained, per optimizer."""
    table = stats.robustness_table(data.runs, data.robustness)
    noisy = [s for s in SCENARIOS if s != "no_noise"]
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03, subplot_titles=OPTIMIZERS)
    labels = [SCENARIO_LABELS[s] for s in noisy]
    for col, opt in enumerate(OPTIMIZERS, start=1):
        s = table[table["optimizer"] == opt].set_index("scenario").loc[noisy]
        color = OPTIMIZER_COLORS[opt]
        for label, (_, r) in zip(labels, s.iterrows()):
            fig.add_trace(
                go.Scatter(
                    x=[r["clean_trained"], r["matched"]],
                    y=[label, label],
                    mode="lines",
                    line=dict(color="#c9c8c3", width=3),
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=1,
                col=col,
            )
        fig.add_trace(
            go.Scatter(
                x=s["clean_trained"],
                y=labels,
                mode="markers",
                showlegend=False,
                marker=dict(symbol="circle", size=11, color="white", line=dict(color=color, width=2.5)),
                hovertemplate=f"<b>{opt}</b> · %{{y}}<br>Обучение без шума: %{{x:.2f}}%<extra></extra>",
            ),
            row=1,
            col=col,
        )
        fig.add_trace(
            go.Scatter(
                x=s["matched"],
                y=labels,
                mode="markers+text",
                showlegend=False,
                marker=dict(symbol="circle", size=11, color=color, line=dict(color="white", width=1.5)),
                text=[f"+{g:.1f}" for g in s["gap"]],
                textposition="middle right",
                textfont=dict(color=TEXT_SECONDARY, size=11),
                hovertemplate=f"<b>{opt}</b> · %{{y}}<br>Обучение на шуме: %{{x:.2f}}%<extra></extra>",
            ),
            row=1,
            col=col,
        )
        fig.update_xaxes(range=[25, 86], title_text="Test accuracy, %", row=1, col=col)
    fig.update_yaxes(autorange="reversed", row=1, col=1)
    _add_legend_entry(
        fig,
        "Обучение на данных без шума",
        mode="markers",
        marker=dict(size=11, color="white", line=dict(color=TEXT_SECONDARY, width=2.5)),
    )
    _add_legend_entry(fig, "Обучение на зашумлённых данных", mode="markers", marker=dict(size=11, color=TEXT_SECONDARY))
    fig.update_layout(
        title=_plotly_title("Точность при обучении на данных без шума и с шумом"),
        margin=dict(l=120),
    )
    _save_plotly(fig, out_dir, "06_robustness_gap_dumbbell", width=1300, height=520)


# --------------------------------------------------------------------------------------------------
# 3. Convergence time: epochs and seconds
# --------------------------------------------------------------------------------------------------


def plot_convergence(data: ExperimentData, out_dir: Path, target_loss: float) -> None:
    conv = stats.convergence_table(data.runs)
    labels = [SCENARIO_LABELS[s] for s in SCENARIOS]
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.1,
        subplot_titles=["Число эпох до target loss", "Время до target loss"],
    )
    for opt in OPTIMIZERS:
        c = conv[conv["optimizer"] == opt].set_index("scenario").loc[SCENARIOS]
        for row, (mean_col, std_col, unit) in enumerate(
            [("epochs_mean", "epochs_std", "эпох"), ("seconds_mean", "seconds_std", "с")], start=1
        ):
            fig.add_trace(
                go.Bar(
                    x=labels,
                    y=c[mean_col],
                    name=opt,
                    legendgroup=opt,
                    showlegend=row == 1,
                    marker=dict(color=OPTIMIZER_COLORS[opt], cornerradius=4),
                    error_y=dict(type="data", array=c[std_col], color=TEXT_SECONDARY, thickness=1.2, width=3),
                    customdata=np.stack([c["converged"], c["n"], c["sec_per_epoch"]], -1),
                    hovertemplate=(
                        f"<b>{opt}</b> · %{{x}}<br>%{{y:.1f}} {unit}<br>"
                        "Сошлось: %{customdata[0]}/%{customdata[1]}<br>"
                        "Время эпохи: %{customdata[2]:.2f} с<extra></extra>"
                    ),
                ),
                row=row,
                col=1,
            )
        for scenario, label in zip(SCENARIOS, labels):
            if c.loc[scenario, "converged"] == 0:
                for row in (1, 2):
                    fig.add_annotation(
                        x=label,
                        y=0,
                        text="не сошёлся",
                        showarrow=False,
                        textangle=-90,
                        yanchor="bottom",
                        yshift=4,
                        font=dict(size=11, color=TEXT_SECONDARY),
                        row=row,
                        col=1,
                    )
    fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, title=_plotly_title("Скорость сходимости"))
    fig.update_yaxes(title_text="Эпохи", row=1, col=1)
    fig.update_yaxes(title_text="Время, с", row=2, col=1)
    _save_plotly(fig, out_dir, "07_convergence", width=1200, height=760)


# --------------------------------------------------------------------------------------------------
# 4. Training dynamics under noise
# --------------------------------------------------------------------------------------------------


def plot_learning_curves_by_noise(data: ExperimentData, out_dir: Path, target_loss: float) -> None:
    """Rows: train loss / val accuracy; cols: optimizer; hue: noise intensity (one figure per noise type)."""
    metric_labels = {"epoch_loss": "Train loss", "val_accuracy": "Validation accuracy, %"}
    for noise_type in NOISE_ORDER:
        curves = _with_clean_baseline(data.curves, noise_type)
        long = curves.melt(
            id_vars=["epoch", "optimizer", "scenario", "noise_level", "seed_idx"],
            value_vars=list(metric_labels),
            var_name="metric",
        )
        long["metric"] = long["metric"].map(metric_labels)
        long["level"] = long["scenario"].map(SCENARIO_LABELS)
        hue_order = [SCENARIO_LABELS[s] for s in SCENARIOS if s == "no_noise" or s.startswith(noise_type)]

        grid = sns.relplot(
            data=long,
            x="epoch",
            y="value",
            hue="level",
            hue_order=hue_order,
            palette=NOISE_LEVEL_RAMP,
            row="metric",
            col="optimizer",
            col_order=OPTIMIZERS,
            kind="line",
            errorbar="sd",
            height=3.2,
            aspect=1.25,
            facet_kws={"sharey": "row", "margin_titles": True},
            err_kws={"alpha": 0.15},
        )
        grid.set_titles(row_template="", col_template="{col_name}")
        grid.set_axis_labels("Эпоха", "")
        for (row_name, _), ax in grid.axes_dict.items():
            if row_name == metric_labels["epoch_loss"]:
                ax.axhline(target_loss, color=TEXT_SECONDARY, lw=1, ls="--", zorder=0)
                ax.set_ylim(0, 1.6)
            else:
                ax.set_ylim(55, 80)
        for row_name, ax in zip(metric_labels.values(), grid.axes[:, 0]):
            ax.set_ylabel(row_name)
        sns.move_legend(grid, "upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(hue_order), title=None, frameon=False)
        # Center the title over the panels, not the whole canvas (which includes the right margin).
        center = (grid.axes[0, 0].get_position().x0 + grid.axes[0, -1].get_position().x1) / 2
        grid.figure.suptitle(f"Динамика обучения: {NOISE_TYPES[noise_type]}", fontsize=TITLE_SIZE, x=center, y=1.03)
        _save_seaborn(grid.figure, out_dir, f"08_learning_curves_{noise_type}")


def plot_learning_curves_by_optimizer(data: ExperimentData, out_dir: Path, target_loss: float) -> None:
    """Optimizers side by side on clean data and on the strongest noise of each type."""
    scenarios = ["no_noise", "gaussian_0.10", "salt_pepper_0.07"]
    metrics = [("epoch_loss", "Train loss"), ("val_accuracy", "Validation accuracy, %")]
    fig = make_subplots(
        rows=2,
        cols=3,
        shared_xaxes=True,
        shared_yaxes="rows",
        horizontal_spacing=0.03,
        vertical_spacing=0.08,
        subplot_titles=[SCENARIO_LABELS[s] for s in scenarios],
    )
    agg = (
        data.curves.groupby(["scenario", "optimizer", "epoch"], observed=True)[["epoch_loss", "val_accuracy"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    for col, scenario in enumerate(scenarios, start=1):
        for row, (metric, _) in enumerate(metrics, start=1):
            for opt in OPTIMIZERS:
                s = agg[(agg["scenario"] == scenario) & (agg["optimizer"] == opt)]
                mean, std = s[(metric, "mean")], s[(metric, "std")]
                color = OPTIMIZER_COLORS[opt]
                fig.add_trace(
                    go.Scatter(
                        x=np.concatenate([s["epoch"], s["epoch"][::-1]]),
                        y=np.concatenate([mean + std, (mean - std)[::-1]]),
                        fill="toself",
                        fillcolor=hex_to_rgba(color, 0.15),
                        line=dict(width=0),
                        showlegend=False,
                        hoverinfo="skip",
                        legendgroup=opt,
                    ),
                    row=row,
                    col=col,
                )
                fig.add_trace(
                    go.Scatter(
                        x=s["epoch"],
                        y=mean,
                        mode="lines",
                        name=opt,
                        legendgroup=opt,
                        showlegend=row == 1 and col == 1,
                        line=dict(color=color, width=2),
                        hovertemplate=f"<b>{opt}</b> · эпоха %{{x}}<br>%{{y:.3f}}<extra></extra>",
                    ),
                    row=row,
                    col=col,
                )
        fig.add_hline(y=target_loss, line=dict(color=TEXT_SECONDARY, width=1, dash="dash"), row=1, col=col)
    fig.update_yaxes(title_text=metrics[0][1], range=[0, 1.6], row=1, col=1)
    fig.update_yaxes(title_text=metrics[1][1], range=[55, 80], row=2, col=1)
    fig.update_xaxes(title_text="Эпоха", row=2)
    fig.update_layout(hovermode="x unified", title=_plotly_title("Кривые обучения оптимизаторов"))
    _save_plotly(fig, out_dir, "09_learning_curves_optimizers", width=1300, height=720)


def plot_hyperparams(data: ExperimentData, out_dir: Path) -> None:
    """Tuned learning rate and weight decay per scenario."""
    hp = data.hyperparams.copy()
    hp["scenario_label"] = hp["scenario"].map(SCENARIO_LABELS)
    order = [SCENARIO_LABELS[s] for s in SCENARIOS]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.4), sharex=True)
    for ax, (col, title) in zip(axes, [("lr", "Learning rate"), ("weight_decay", "Weight decay")]):
        for opt in OPTIMIZERS:
            o = hp[hp["optimizer"] == opt].set_index("scenario_label").loc[order]
            ax.plot(
                order,
                o[col],
                marker=OPTIMIZER_MARKERS[opt],
                color=OPTIMIZER_COLORS[opt],
                label=opt,
                markersize=7,
                markeredgecolor="white",
            )
        ax.set_yscale("log")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)
        for tick in ax.get_xticklabels():
            tick.set_horizontalalignment("right")
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, frameon=False)
    fig.suptitle("Подобранные гиперпараметры", fontsize=TITLE_SIZE, y=1.02)
    _save_seaborn(fig, out_dir, "10_tuned_hyperparams")
