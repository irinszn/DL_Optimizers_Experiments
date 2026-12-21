"""Statistical comparison of optimizers: paired tests, Friedman ranks, robustness summaries."""

import itertools

import numpy as np
import pandas as pd
from scipy import stats

from .data import OPTIMIZERS, SCENARIOS


def holm_correction(p_values: list[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    order = np.argsort(p_values)
    m = len(p_values)
    adjusted = np.empty(m)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, min(1.0, p_values[idx] * (m - rank)))
        adjusted[idx] = running_max
    return adjusted.tolist()


def summary_table(runs: pd.DataFrame, metric: str = "test_accuracy") -> pd.DataFrame:
    """Mean, std and t-based CI95 per (optimizer, scenario)."""
    grouped = runs.groupby(["scenario", "optimizer"], observed=True)[metric]
    table = grouped.agg(mean="mean", std="std", n="count").reset_index()
    half_width = stats.t.ppf(0.975, table["n"] - 1) * table["std"] / np.sqrt(table["n"])
    table["ci_low"] = table["mean"] - half_width
    table["ci_high"] = table["mean"] + half_width
    return table


def pairwise_tests(runs: pd.DataFrame, metric: str = "test_accuracy") -> pd.DataFrame:
    """Paired t-test between optimizers within each scenario (seeds are shared), Holm-corrected."""
    rows = []
    for scenario in SCENARIOS:
        wide = runs[runs["scenario"] == scenario].pivot(index="seed", columns="optimizer", values=metric)
        anova_p = stats.f_oneway(*[wide[o].dropna() for o in OPTIMIZERS]).pvalue
        pairs = list(itertools.combinations(OPTIMIZERS, 2))
        p_values = [stats.ttest_rel(wide[a], wide[b]).pvalue for a, b in pairs]
        for (a, b), p, p_adj in zip(pairs, p_values, holm_correction(p_values)):
            diff = wide[a] - wide[b]
            rows.append(
                {
                    "scenario": scenario,
                    "pair": f"{a} − {b}",
                    "mean_diff": diff.mean(),
                    "cohens_dz": diff.mean() / diff.std(ddof=1),
                    "p_value": p,
                    "p_holm": p_adj,
                    "anova_p": anova_p,
                }
            )
    return pd.DataFrame(rows)


def friedman_ranks(runs: pd.DataFrame, metric: str = "test_accuracy") -> tuple[pd.Series, float]:
    """Mean rank of each optimizer over scenarios (1 = best) and Friedman test p-value."""
    means = runs.groupby(["scenario", "optimizer"], observed=True)[metric].mean().unstack()[OPTIMIZERS]
    ranks = means.rank(axis=1, ascending=False).mean()
    p_value = stats.friedmanchisquare(*[means[o] for o in OPTIMIZERS]).pvalue
    return ranks, p_value


def robustness_table(runs: pd.DataFrame, robustness: pd.DataFrame) -> pd.DataFrame:
    """Clean-trained model accuracy vs model trained on the same noise, plus retention w.r.t. clean test."""
    matched = runs.groupby(["scenario", "optimizer"], observed=True)["test_accuracy"].mean().rename("matched")
    rob = robustness.set_index(["scenario", "optimizer"])[["accuracy", "precision"]]
    rob = rob.rename(columns={"accuracy": "clean_trained"})
    table = pd.concat([matched, rob], axis=1).reset_index()
    clean = table[table["scenario"] == "no_noise"].set_index("optimizer")["clean_trained"]
    table["retention_pct"] = 100 * table["clean_trained"] / table["optimizer"].map(clean).astype(float)
    table["gap"] = table["matched"] - table["clean_trained"]
    return table


def convergence_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Epochs and seconds to target loss, and share of converged seeds."""
    grouped = runs.groupby(["scenario", "optimizer"], observed=True)
    return grouped.agg(
        epochs_mean=("epochs_to_target", "mean"),
        epochs_std=("epochs_to_target", "std"),
        seconds_mean=("convergence_time", "mean"),
        seconds_std=("convergence_time", "std"),
        sec_per_epoch=("sec_per_epoch", "mean"),
        converged=("epochs_to_target", "count"),
        n=("run_uuid", "count"),
    ).reset_index()
