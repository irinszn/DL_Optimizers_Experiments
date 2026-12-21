"""Builds report figures and statistical tables for one experiment results directory.

Usage:
    uv run --group analysis python -m scripts.analysis --results first_results_cifar-10
"""

import argparse
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def export_tables(data_dir: Path, out_dir: Path, target_loss: float) -> None:
    from . import stats
    from .data import load_experiment

    data = load_experiment(data_dir, target_loss)
    stats.summary_table(data.runs).to_csv(out_dir / "accuracy_summary.csv", index=False, float_format="%.3f")
    stats.pairwise_tests(data.runs).to_csv(out_dir / "pairwise_tests.csv", index=False, float_format="%.4f")
    stats.robustness_table(data.runs, data.robustness).to_csv(
        out_dir / "robustness.csv", index=False, float_format="%.2f"
    )
    stats.convergence_table(data.runs).to_csv(out_dir / "convergence.csv", index=False, float_format="%.3f")
    ranks, p_value = stats.friedman_ranks(data.runs)
    ranks.rename("mean_rank").to_frame().assign(friedman_p=p_value).to_csv(out_dir / "friedman_ranks.csv")


def analyze_series(path: Path, epsilon: float | None = None) -> Path:
    """Accept an exact export, a plan directory or a series with one indexed plan."""
    from scripts.analysis.early_selection import report
    from src.experiment.store import read_json, writer
    from src.utils import checksum

    path = path.resolve()
    root, plan_id, index = path, None, None
    if path.parent.name in ("plans", "exports"):
        root, plan_id = path.parents[1], path.name
    elif path.parents[1].name == "exports":
        root, plan_id = path.parents[2], path.parent.name
        index = path / "index.json"
        manifest = read_json(path / "manifest.json")
        if (
            manifest["plan_id"] != plan_id
            or manifest["analysis_id"] != path.name
            or checksum(index) != manifest["sha256"]["index.json"]
        ):
            raise ValueError(f"Incorrect report index {path}")
        if epsilon is None:
            epsilon = manifest["inputs"]["cosine_epsilon"]
    with writer(root):
        output = report(root, plan_id, epsilon=epsilon if epsilon is not None else 1e-12, archived_index=index)
        if index and output != path:
            current = read_json(output / "manifest.json")
            if current["inputs"]["results"] != manifest["inputs"]["results"]:
                logger.warning("Available measurements changed since %s. Retained the original report.", path)
        return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=Path("first_results_cifar-10"))
    parser.add_argument("--target-loss", type=float, default=0.4)
    parser.add_argument("--epsilon", type=float, help="Minimum gradient norm for cosine")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    for noisy_logger in ("kaleido", "choreographer", "logistro", "matplotlib"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    path = args.results.resolve()
    if (path / "plans").is_dir() or path.parent.name in ("plans", "exports") or path.parent.parent.name == "exports":
        logger.info("Output %s", analyze_series(path, args.epsilon))
        return

    from . import figures, stats
    from .data import load_experiment
    from .style import register_plotly_template, set_seaborn_theme

    fig_dir = args.results / "report" / "figures"
    table_dir = args.results / "report" / "tables"
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    register_plotly_template()
    set_seaborn_theme()
    data = load_experiment(args.results, args.target_loss)

    export_tables(args.results, table_dir, args.target_loss)
    figures.plot_accuracy_vs_noise(data, fig_dir)
    figures.plot_accuracy_gap_heatmap(data, fig_dir)
    figures.plot_per_seed(data, fig_dir)
    figures.plot_robustness(data, fig_dir)
    figures.plot_retention_heatmap(data, fig_dir)
    figures.plot_robustness_gap(data, fig_dir)
    figures.plot_convergence(data, fig_dir, args.target_loss)
    figures.plot_learning_curves_by_noise(data, fig_dir, args.target_loss)
    figures.plot_learning_curves_by_optimizer(data, fig_dir, args.target_loss)
    figures.plot_hyperparams(data, fig_dir)
    sec_per_epoch = stats.convergence_table(data.runs).groupby("optimizer", observed=True)["sec_per_epoch"].mean()
    figures.export_captions(fig_dir, args.target_loss, ", ".join(f"{o} — {v:.2f} с" for o, v in sec_per_epoch.items()))
    logger.info("Figures: %s | Tables: %s", fig_dir, table_dir)


if __name__ == "__main__":
    main()
