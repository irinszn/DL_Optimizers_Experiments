"""Loading experiment results from MLflow SQLite DB and CSV exports into tidy DataFrames."""

import logging
import sqlite3
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

OPTIMIZERS = ["SGD", "Adam", "LAMB"]
SCENARIOS = [
    "no_noise",
    "gaussian_0.04",
    "gaussian_0.08",
    "gaussian_0.10",
    "salt_pepper_0.01",
    "salt_pepper_0.03",
    "salt_pepper_0.07",
]
NOISE_TYPES = {"gaussian": "Gaussian noise", "salt_pepper": "Salt & Pepper noise"}
NOISE_PARAM = {"gaussian": "σ", "salt_pepper": "p"}


@dataclass
class ExperimentData:
    runs: pd.DataFrame
    curves: pd.DataFrame
    robustness: pd.DataFrame
    hyperparams: pd.DataFrame


def parse_scenario(scenario: str) -> tuple[str, float]:
    """Splits 'gaussian_0.08' into ('gaussian', 0.08); 'no_noise' -> ('none', 0.0)."""
    if scenario == "no_noise":
        return "none", 0.0
    noise_type, level = scenario.rsplit("_", 1)
    return noise_type, float(level)


def _add_scenario_columns(df: pd.DataFrame, scenario_col: str = "scenario") -> pd.DataFrame:
    parsed = df[scenario_col].map(parse_scenario)
    df["noise_type"] = parsed.str[0]
    df["noise_level"] = parsed.str[1]
    df["optimizer"] = pd.Categorical(df["optimizer"], categories=OPTIMIZERS, ordered=True)
    df[scenario_col] = pd.Categorical(df[scenario_col], categories=SCENARIOS, ordered=True)
    return df


def _load_child_runs(conn: sqlite3.Connection) -> pd.DataFrame:
    """Child (per-seed) runs whose parent run finished successfully."""
    query = """
        SELECT c.run_uuid, c.name, p.name AS experiment, seed.value AS seed
        FROM runs c
        JOIN tags t ON t.run_uuid = c.run_uuid AND t.key = 'mlflow.parentRunId'
        JOIN runs p ON p.run_uuid = t.value
        LEFT JOIN params seed ON seed.run_uuid = c.run_uuid AND seed.key = 'random_state'
        WHERE c.status = 'FINISHED' AND p.status = 'FINISHED'
    """
    runs = pd.read_sql(query, conn)
    runs["optimizer"] = runs["experiment"].str.split("_").str[0]
    runs["scenario"] = runs["experiment"].str.split("_", n=1).str[1]
    runs["seed_idx"] = runs["name"].str.extract(r"_run_(\d+)$").astype(int)

    latest = pd.read_sql("SELECT run_uuid, key, value FROM latest_metrics", conn)
    latest = latest.pivot(index="run_uuid", columns="key", values="value")
    runs = runs.join(latest, on="run_uuid")
    return _add_scenario_columns(runs)


def _load_curves(conn: sqlite3.Connection, runs: pd.DataFrame) -> pd.DataFrame:
    """Per-epoch metrics in long format; epoch is 1-based."""
    keys = ("epoch_loss", "val_accuracy", "val_f1_score")
    query = f"SELECT run_uuid, key, step, value FROM metrics WHERE key IN {keys}"
    curves = pd.read_sql(query, conn)
    curves = curves.pivot_table(index=["run_uuid", "step"], columns="key", values="value").reset_index()
    curves["epoch"] = curves["step"] + 1
    meta = runs[["run_uuid", "optimizer", "scenario", "noise_type", "noise_level", "seed_idx"]]
    return curves.merge(meta, on="run_uuid", how="inner").drop(columns="step")


def _load_hyperparams(conn: sqlite3.Connection) -> pd.DataFrame:
    """Tuned hyperparameters stored on parent runs."""
    query = """
        SELECT p.name AS experiment, pr.key, pr.value
        FROM runs p JOIN params pr ON pr.run_uuid = p.run_uuid
        WHERE p.status = 'FINISHED' AND pr.key LIKE 'tuned_%'
          AND NOT EXISTS (SELECT 1 FROM tags t WHERE t.run_uuid = p.run_uuid AND t.key = 'mlflow.parentRunId')
    """
    hp = pd.read_sql(query, conn).pivot(index="experiment", columns="key", values="value").reset_index()
    hp.columns = [c.removeprefix("tuned_") for c in hp.columns]
    for col in ("lr", "weight_decay", "momentum", "betas_0", "betas_1"):
        if col in hp:
            hp[col] = pd.to_numeric(hp[col], errors="coerce")
    hp["optimizer"] = hp["experiment"].str.split("_").str[0]
    hp["scenario"] = hp["experiment"].str.split("_", n=1).str[1]
    return _add_scenario_columns(hp)


def _load_robustness(csv_path: Path) -> pd.DataFrame:
    rob = pd.read_csv(csv_path).rename(columns={"test_scenario": "scenario"})
    return _add_scenario_columns(rob)


def _add_epochs_to_target(runs: pd.DataFrame, curves: pd.DataFrame, target_loss: float) -> pd.DataFrame:
    """First epoch (1-based) where train loss <= target; NaN if never reached."""
    reached = curves[curves["epoch_loss"] <= target_loss].groupby("run_uuid")["epoch"].min()
    runs["epochs_to_target"] = runs["run_uuid"].map(reached)
    runs["sec_per_epoch"] = runs["convergence_time"] / runs["epochs_to_target"]
    return runs


def load_experiment(results_dir: Path, target_loss: float = 0.4) -> ExperimentData:
    """Loads all results of one experiment directory (mlflow.db + robustness CSV)."""
    with sqlite3.connect(results_dir / "mlflow.db") as conn:
        runs = _load_child_runs(conn)
        curves = _load_curves(conn, runs)
        hyperparams = _load_hyperparams(conn)
    runs = _add_epochs_to_target(runs, curves, target_loss)
    robustness = _load_robustness(results_dir / "comparative_robustness_evaluation.csv")

    counts = runs.groupby(["optimizer", "scenario"], observed=True).size()
    logger.info("Loaded %d child runs, seeds per experiment: %s", len(runs), sorted(counts.unique()))
    return ExperimentData(runs=runs, curves=curves, robustness=robustness, hyperparams=hyperparams)
