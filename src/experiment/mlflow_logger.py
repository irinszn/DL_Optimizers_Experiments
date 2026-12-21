import json
import logging
import math
import os
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any, Self

import mlflow
import pyarrow.parquet as pq
from mlflow.tracking import MlflowClient

from src.config import Experiment, ModelConfig, OptimizerConfig
from src.experiment.journal import training_run_name
from src.experiment.metrics import panel_means
from src.experiment.selection import score_prefix
from src.experiment.store import StageIndex, StageResults, read_json, save_json
from src.experiment.tracking import MLflowQueue
from src.training.single_run import SingleRunResult
from src.types import EpochRow, Evaluation, FitResult, FitSpec, Row, Snapshot
from src.utils import checksum, digest, parse_scenario

logger = logging.getLogger(__name__)


def log_parent_run_params(model_config: ModelConfig, opt_config: OptimizerConfig, num_runs: int) -> None:
    """Logs hyperparameters to the current parent MLflow run."""
    mlflow.log_params(model_config.params)
    mlflow.log_params(opt_config.params)
    mlflow.log_param("optimizer_name", opt_config.name)
    mlflow.log_param("num_runs", num_runs)


def log_epoch_metrics(result: SingleRunResult) -> None:
    """Logs per-epoch loss and validation metrics to the current child MLflow run."""
    for epoch, loss in enumerate(result.epoch_losses):
        mlflow.log_metric("epoch_loss", loss, step=epoch)
    for epoch, metrics in enumerate(result.val_metrics_history):
        for name, value in metrics.items():
            mlflow.log_metric(f"val_{name}", value, step=epoch)
    if result.stopped_epoch > 0:
        mlflow.log_metric("stopped_epoch", result.stopped_epoch)


def log_child_run_summary(result: SingleRunResult, test_metrics: dict[str, float]) -> None:
    """Logs post-training summary metrics to the current child MLflow run."""
    if result.convergence_time is not None:
        mlflow.log_metric("convergence_time", result.convergence_time)
    mlflow.log_metric("best_epoch", result.best_epoch)
    mlflow.log_metric("best_val_accuracy", result.best_val_accuracy)
    mlflow.log_metrics({f"test_{k}": v for k, v in test_metrics.items()})


def log_aggregated_to_parent_run(aggregated_metrics: dict[str, Any]) -> None:
    """Logs aggregated metrics to the current parent MLflow run."""
    mlflow.log_metric("converged_runs", aggregated_metrics.get("converged_runs", 0))
    mean_time = aggregated_metrics.get("mean_time_s")
    if mean_time is not None:
        mlflow.log_metric("mean_convergence_time", mean_time)
        mlflow.log_metric("std_convergence_time", aggregated_metrics.get("time_std_s", 0))

    for name, data in aggregated_metrics.get("test_metrics", {}).items():
        mlflow.log_metric(f"test_{name}_mean", data["mean"])
        mlflow.log_metric(f"test_{name}_std", data["std"])
        mlflow.log_metric(f"test_{name}_ci95_lower", data["ci_95_lower"])
        mlflow.log_metric(f"test_{name}_ci95_upper", data["ci_95_upper"])

    for name, data in aggregated_metrics.get("validation_metrics", {}).items():
        mlflow.log_metric(f"val_{name}_mean", data["mean"])
        mlflow.log_metric(f"val_{name}_std", data["std"])


def find_best_model_uri(experiment_name: str, optimizer_name: str, scenario_name: str) -> str | None:
    """
    Finds the URI of the best model by searching through the run history.

    Can work with:
    1. save_mode='best' (searches for the model in the Parent Run using the best_run_val_accuracy metric).
    2. save_mode='all' (searches for the best Child Run).
    3. Situations where the last run crashed or produced a poor result
       (the function will automatically search previous runs).
    """
    logger.info("Searching for best model for '%s_%s'...", optimizer_name, scenario_name)

    client = MlflowClient()
    experiment = client.get_experiment_by_name(experiment_name)

    if experiment is None:
        logger.warning("Experiment '%s' not found.", experiment_name)
        return None

    parent_run_name = f"{optimizer_name}_{scenario_name}"
    runs = client.search_runs(
        experiment_ids=[experiment.experiment_id],
        filter_string=f"tags.mlflow.runName = '{parent_run_name}'",
        order_by=["attribute.start_time DESC"],
    )

    if not runs:
        logger.warning("No runs found with name '%s'.", parent_run_name)
        return None

    logger.info("Found %d historical runs. Checking for valid artifacts...", len(runs))

    for run in runs:
        run_id = run.info.run_id
        metrics = run.data.metrics

        if "best_run_val_accuracy" in metrics:
            acc = metrics["best_run_val_accuracy"]
            logger.info("Found valid Parent Run (ID: %s) with save_mode='best'. Val Acc: %.2f%%", run_id, acc)
            return f"runs:/{run_id}/best_model_across_runs"

        child_runs = client.search_runs(
            experiment_ids=[experiment.experiment_id],
            filter_string=f"tags.mlflow.parentRunId = '{run_id}'",
            order_by=["metrics.best_val_accuracy DESC"],
            max_results=1,
        )

        if child_runs:
            best_child = child_runs[0]
            child_acc = best_child.data.metrics.get("best_val_accuracy", 0)
            if child_acc > 0:
                logger.info(
                    "Found valid Child Run (ID: %s) in Parent (%s). Val Acc: %.2f%%",
                    best_child.info.run_id,
                    run_id,
                    child_acc,
                )
                return f"runs:/{best_child.info.run_id}/best_epoch_model"

    logger.warning("Could not find any valid model for '%s'.", parent_run_name)
    return None


def print_aggregated_summary(aggregated_metrics: dict[str, Any], run_name: str) -> None:
    """Logs a formatted aggregation summary."""
    logger.info("--- Aggregation and logging for '%s' ---", run_name)
    if not aggregated_metrics:
        return

    mean_time = aggregated_metrics.get("mean_time_s")
    std_time = aggregated_metrics.get("time_std_s", 0)
    converged = aggregated_metrics.get("converged_runs", 0)
    total = aggregated_metrics.get("runs_count", 0)
    val = aggregated_metrics.get("validation_metrics", {})
    test = aggregated_metrics.get("test_metrics", {})

    logger.info(
        "  Val Accuracy:  %.2f ± %.2f",
        val.get("accuracy", {}).get("mean", 0),
        val.get("accuracy", {}).get("std", 0),
    )
    logger.info(
        "  Val F1-score:  %.2f ± %.2f",
        val.get("f1_score", {}).get("mean", 0),
        val.get("f1_score", {}).get("std", 0),
    )
    if mean_time is not None:
        logger.info("  Conv. Time, s: %.2f ± %.2f (%d/%d runs converged)", mean_time, std_time, converged, total)
    else:
        logger.info("  Conv. Time, s: N/A (0/%d runs reached target loss)", total)
    logger.info(
        "  Test Accuracy: %.2f ± %.2f",
        test.get("accuracy", {}).get("mean", 0),
        test.get("accuracy", {}).get("std", 0),
    )
    logger.info(
        "  Test F1-score: %.2f ± %.2f",
        test.get("f1_score", {}).get("mean", 0),
        test.get("f1_score", {}).get("std", 0),
    )


def publish(output: Path, series: str, tables: dict[str, list[dict[str, Any]]]) -> None:
    receipt = output / "tracking.json"
    manifest = output / "manifest.json"
    version = checksum(manifest)
    metadata = read_json(manifest)
    plan, analysis = metadata["plan_id"], metadata.get("analysis_id")
    uri = os.getenv("MLFLOW_TRACKING_URI")
    target = digest([series, uri])
    state = read_json(receipt) if receipt.exists() else {}
    if state.get("target") != target:
        state = {"target": target, "runs": {}}
    if state.get("published") == version:
        return
    state.update(status="tracking_pending", plan_id=plan, manifest_hash=version)
    save_json(receipt, state)
    try:
        if not uri:
            raise ValueError("MLFLOW_TRACKING_URI")

        client = mlflow.MlflowClient(tracking_uri=uri)
        exp = client.get_experiment_by_name(series)
        experiment_id = exp.experiment_id if exp else client.create_experiment(series)
        parent = None
        for row in [None, *tables["optimizer_summary"]]:
            label = f"{row['phase']}/{row['optimizer']}" if row else "series"
            key = digest([plan, analysis, label] if analysis else [plan, label])
            runs = client.search_runs([experiment_id], filter_string=f"tags.selection_key = '{key}'", max_results=1)
            tags = {"selection_key": key, "plan_id": plan}
            if analysis:
                tags["analysis_id"] = analysis
            if parent:
                tags["mlflow.parentRunId"] = parent
            run = runs[0] if runs else client.create_run(experiment_id, run_name=label, tags=tags)
            rid = run.info.run_id
            state["runs"][label] = rid
            save_json(receipt, state)
            if row is None:
                parent = rid
            if run.data.tags.get("manifest_hash") == version:
                continue
            if row:
                for name, value in row.items():
                    if isinstance(value, (int, float)) and run.data.metrics.get(name) != value:
                        client.log_metric(rid, name, value)
            else:
                for name in (
                    "manifest.json",
                    "stage_summary.csv",
                    "optimizer_summary.csv",
                    "failures.csv",
                    "coverage.csv",
                ):
                    path = output / name
                    if path.exists():
                        client.log_artifact(rid, str(path))
            client.set_tag(rid, "manifest_uri", manifest.resolve().as_uri())
            client.set_terminated(rid)
            client.set_tag(rid, "manifest_hash", version)
        state.update(status="published", published=version)
        state.pop("error", None)
    except Exception as exc:
        # A server error may contain a tracking URI with credentials.
        state["error"] = type(exc).__name__ if uri else "MLFLOW_TRACKING_URI missing"
        logger.warning("MLflow tracking_pending (%s), retry report --publish. Receipt %s", state["error"], receipt)
    save_json(receipt, state)


def _numbers(row: Row, prefix: str = "") -> dict[str, float]:
    return {prefix + k: float(v) for k, v in row.items() if isinstance(v, (int, float)) and math.isfinite(v)}


class Tracking:
    """Live training events and report references share the physical attempt identity."""

    def __init__(
        self, root: Path, series: str, plan_id: str, *, smoke: bool = False, experiment: Experiment | None = None
    ):
        self.experiment = experiment
        self.queue = MLflowQueue(root, series, smoke=smoke)
        self.plan_id = plan_id
        self.panel: list[Row] = []
        self.gradient: list[Row] = []
        self.last_rates: tuple[str, int, str] | None = None

    def __enter__(self) -> Self:
        queue = self.queue
        queue.put("series", "start", name=queue.series, tags={"series": queue.series})
        # The series writer lock excludes concurrent training. An unfinished temporary
        # directory therefore belongs to an interrupted attempt, never the resumed one.
        for partial in (queue.root / "fits").glob("*/*.partial"):
            owner = f"{partial.parent.name}/{partial.stem}"
            if queue.known(owner, "start"):
                queue.put(owner, "finish", status="KILLED", tags={"status": "interrupted"})
        queue.thread.start()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.queue.close()

    def start(self, spec: FitSpec, attempt_id: str) -> None:
        owner = f"{spec.fit_id}/{attempt_id}"
        candidate = spec.candidate
        tags = dict(
            train_id=spec.fit_id,
            attempt_id=attempt_id,
            plan_id=self.plan_id,
            phase=spec.phase,
            candidate_id=candidate.candidate_id,
            result_path=f"fits/{owner}",
            **asdict(spec.triple),
        )
        versions = spec.execution.get("versions", {})
        noise, intensity = parse_scenario(spec.train_scenario)
        params = dict(
            noise=noise,
            intensity=intensity,
            scheduler=spec.recipe.get("scheduler", "constant"),
            python=versions.get("python", "unknown"),
            **{f"version/{k}": v for k, v in versions.get("packages", {}).items()},
            **asdict(spec.triple),
            phase=spec.phase,
            seed=spec.seed,
            sampler_seed=candidate.sampler_seed,
            list_id=candidate.list_id,
            draw_index=candidate.draw_index,
            train_scenario=spec.train_scenario,
            split_id=spec.split_id,
            train_data_id=spec.train_data_id,
            epochs=spec.epochs,
            batch_size=spec.batch_size,
            params_hash=candidate.params_hash,
            implementation=candidate.implementation,
            implementation_version=candidate.version,
            versions_hash=digest(spec.execution.get("versions", {})),
            groups=candidate.groups_json,
            fixed=candidate.fixed_json,
            **json.loads(candidate.sampled_json),
        )
        for field in ("device", "precision", "workers", "pin_memory", "measurement_schema"):
            if field in spec.execution:
                params[field] = spec.execution[field]
        self.queue.put(
            owner,
            "start",
            name=training_run_name(spec, self.experiment),
            tags=tags,
            params=params,
        )

    def write(self, spec: FitSpec, attempt_id: str, table: str, rows: list[Row]) -> None:
        # Replayed Parquet blocks can split a probe across multiple writes. Keep
        # only the compact global rows from this attempt until its next epoch.
        if table == "batches":
            owner = f"{spec.fit_id}/{attempt_id}"
            for row in rows:
                if not row.get("lr_json") or row["status"] != "completed":
                    continue
                key = (owner, row["epoch"], row["lr_json"])
                if self.last_rates and self.last_rates[:2] == key[:2] and self.last_rates != key:
                    rates = {f"lr_change/{k}": v for k, v in json.loads(key[2]).items()}
                    self.queue.put(owner, f"rates/{row['step']}", step=row["step"], metrics=rates, notify=False)
                self.last_rates = key
        elif table == "paired_validation":
            self.panel.extend(rows)
            self._flush_probes(f"{spec.fit_id}/{attempt_id}")
        elif table == "probes":
            self.gradient.extend(row for row in rows if row["scope"] == "global")
        elif table == "epochs":
            owner = f"{spec.fit_id}/{attempt_id}"
            self._flush_probes(owner)
            for row in rows:
                step = row["epoch"]
                metrics = _numbers(row)
                metrics.pop("epoch")
                rates = json.loads(row.get("lr_json") or "{}")
                metrics.update({f"lr/{name}": rate for name, rate in rates.items()})
                self.queue.put(owner, f"epochs/{step}", step=step, metrics=metrics, notify=step == 1 or step % 5 == 0)

    def _flush_probes(self, owner: str) -> None:
        points: dict[int, Row] = defaultdict(dict)
        for (epoch, scenario), (accuracy, drop, n) in panel_means(self.panel).items():
            points[epoch].update(_numbers(dict(accuracy_pct=accuracy, drop_pp=drop, pairs=n), f"panel/{scenario}/"))
        samples: dict[tuple[int, str], list[float]] = defaultdict(list)
        for row in self.gradient:
            for field in ("cosine", "distance"):
                if row[field] is not None:
                    samples[row["epoch"], f"panel/{row['probe_noise_id']}/{field}"].append(row[field])
        for (epoch, key), sample in samples.items():
            points[epoch][key] = mean(sample)
        for step, metrics in points.items():
            self.queue.put(owner, f"probes/{step}", step=step, metrics=metrics, notify=False)
        self.gradient.clear()
        self.panel.clear()

    def fail(self, spec: FitSpec, attempt_id: str, exc: BaseException) -> None:
        self._flush_probes(f"{spec.fit_id}/{attempt_id}")
        interrupted = isinstance(exc, KeyboardInterrupt)
        # Do not place an arbitrary exception message (paths, credentials) on the server.
        self.queue.put(
            f"{spec.fit_id}/{attempt_id}",
            "finish",
            status="KILLED" if interrupted else "FAILED",
            tags={"status": "interrupted" if interrupted else "failed", "reason": type(exc).__name__},
        )

    def finish(self, spec: FitSpec, result: FitResult, epochs: list[EpochRow], shots: list[Snapshot]) -> None:
        owner = f"{spec.fit_id}/{result.attempt_id}"
        if self.queue.known(owner, "finish"):
            return
        if not self.queue.known(owner, "start"):
            # Existing accepted results, e.g. when connecting a new tracking destination.
            self.start(spec, result.attempt_id)
            self.write(spec, result.attempt_id, "epochs", [asdict(e) for e in epochs])
            for table in ("batches", "probes", "paired_validation"):
                path = self.queue.root / "fits" / owner / f"{table}.parquet"
                if path.exists():
                    for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
                        self.write(spec, result.attempt_id, table, batch.to_pylist())
        self._flush_probes(owner)
        # Epoch and run totals share names such as train_s. Keep their histories separate.
        summary = {
            (name if name.endswith("_bytes") else f"total_{name}"): value
            for name, value in _numbers(result.timings).items()
        }
        summary.update(completed_epochs=len(epochs), epoch_coverage=len(epochs) / spec.epochs)
        best = score_prefix(epochs, len(epochs))
        if best:
            summary.update(best_val_accuracy_pct=best[0], best_epoch=best[1])
        tags = {"status": result.status, "reason": result.reason or ""}
        if result.failed_epoch is not None:
            tags["failed_epoch"] = str(result.failed_epoch)
            tags["failed_operation"] = result.artifact_refs.get("failed_operation") or "unknown"
        if "source_attempt_id" in result.artifact_refs:
            tags["source_attempt_id"] = result.artifact_refs["source_attempt_id"]
            tags["source_train_id"] = result.artifact_refs["source_fit_id"]
        for shot in shots:
            tags[f"checkpoint/{shot.best_epoch}"] = shot.checkpoint_id
        self.queue.put(
            owner,
            "finish",
            metrics=summary,
            tags=tags,
            status="FINISHED" if result.status == "completed" else "FAILED",
        )

    def evaluation(self, shot: Snapshot, attempt_id: str, test: Evaluation) -> None:
        """One queue event per physical test, also when replaying an accepted evaluation."""
        if self.queue.has_evaluation(test.evaluation_id):
            return
        owner = f"{shot.fit_id}/{attempt_id}"
        key = f"test/{test.test_scenario}/{test.test_set_id[:12]}"
        values = _numbers(asdict(test), key + "/")
        if test.loss_sum is not None and test.n:
            values[key + "/loss"] = test.loss_sum / test.n
        tags = {f"{key}/{shot.best_epoch}/status": test.status, f"{key}/{shot.best_epoch}/id": test.evaluation_id}
        if test.reason:
            tags[f"{key}/{shot.best_epoch}/reason"] = test.reason
        self.queue.put(owner, "test/" + test.evaluation_id, step=shot.best_epoch, metrics=values, tags=tags)

    def stage(self, index: StageIndex, records: StageResults) -> None:
        phase = index.completed[-1]
        self.queue.put(
            "series",
            f"stage/{self.plan_id}/{phase}/{digest(index)}",
            tags={
                "latest_plan_id": self.plan_id,
                "stage": phase,
                "index_sha256": digest(index),
                "training_runs": str(len(records.results)),
                "evaluations": str(len(records.tests)),
            },
            status="FINISHED" if phase == "evaluate" else None,
        )
