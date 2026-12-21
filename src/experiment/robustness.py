import logging
from collections.abc import Callable, Iterator
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import mlflow.pytorch
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.components import Dataset
from src.config import EarlySelectionConfig, automatic_device, load_config
from src.data.processing import DataSources, ScenarioData, data_for, get_dataloaders
from src.experiment.journal import training_run_name
from src.experiment.mlflow_logger import find_best_model_uri
from src.experiment.plan import plan_evaluation
from src.experiment.store import StageIndex, StageResults, evaluation, evaluation_id, write_table
from src.registry import model_from_recipe
from src.training.evaluate import NonfiniteEvaluation, evaluate_model, validate
from src.training.single_run import clock
from src.types import Evaluation, IDs, OptimizerRegistry, Row, Snapshot
from src.utils import SPLIT_RANDOM_STATE, checksum

if TYPE_CHECKING:
    from src.experiment.mlflow_logger import Tracking

logger = logging.getLogger(__name__)


def run_comparative_robustness_evaluation(config_path: str, optimizer_registry: OptimizerRegistry) -> None:
    """Evaluates and compares the robustness of the best models across all noise scenarios."""
    config = load_config(config_path)

    experiment_name = config.mlflow.experiment_name.format(
        model_name=config.model.name,
        dataset_name=config.data.dataset_name,
    )

    device = torch.device(automatic_device())
    optimizers_to_compare = list(optimizer_registry.keys())
    scenario_trained_on = config.robustness.trained_on_scenario

    logger.info("Starting comparative robustness evaluation for optimizers: %s", optimizers_to_compare)

    all_results: list[dict[str, Any]] = []

    for optimizer_name in optimizers_to_compare:
        logger.info("=" * 80)
        logger.info("PROCESSING OPTIMIZER: %s", optimizer_name)
        logger.info("=" * 80)

        model_uri = find_best_model_uri(
            experiment_name=experiment_name,
            optimizer_name=optimizer_name,
            scenario_name=scenario_trained_on,
        )

        if not model_uri:
            logger.warning("Skipping '%s': no valid champion model was found.", optimizer_name)
            continue

        logger.info("Loading model from URI: %s", model_uri)
        try:
            model = mlflow.pytorch.load_model(model_uri, map_location=device)
            model.eval()
        except Exception as e:
            logger.error("Failed to load model for '%s'. Skipping. Error: %s", optimizer_name, e)
            continue

        for scenario_name in tqdm(config.grid_search.noise_scenarios, desc=f"Evaluating {optimizer_name}"):
            try:
                _, _, test_loader = get_dataloaders(
                    preprocessed_root_path=config.data.preprocessed_root_path,
                    scenario_folder_template=config.data.scenario_folder_template,
                    scenario_name=scenario_name,
                    random_state=SPLIT_RANDOM_STATE,
                    batch_size=config.training.batch_size,
                    num_workers=config.data.num_workers,
                    pin_memory=config.data.pin_memory,
                    subset_size=config.data.debug_subset_size,
                )
                with torch.no_grad():
                    metrics = evaluate_model(model, test_loader, device)

                row = {"optimizer": optimizer_name, "test_scenario": scenario_name}
                row.update(metrics)
                all_results.append(row)
            except Exception as e:
                logger.error("Failed scenario '%s' for '%s': %s", scenario_name, optimizer_name, e)

    if not all_results:
        logger.warning("No results were collected. Cannot generate a summary table.")
        return

    results_df = pd.DataFrame(all_results)

    try:
        pivot_df = results_df.pivot_table(index="test_scenario", columns="optimizer", values="accuracy")
        desired_order = list(config.grid_search.noise_scenarios.keys())
        pivot_df = pivot_df.reindex([s for s in desired_order if s in pivot_df.index])

        logger.info("=" * 80)
        logger.info("COMPARATIVE ROBUSTNESS SUMMARY (Metric: accuracy)")
        logger.info("=" * 80)

        pd.set_option("display.width", 1000)
        pd.set_option("display.max_columns", 20)
        pd.set_option("display.precision", 2)
        logger.info("\n%s", pivot_df.to_string())
        logger.info("=" * 80)
    except Exception as e:
        logger.error("Failed to create a pivot table: %s. Displaying raw data:\n%s", e, results_df.to_string())

    results_df.to_csv("comparative_robustness_evaluation.csv", index=False, float_format="%.4f")
    logger.info("Full results saved to 'comparative_robustness_evaluation.csv'")


def evaluate_checkpoint(
    snapshot: Snapshot,
    targets: dict[str, str],
    test_provider: Callable[[str], DataLoader],
    device: str,
    *,
    num_classes: int,
    recipe: Row | None = None,
    output: Path | None = None,
    test_ids: IDs = (),
) -> Iterator[Evaluation]:
    """Loads one verified state and evaluates the requested test conditions."""
    if not targets:
        return
    path = Path(snapshot.path)
    if checksum(path) != snapshot.checksum:
        raise ValueError(f"snapshot checksum mismatch: {path}")
    model = model_from_recipe(recipe or {"num_classes": num_classes})
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"), strict=True)
    target = torch.device(device)
    model.to(target)
    for scenario, test_id in targets.items():
        begin = clock(target)
        loader = test_provider(scenario)
        eid = evaluation_id(snapshot.checkpoint_id, test_id)
        metadata: Row = dict(
            device=str(target), precision="fp32", workers=loader.num_workers, pin_memory=loader.pin_memory
        )
        records: list[Row] = []
        try:
            if output is not None:
                stats = validate(model, loader, target, num_classes, records=records, split="test")
            else:
                stats = validate(model, loader, target, num_classes)
        except NonfiniteEvaluation as error:
            yield Evaluation(
                eid,
                snapshot.checkpoint_id,
                test_id,
                scenario,
                correct=None,
                n=error.n,
                accuracy_pct=None,
                macro_f1_pct=None,
                duration_s=clock(target) - begin,
                status="diverged",
                reason=str(error),
                **metadata,
            )
            continue
        duration = clock(target) - begin
        prediction_hash = None
        if output is not None:
            if test_ids and tuple(r["object_id"] for r in records) != test_ids:
                raise ValueError("inconsistent test IDs")
            prediction_path = output / f"{eid}.predictions.parquet"
            for record in records:
                record.update(
                    evaluation_id=eid,
                    checkpoint_id=snapshot.checkpoint_id,
                    test_scenario=scenario,
                    predicted_class=max(range(num_classes), key=record["logits"].__getitem__),
                )
            write_table(prediction_path, records)
            prediction_hash = checksum(prediction_path)
        yield Evaluation(
            eid,
            snapshot.checkpoint_id,
            test_id,
            scenario,
            stats.correct,
            stats.n,
            stats.accuracy_pct,
            stats.macro_f1_pct,
            duration,
            "completed",
            stats.precision_pct,
            stats.recall_pct,
            loss_sum=stats.loss_sum,
            confusion=stats.confusion,
            prediction_hash=prediction_hash,
            **metadata,
        )


def evaluate_snapshots(
    cfg: EarlySelectionConfig,
    root: Path,
    data: DataSources,
    index: StageIndex,
    records: StageResults,
    *,
    tracking: "Tracking | None" = None,
) -> None:
    """Evaluates only missing test columns for the requested confirmation checkpoints."""

    pending: dict[Snapshot, dict[str, str]] = {}
    specs = {s.fit_id: s for s in index.specs}

    def inputs(shot: Snapshot) -> tuple[ScenarioData, Dataset, Row | None]:
        spec = specs.get(shot.fit_id)
        if spec is None:
            if isinstance(data, dict):
                raise ValueError(f"No training specification for {shot.fit_id}")
            return data, cfg.components.datasets[data.manifest.dataset], None
        name = spec.triple.dataset
        return data_for(data, name), cfg.components.datasets[name], spec.recipe

    for shot, q in plan_evaluation(index.assignments, records.shots, cfg.experiment.scenarios):
        source, ds, _ = inputs(shot)
        test_id = source.test_set_id(q)
        eid = evaluation_id(shot.checkpoint_id, test_id)
        item = evaluation(root, shot.checkpoint_id, eid)
        if item:
            if item.test_scenario != q or item.test_set_id != test_id:
                raise ValueError("Wrong evaluation scenario or test set")
            if item.status == "completed" and (item.n != ds.test_size or not item.prediction_hash):
                raise ValueError("Incomplete test")
            records.tests.append(item)
            if tracking:
                tracking.evaluation(shot, index.attempts[shot.fit_id], item)
        else:
            pending.setdefault(shot, {})[q] = test_id
    logger.info("Tests: %d ready, %d new", len(records.tests), sum(map(len, pending.values())))
    for position, (shot, targets) in enumerate(pending.items(), 1):
        source, ds, recipe = inputs(shot)
        path = root / "fits" / shot.fit_id / index.attempts[shot.fit_id] / shot.path
        spec = specs.get(shot.fit_id)
        logger.info(
            "[%d/%d] Testing %s | Best epoch: %d",
            position,
            len(pending),
            training_run_name(spec, cfg.experiment) if spec else shot.path,
            shot.best_epoch,
            extra={"details": f" | train_id={shot.fit_id} checkpoint={shot.checkpoint_id}"},
        )
        for item in evaluate_checkpoint(
            replace(shot, path=str(path)),
            targets,
            source.test,
            cfg.machine.device,
            num_classes=ds.classes,
            recipe=recipe,
            output=root / "tests" / shot.checkpoint_id,
            test_ids=getattr(source.manifest, "test_ids", ()),
        ):
            if item.status == "completed" and item.n != ds.test_size:
                raise ValueError("Incomplete test")
            evaluation(root, item.checkpoint_id, item.evaluation_id, item)
            records.tests.append(item)
            if tracking:
                tracking.evaluation(shot, index.attempts[shot.fit_id], item)
            if item.accuracy_pct is not None:
                logger.info("  Test Accuracy (%s): %.2f%%", item.test_scenario, item.accuracy_pct)
            else:
                logger.warning(
                    "Test %s checkpoint=%s scenario=%s reason=%s",
                    item.status,
                    item.checkpoint_id,
                    item.test_scenario,
                    item.reason,
                )
    logger.info("Tests: %d total, %d diverged", len(records.tests), sum(t.status == "diverged" for t in records.tests))
    records.tests.sort(key=lambda t: t.evaluation_id)
    index.tests = [(e.checkpoint_id, e.evaluation_id) for e in records.tests]
