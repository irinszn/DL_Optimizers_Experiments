import copy
import json
import logging
from dataclasses import asdict, replace
from functools import partial
from pathlib import Path
from shutil import copyfile
from time import perf_counter
from typing import TYPE_CHECKING, Any
from uuid import uuid4

import mlflow
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from mlflow.models import ModelSignature, infer_signature
from torch.utils.data import DataLoader

from src.config import (
    EarlySelectionConfig,
    ExperimentConfig,
    OptimizerConfig,
    automatic_device,
    generate_run_seeds,
    load_config,
    load_early_selection,
)
from src.data.processing import DataSources, ScenarioData, data_for, get_dataloaders, prepare_data
from src.experiment.journal import journal, percent, training_run_name
from src.experiment.metrics import calculate_aggregated_metrics, generate_summary_table, save_summary_to_csv
from src.experiment.mlflow_logger import (
    log_aggregated_to_parent_run,
    log_child_run_summary,
    log_epoch_metrics,
    log_parent_run_params,
    print_aggregated_summary,
)
from src.experiment.model_saver import save_best_overall_model, save_run_model
from src.experiment.plan import (
    ROOT,
    build_fit_spec,
    collect_versions,
    compatible_factory,
    plan_confirm,
    plan_recheck,
    plan_screen,
    prepare_candidates,
    save_plan,
)
from src.experiment.profile import build_smoke_config, profile
from src.experiment.robustness import evaluate_snapshots
from src.experiment.selection import freeze_pairs, make_shortlists, score_prefix, select
from src.experiment.store import (
    Attempt,
    StageIndex,
    StageResults,
    checked_index,
    fit_inputs,
    load_accepted_fit,
    read_json,
    save_index,
    save_json,
    writer,
)
from src.training.evaluate import evaluate_model
from src.training.single_run import train_single_run
from src.training.tuner import HyperparameterTuner
from src.types import Candidate, FitResult, FitSpec, ModelRegistry, OptimizerRegistry
from src.utils import SPLIT_RANDOM_STATE, digest, find_nearest_tuned_scenario, set_random_seed

if TYPE_CHECKING:
    from src.experiment.mlflow_logger import Tracking

logger = logging.getLogger(__name__)


class ExperimentRunner:
    """Orchestrates the full grid-search experiment across optimizers and noise scenarios."""

    def __init__(
        self,
        config_path: str,
        model_registry: ModelRegistry,
        optimizer_registry: OptimizerRegistry,
    ) -> None:
        """
        Initializes ExperimentRunner.

        Args:
            config_path: Path to the YAML configuration file.
            model_registry: Dictionary of available model classes.
            optimizer_registry: Dictionary of available optimizer classes.
        """
        self.config: ExperimentConfig = load_config(config_path)
        self.model_registry = model_registry
        self.optimizer_registry = optimizer_registry
        self.device = torch.device(automatic_device())
        self._setup_mlflow()

    def _setup_mlflow(self) -> None:
        """Sets up the MLflow experiment based on the config."""
        experiment_name = self.config.mlflow.experiment_name.format(
            model_name=self.config.model.name,
            dataset_name=self.config.data.dataset_name,
        )
        mlflow.set_experiment(experiment_name)
        logger.info("MLflow experiment set to: '%s'", experiment_name)

    def _get_model(self) -> nn.Module:
        """Creates and returns a model instance according to the config."""
        return self.model_registry[self.config.model.name](**self.config.model.params).to(self.device)

    def _get_criterion(self) -> nn.Module:
        """Creates and returns a loss function according to the config."""
        return getattr(nn, self.config.training.criterion)()

    def _get_dataloaders(self, scenario_name: str) -> tuple[DataLoader, DataLoader, DataLoader]:
        """Loads dataloaders for a given scenario."""
        return get_dataloaders(
            preprocessed_root_path=self.config.data.preprocessed_root_path,
            scenario_folder_template=self.config.data.scenario_folder_template,
            scenario_name=scenario_name,
            random_state=SPLIT_RANDOM_STATE,
            batch_size=self.config.training.batch_size,
            num_workers=self.config.data.num_workers,
            pin_memory=self.config.data.pin_memory,
            subset_size=self.config.data.debug_subset_size,
        )

    def _tune_optimizers(self) -> dict[str, dict[str, dict[str, Any]]]:
        """
        Runs Optuna tuning for each (optimizer, tune_scenario) pair.
        For non-tuned scenarios, assigns params from the nearest tuned scenario.

        Returns:
            Nested dict: tuned_params[optimizer_name][scenario_name] = optimizer params dict.
        """
        training = self.config.training
        tuner_cfg = training.tuner
        tune_scenarios = tuner_cfg.tune_scenarios
        all_scenarios = list(self.config.grid_search.noise_scenarios.keys())

        # {optimizer_name: {scenario_name: params_dict}}
        tuned_params: dict[str, dict[str, dict[str, Any]]] = {}

        for opt_config in self.config.grid_search.optimizers:
            tuned_params[opt_config.name] = {}
            criterion = self._get_criterion()

            for scenario_name in tune_scenarios:
                logger.info("=" * 60)
                logger.info("TUNING %s on scenario '%s'", opt_config.name, scenario_name)
                logger.info("=" * 60)

                train_loader, val_loader, _ = self._get_dataloaders(scenario_name)

                # Params in config but not in search_space are fixed (e.g. nesterov)
                tuned_keys = {"lr", "momentum", "weight_decay", "betas"}
                fixed_params = {k: v for k, v in opt_config.params.items() if k not in tuned_keys}

                tuner = HyperparameterTuner(
                    model_class=self.model_registry[self.config.model.name],
                    model_params=self.config.model.params,
                    optimizer_name=opt_config.name,
                    optimizer_factory=self.optimizer_registry[opt_config.name],
                    search_space=opt_config.search_space,
                    fixed_params=fixed_params,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    criterion=criterion,
                    epochs_per_trial=training.epochs,
                    early_stopping_patience=training.early_stopping_patience,
                    scheduler_config=training.scheduler,
                )

                best_params = tuner.tune(
                    n_trials=tuner_cfg.n_trials,
                    timeout=tuner_cfg.timeout,
                )
                tuned_params[opt_config.name][scenario_name] = best_params
                logger.info("Best params for %s on '%s': %s", opt_config.name, scenario_name, best_params)

            # Fill non-tuned scenarios with nearest neighbor
            for scenario_name in all_scenarios:
                if scenario_name not in tuned_params[opt_config.name]:
                    nearest = find_nearest_tuned_scenario(scenario_name, tune_scenarios)
                    tuned_params[opt_config.name][scenario_name] = tuned_params[opt_config.name][nearest]
                    logger.info(
                        "Scenario '%s' for %s: using params from nearest tuned scenario '%s'",
                        scenario_name,
                        opt_config.name,
                        nearest,
                    )

        return tuned_params

    def _run_single_experiment(
        self,
        base_run_name: str,
        opt_config: OptimizerConfig,
        opt_params: dict[str, Any],
        criterion: nn.Module,
        run_seeds: list[int],
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: DataLoader,
        signature: ModelSignature,
    ) -> dict[str, Any]:
        """Runs one (optimizer, scenario) combination across all seeds."""
        training = self.config.training
        num_runs = training.num_runs

        logger.info("Running %s (%d times)", base_run_name, num_runs)

        run_results_list = []
        best_overall_accuracy = -1.0
        best_overall_model_state = None
        best_run_index = -1

        with mlflow.start_run(run_name=base_run_name):
            log_parent_run_params(self.config.model, opt_config, num_runs)
            mlflow.log_params({f"tuned_{k}": v for k, v in opt_params.items() if not isinstance(v, tuple)})
            for k, v in opt_params.items():
                if isinstance(v, tuple):
                    for i, val in enumerate(v):
                        mlflow.log_param(f"tuned_{k}_{i}", val)

            for i, run_seed in enumerate(run_seeds):
                with mlflow.start_run(run_name=f"{base_run_name}_run_{i + 1}", nested=True):
                    mlflow.log_param("random_state", run_seed)
                    set_random_seed(int(run_seed))

                    model = self._get_model()
                    optimizer = self.optimizer_registry[opt_config.name](model.parameters(), **opt_params)

                    result = train_single_run(
                        model, optimizer, criterion, train_loader, val_loader, training, self.device
                    )

                    log_epoch_metrics(result)

                    if result.best_model_state is not None:
                        model.load_state_dict(result.best_model_state)

                    test_metrics = evaluate_model(model, test_loader, self.device)
                    log_child_run_summary(result, test_metrics)

                    if training.save_model_mode == "all":
                        save_run_model(model, result.best_val_accuracy, signature)

                    if training.save_model_mode == "best" and result.best_val_accuracy > best_overall_accuracy:
                        logger.info("New best run found (Val Acc: %.2f%%)", result.best_val_accuracy)
                        best_overall_accuracy = result.best_val_accuracy
                        best_run_index = i + 1
                        best_overall_model_state = copy.deepcopy(model.state_dict())

                run_results_list.append(
                    {
                        "metrics": test_metrics,
                        "time_metric": result.convergence_time,
                        "best_val_metrics": result.best_val_metrics,
                        "val_metrics_history": result.val_metrics_history,
                    }
                )

            if training.save_model_mode == "best" and best_overall_model_state is not None:
                best_model = self._get_model()
                best_model.load_state_dict(best_overall_model_state)
                save_best_overall_model(best_model, best_overall_accuracy, best_run_index, num_runs, signature)

            if not run_results_list:
                logger.warning("No runs were performed, aggregation is not possible.")
                return {}

            aggregated_metrics = calculate_aggregated_metrics(run_results_list)
            log_aggregated_to_parent_run(aggregated_metrics)
            print_aggregated_summary(aggregated_metrics, base_run_name)

        return aggregated_metrics

    def run(self) -> None:
        """Launches the full grid of experiments."""
        logger.info("The experiment is running on device: %s", self.device)

        training = self.config.training

        # Tuning phase
        tuned_params: dict[str, dict[str, dict[str, Any]]] | None = None
        if training.use_tuner:
            logger.info("=" * 80)
            logger.info("STARTING HYPERPARAMETER TUNING PHASE")
            logger.info("=" * 80)
            tuned_params = self._tune_optimizers()

        # Experiment phase
        criterion = self._get_criterion()
        run_seeds = generate_run_seeds(training.num_runs)
        logger.info("Generated seeds: %s", run_seeds)

        summary_data_full = []
        for scenario_name in self.config.grid_search.noise_scenarios:
            logger.info("=" * 80)
            logger.info("SCENARIO: %s", scenario_name)
            logger.info("=" * 80)

            train_loader, val_loader, test_loader = self._get_dataloaders(scenario_name)
            signature = infer_signature(next(iter(train_loader))[0][:1].cpu().numpy())

            for opt_config in self.config.grid_search.optimizers:
                if tuned_params is not None:
                    opt_params = tuned_params[opt_config.name][scenario_name]
                else:
                    opt_params = dict(opt_config.params)

                base_run_name = f"{opt_config.name}_{scenario_name}"
                run_results = self._run_single_experiment(
                    base_run_name,
                    opt_config,
                    opt_params,
                    criterion,
                    run_seeds,
                    train_loader,
                    val_loader,
                    test_loader,
                    signature,
                )
                summary_data_full.append(
                    {
                        "experiment": base_run_name,
                        "hyperparams": str(opt_params),
                        "epochs_num": training.epochs,
                        "mean_time_s": run_results.get("mean_time_s"),
                        "time_std_s": run_results.get("time_std_s", 0),
                        "converged_runs": run_results.get("converged_runs", 0),
                        "runs_count": training.num_runs,
                        "full_metrics": run_results.get("test_metrics", {}),
                    }
                )

        summary_data_console = []
        for row in summary_data_full:
            mean_time = row["mean_time_s"]
            conv_time_str = (
                f"{mean_time:.2f} ± {row['time_std_s']:.2f} ({row['converged_runs']}/{row['runs_count']})"
                if mean_time is not None
                else f"N/A (0/{row['runs_count']})"
            )
            console_row = {
                "Experiment": row["experiment"],
                "Conv. Time, s": conv_time_str,
            }
            for name, data in row["full_metrics"].items():
                console_row[f"{name.capitalize()}, %"] = f"{data.get('mean', 0):.2f} ± {data.get('std', 0):.2f}"
            summary_data_console.append(console_row)

        generate_summary_table(summary_data_console)
        save_summary_to_csv(summary_data_full)
        logger.info("All experiments completed successfully.")


def run_early_selection(
    config_path: Path,
    *,
    mode: str = "experiments",
    only: str | None = None,
    plan_id: str | None = None,
    prepare_missing: bool = False,
    publish: bool = False,
) -> Path:
    """Resolves a series once and runs the requested operation on the detected device."""
    started = perf_counter()
    if mode not in ("experiments", "smoke", "profile", "plan", "report", "check-data"):
        raise ValueError(f"Unknown operation {mode}")
    config_path = config_path.resolve()
    cfg = load_early_selection(config_path)
    machine = cfg.machine
    exp = cfg.experiment
    sources = exp.input_files(config_path).values()
    inputs = [p.read_bytes() for p in sources]
    for k in ("raw_root", "source_root", "results_root", "trusted_manifest"):
        path = getattr(machine, k)
        if path is not None:
            setattr(machine, k, str((ROOT / path).resolve()))
    if only and (mode != "experiments" or only not in exp.stages):
        raise ValueError("--only requires a stage enabled in experiment.stages")
    analysis = mode == "report" or mode == "experiments" and (exp.stages == ["analysis"] or only == "analysis")
    if prepare_missing and mode != "check-data":
        raise ValueError("--prepare-missing requires check-data")
    if (publish or plan_id) and not analysis:
        raise ValueError("--publish and --plan-id require analysis")
    root = Path(machine.results_root) / exp.series
    smoke = mode == "smoke"
    synthetic = smoke or exp.matrix.datasets == ["synthetic"]
    if synthetic or (analysis and plan_id and any(p.name == plan_id for p in (root / "synthetic" / "plans").glob("*"))):
        root = root / "synthetic"
    if analysis:
        from scripts.analysis.early_selection import report

        with writer(root):
            return report(root, plan_id, publish)

    with writer(root), journal(root, exp.series, config_path) as log:
        if smoke:
            cfg = build_smoke_config(cfg, root)
            exp = cfg.experiment
            machine = cfg.machine
        logger.info("Mode: %s | Batch size: %d", mode, exp.training.batch_size)
        logger.info(
            "Models: %s", ", ".join(f"{m} ({cfg.components.models[m].epochs} epochs)" for m in exp.matrix.models)
        )
        logger.info("Optimizers: %s", ", ".join(exp.matrix.optimizers))
        logger.info("Training scenarios: %s", ", ".join(exp.scenarios))
        logger.info(
            "Search: %d settings per optimizer | Top %d | Recheck runs: %d | Confirm runs: %d",
            exp.search.candidates_per_triple,
            exp.selection.recheck_top,
            len(exp.seeds.recheck),
            len(exp.seeds.confirm),
        )
        logger.info(
            "Early selection (%%): %s | Parameter source: %s",
            exp.selection.early_percent,
            ", ".join(exp.selection.parameter_source),
        )
        items = prepare_candidates(cfg, root, synthetic)
        env = collect_versions()
        if mode == "plan":
            folder = save_plan(cfg, config_path, root, items, env)
            logger.info(
                "%d optimizer settings, %d pair-specific candidates, %d screening runs. Recheck and confirm depend on curves.",
                len({(c.list_id, c.draw_index) for c in items}),
                len(items),
                len(items) * len(exp.scenarios),
            )
            return folder

        if mode != "check-data":
            device = machine.device
            if device == "cuda":
                if "muon_adamw" in exp.matrix.optimizers and not torch.cuda.is_bf16_supported():
                    raise RuntimeError("Muon requires bfloat16 support on the detected CUDA device")
                env.update(
                    tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32
                )
                env.update(
                    gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version()
                )
            logger.info(
                "The experiment is running on device: %s (workers=%d, pin_memory=%s)",
                f"cuda ({env['gpu']})" if device == "cuda" else device,
                machine.workers,
                machine.pin_memory,
            )
        env.update(threads=torch.get_num_threads())
        sources_by_name = {}
        for name in exp.matrix.datasets:
            local = cfg.for_dataset(name)
            logger.info(
                "Loading dataset: %s",
                name,
                extra={"details": f" | raw={local.machine.raw_root} cache={local.machine.source_root}"},
            )
            if local.machine.trusted_manifest:
                local.machine.trusted_manifest = str((ROOT / local.machine.trusted_manifest).resolve())
            sources_by_name[name] = prepare_data(
                local, root / "data", smoke or prepare_missing or mode == "experiments"
            )
            source = sources_by_name[name]
            manifest = source.manifest
            logger.info(
                "Verified %s | Classes: %d | Train: %d | Validation: %d | Panel: %d | Test: %d | Split seed: %d",
                name,
                len(manifest.class_to_idx),
                len(manifest.train_ids),
                len(manifest.val_ids),
                len(manifest.panel_ids),
                len(manifest.test_ids),
                exp.seeds.split,
                extra={"details": f" | split_id={manifest.split_id} data_id={manifest.data_id} images={source.roots}"},
            )
        data_ids = {name: source.manifest.data_id for name, source in sources_by_name.items()}
        single = len(data_ids) == 1
        data: DataSources = next(iter(sources_by_name.values())) if single else sources_by_name
        data_id = next(iter(data_ids.values())) if single else data_ids
        if mode == "check-data":
            if single:
                return root / "data" / next(iter(data_ids.values()))
            destination = root / "data" / digest(data_ids)
            save_json(destination / "datasets.json", data_ids)
            return destination
        if smoke or mode == "profile":
            tag = digest([cfg.model_dump(), items, env, data_id]) if smoke else uuid4().hex
            directory = root / "profile" / tag
            if not (directory / "complete.json").exists():
                save_json(directory / "versions.json", env)
                rows = profile(cfg, items, data, directory, smoke=smoke)
                logger.info("Profiling completed: %d measurements", len(rows))
                save_json(directory / "complete.json", dict(data_id=data_id, rows=len(rows)))
            if not smoke:
                return directory
            name = "adamw" if "adamw" in exp.matrix.optimizers else exp.matrix.optimizers[0]
            exp.matrix.optimizers = [name]
            items = [c for c in items if c.triple.optimizer == name]
        if inputs != [p.read_bytes() for p in sources]:
            raise ValueError("Configuration changed during preparation, rerun with stable YAML inputs")
        folder = save_plan(cfg, config_path, root, items, env, data_id)
        logger.info("Results: %s", root, extra={"details": f" | plan={folder.name}"})
        execution = machine.model_dump(include={"device", "precision", "workers", "pin_memory"})
        execution.update(versions=env, threads=torch.get_num_threads())
        if exp.schema_version < 3:
            return run_stages(cfg, folder, items, data, execution, only)
        from src.experiment.mlflow_logger import Tracking

        ready = perf_counter()
        invocation = folder / "invocations" / f"{log.stem}.json"
        timing: dict[str, Any] = dict(
            prepare_s=ready - started,
            status="interrupted",
            invocation_id=log.stem,
            log=log.relative_to(root).as_posix(),
            plan_id=folder.name,
            series=exp.series,
        )
        save_json(invocation, timing)
        try:
            with Tracking(root, exp.series, folder.name, smoke=smoke, experiment=exp) as tracking:
                out = run_stages(cfg, folder, items, data, execution, only, tracking=tracking)
                timing.update(queue_s=perf_counter() - ready, results=out.relative_to(root).as_posix())
            if smoke:
                verified = checked_index(out / "index.json")
                if verified.completed != ["screen", "recheck", "confirm", "evaluate"] or not verified.tests:
                    raise ValueError("Incomplete smoke measurements")
            timing.update(status="completed")
            return out
        except Exception as exc:
            timing.update(status="failed", error_type=type(exc).__name__)
            raise
        finally:
            timing.update(duration_s=perf_counter() - started)
            timing.setdefault("queue_s", perf_counter() - ready)
            save_json(invocation, timing)
            logger.info("Experiment %s %s in %.2f s", exp.series, timing["status"], timing["duration_s"])


def _restore_probes(root: Path, sink: Attempt, data: ScenarioData, schedules: set[tuple[int, ...]]) -> FitResult | None:
    """Reuse a verified trajectory when only the requested probe epochs changed."""
    from src.registry import model_from_recipe
    from src.training.diagnostics import Groups, probe_current
    from src.training.optimizers import build_optimizer

    spec = sink.spec
    points = set(spec.diagnostics["probe_epochs"])
    for previous in sorted(schedules, key=lambda p: (len(points.difference(p)), p)):
        diag = dict(spec.diagnostics, probe_epochs=list(previous))
        source = replace(spec, diagnostics=diag)
        source = replace(source, fit_id=digest(fit_inputs(source)))
        if source.fit_id == spec.fit_id:
            continue
        found = load_accepted_fit(root, source)
        if not found:
            continue
        result, epochs, shots = found
        requested = {e for e in points if e <= result.last_complete_epoch}
        extra = sorted(requested.difference(previous))
        # A best-so-far checkpoint may hold an earlier epoch than the requested horizon.
        states = {shot.best_epoch: shot.path for shot in shots}
        if not all(e in states for e in extra):
            logger.info("Missing checkpoints for epochs %s", sorted(set(extra).difference(states)))
            continue
        folder = root / "fits" / source.fit_id / result.attempt_id
        logger.info("Reusing saved training history", extra={"details": f" | source_train_id={source.fit_id}"})
        ids = dict(fit_id=spec.fit_id, attempt_id=sink.attempt_id)
        sink.write("epochs", [asdict(e) | ids for e in epochs])
        panel_tables = ("probes", "paired_validation", "panel_grams", "panel_predictions")
        for table in (
            "training_steps",
            "norm_moments",
            "batches",
            "tensors",
            "tensor_steps",
            "validation_predictions",
            *panel_tables,
        ):
            path = folder / f"{table}.parquet"
            if path.exists():
                for batch in pq.ParquetFile(path).iter_batches(
                    batch_size=65536 if table in ("probes", "paired_validation") else 512
                ):
                    sink.write(
                        table,
                        [r | ids for r in batch.to_pylist() if table not in panel_tables or r["epoch"] in requested],
                    )
        for path_name in set(states.values()):
            copyfile(folder / path_name, sink.path / path_name)
        sink.shots = [replace(s, fit_id=spec.fit_id) for s in shots]
        if extra:
            model = model_from_recipe(spec.recipe).to(spec.execution["device"])
            groups = Groups(model, build_optimizer(model, spec.candidate))
            for epoch in extra:
                model.load_state_dict(torch.load(folder / states[epoch], weights_only=True, map_location="cpu"))
                predictions: list[dict[str, Any]] = []
                grams: list[dict[str, Any]] = []
                pairs, quality = probe_current(
                    model,
                    data.panel,
                    groups,
                    predictions=predictions,
                    grams=grams,
                    panel_ids=data.manifest.panel_ids,
                    class_order_hash=digest(data.manifest.class_to_idx),
                )
                keys = dict(**ids, epoch=epoch, panel_id=diag["panel_id"], step=epochs[epoch - 1].step)
                for name, rows in (
                    ("probes", pairs),
                    ("paired_validation", quality),
                    ("panel_predictions", predictions),
                    ("panel_grams", grams),
                ):
                    sink.write(name, [keys | row for row in rows])
        # Durations describe the original training. Record the provenance of the supplemental measurements.
        refs = dict(
            result.artifact_refs,
            checkpoint_fit_id=result.artifact_refs.get("checkpoint_fit_id", source.fit_id),
            source_fit_id=result.fit_id,
            source_attempt_id=result.attempt_id,
            replayed_epochs=extra,
        )
        timings = dict(result.timings, probes=len(requested))
        sink.write("timings", [ids | timings])
        logger.info("Additional measurements at epochs %s", extra)
        return replace(result, fit_id=spec.fit_id, attempt_id=sink.attempt_id, artifact_refs=refs, timings=timings)
    return None


def _run_fits(
    root: Path,
    stage: str,
    specs: list[FitSpec],
    data: DataSources,
    index: StageIndex,
    records: StageResults,
    only: str | None,
    tracking: "Tracking | None" = None,
    previous: StageIndex | None = None,
) -> None:
    """Loads completed fits first and trains only the missing members of this stage."""
    from src.training.single_run import fit_trajectory

    ready = {}
    logger.info("Checking %d training runs", len(specs))
    for spec in specs:
        pinned = previous.attempts.get(spec.fit_id) if previous else None
        found = load_accepted_fit(root, spec, attempt_id=pinned)
        if pinned and not found:
            raise ValueError(f"Missing pinned attempt {spec.fit_id}/{pinned}. Restore the accepted result.")
        ready[spec.fit_id] = found
    missing = sum(x is None for x in ready.values())
    logger.info("Training runs: %d ready, %d new", len(specs) - missing, missing)
    if missing and only and stage != only:
        raise ValueError(f"{only} requires {missing} missing {stage} fits")
    schedules: set[tuple[int, ...]] = set()
    if missing and any(s.diagnostics for s in specs):
        for marker in (root / "fits").glob("*/accepted.json"):
            inputs = read_json(marker)["inputs"]
            if inputs["phase"] == stage and inputs["diagnostics"]:
                schedules.add(tuple(inputs["diagnostics"]["probe_epochs"]))
    for position, spec in enumerate(specs, 1):
        found = ready[spec.fit_id]
        if not found:
            begin = perf_counter()
            sink = Attempt(root, spec, tracking)
            name = training_run_name(spec, tracking.experiment if tracking else None)
            logger.info("-" * 80)
            logger.info(
                "[%d/%d] Running %s | %s / %s | Seed: %d",
                position,
                len(specs),
                name,
                spec.triple.dataset,
                spec.triple.model,
                spec.seed,
                extra={"details": f" | train_id={spec.fit_id} attempt_id={sink.attempt_id}"},
            )
            params = json.loads(spec.candidate.sampled_json)
            logger.info(
                "Parameters: %s",
                ", ".join(f"{k}={v:.6g}" if isinstance(v, float) else f"{k}={v}" for k, v in params.items())
                or "defaults",
                extra={"details": f" | draw_index={spec.candidate.draw_index} params={spec.candidate.sampled_json}"},
            )
            try:
                if tracking:
                    tracking.start(spec, sink.attempt_id)
                source = data_for(data, spec.triple.dataset)
                result = _restore_probes(root, sink, source, schedules) if schedules and spec.diagnostics else None
                if result is None:
                    result = fit_trajectory(spec, source, sink, panel=source.panel if spec.diagnostics else None)
                sink.finish(result)
            except (Exception, KeyboardInterrupt) as exc:
                try:
                    sink.interrupt()
                except Exception as flush_error:
                    logger.error("Could not flush partial attempt error=%s", type(flush_error).__name__)
                logger.error(
                    "Training stopped for %s (%s). Details: %s",
                    name,
                    type(exc).__name__,
                    sink.path / "failure.json",
                )
                failure = dict(
                    error=type(exc).__name__,
                    kind=type(exc).__name__,
                    duration_s=perf_counter() - begin,
                    fit_id=spec.fit_id,
                    attempt_id=sink.attempt_id,
                    phase=stage,
                )
                if isinstance(exc, MemoryError) or "out of memory" in str(exc).lower():
                    if spec.execution["device"] == "cuda":
                        failure["memory"] = torch.cuda.memory_summary()
                save_json(sink.path / "failure.json", failure)
                if tracking:
                    tracking.fail(spec, sink.attempt_id, exc)
                if isinstance(exc, KeyboardInterrupt):
                    raise
                raise RuntimeError(f"Failed attempt {sink.path}: {type(exc).__name__}") from exc
            found = load_accepted_fit(root, spec)
            if not found:
                raise ValueError(f"Incomplete fit {spec.fit_id}")
            result, epochs, _ = found
            best = score_prefix(epochs, len(epochs))
            logger.info(
                "Training %s (%d/%d epochs) | Best epoch: %s | Best Val Acc: %s | Time: %.2f s",
                result.status,
                len(epochs),
                spec.epochs,
                best[1] if best else "N/A",
                percent(best[0] if best else None),
                perf_counter() - begin,
            )
        if tracking:
            tracking.finish(spec, *found)
        records.add(*found)
        index.attempts[spec.fit_id] = found[0].attempt_id
    index.specs.extend(specs)


def run_stages(
    cfg: EarlySelectionConfig,
    folder: Path,
    items: list[Candidate],
    data: DataSources,
    execution: dict[str, Any],
    only: str | None = None,
    tracking: "Tracking | None" = None,
) -> Path:
    """Runs the configured stages and reuses accepted training and test results."""
    root = folder.parents[1]

    index = StageIndex(items)
    index_path = folder / "index.json"
    previous = checked_index(index_path) if index_path.exists() else None
    if previous and (
        previous.completed != cfg.experiment.stages[: len(previous.completed)] or "analysis" in previous.completed
    ):
        raise ValueError("Invalid completed stages in plan index")
    records = StageResults()
    if execution["device"] != cfg.machine.device:
        raise ValueError("Training and evaluation must use the same detected device")
    factory = compatible_factory(cfg, root, items, partial(build_fit_spec, cfg, data, execution))
    stages = cfg.experiment.stages
    if only and only not in stages:
        raise ValueError(f"{only} not enabled")
    for stage in stages:
        if stage == "analysis":
            break
        started = perf_counter()
        logger.info("=" * 80)
        logger.info("STAGE: %s", stage.upper())
        logger.info("=" * 80)
        if stage == "evaluate":
            evaluate_snapshots(cfg, root, data, index, records, tracking=tracking)
        else:
            if stage == "screen":
                specs = plan_screen(cfg, items, factory)
            elif stage == "recheck":
                specs = plan_recheck(cfg, items, factory, index.shortlists)
            else:
                specs, index.assignments = plan_confirm(cfg, items, factory, index.selections)
                logger.info(
                    "Confirm: %d assignments, %d training runs, up to %d tests",
                    len(index.assignments),
                    len(specs),
                    sum(len(f.requested_horizons) for f in specs) * len(cfg.experiment.scenarios),
                )
            _run_fits(root, stage, specs, data, index, records, only, tracking, previous)
            if stage == "screen":
                index.shortlists = make_shortlists(cfg, specs, records.curves)
                logger.info(
                    "Shortlists: %d total, %d unavailable",
                    len(index.shortlists),
                    sum(not s.ordered_ids for s in index.shortlists),
                )
            if stage == "recheck":
                index.selections = select(cfg, index.shortlists, specs, records.curves)
                if cfg.experiment.schema_version == 3:
                    freeze_pairs(folder, cfg, index, records.curves)
        index.completed.append(stage)
        logger.info("%s completed in %.2f s", stage.upper(), perf_counter() - started)
        if previous and len(previous.completed) > len(index.completed):
            if only == stage:
                return folder
            continue
        if only is None or only == stage:
            save_index(folder, index, records)
            if tracking:
                tracking.stage(index, records)
            if only:
                break
    return folder
