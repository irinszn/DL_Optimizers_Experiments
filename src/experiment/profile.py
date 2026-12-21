"""Isolated timing measurements. Never persist test predictions or quality."""

import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from statistics import mean, median, stdev

import torch

from src.config import STAGES, Diagnostics, EarlySelectionConfig
from src.data.processing import DataSources, data_for
from src.experiment.metrics import panel_means
from src.experiment.robustness import evaluate_checkpoint
from src.experiment.store import MEASUREMENT_SCHEMA, Attempt, write_table
from src.registry import model_recipe
from src.training.single_run import clock, fit_trajectory
from src.types import Candidate, FitSpec, Row
from src.utils import digest


def _estimates(config: EarlySelectionConfig, timings: list[Row]) -> list[Row]:
    """Scale measured loops, counting probes and test columns only once."""
    exp = config.experiment
    estimates = []
    for dataset, model, opt in dict.fromkeys((r["dataset"], r["model"], r["optimizer"]) for r in timings):
        total = config.components.models[model].epochs
        for variant in ("A", "C"):
            observed = []
            probes = len(config.diagnostics_for(dataset, model).probe_epochs) if variant == "C" else 0
            for row in timings:
                if (
                    (row["dataset"], row["model"], row["optimizer"]) != (dataset, model, opt)
                    or row["variant"] != variant
                    or row["status"] != "completed"
                ):
                    continue
                epoch1 = row["epoch_1_train_s"] + row["epoch_1_val_s"]
                steady = row["epoch_2_train_s"] + row["epoch_2_val_s"]
                overhead = row["prepare_s"] + row["write_s"] + row["close_s"]
                extra = probes * row.get("one_probe_s", 0) + row.get("load_s", 0) + row.get("all_tests_s", 0)
                observed.append(epoch1 + (total - 1) * steady + overhead + extra)
            if observed:
                estimates.append(
                    dict(
                        dataset=dataset,
                        model=model,
                        optimizer=opt,
                        variant=variant,
                        epochs=total,
                        probe_count=probes,
                        test_columns=len(exp.scenarios) if variant == "C" else 0,
                        observed_runs=len(observed),
                        min_s=min(observed),
                        median_s=median(observed),
                        max_s=max(observed),
                        assumptions="Repeat epoch 2 after epoch 1, fixed two-epoch I/O, one snapshot, "
                        + ("clean only" if variant == "A" else "all measured scenarios"),
                    )
                )
    return estimates


def _rss() -> Row:
    if sys.platform == "win32":
        return {}
    import resource

    factor = 1 if sys.platform == "darwin" else 1024
    return dict(
        process_max_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * factor,
        child_max_rss_bytes=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * factor,
    )


def profile(
    config: EarlySelectionConfig,
    candidates: Sequence[Candidate],
    data: DataSources,
    output: Path,
    *,
    smoke: bool = False,
) -> list[Row]:
    exp = config.experiment
    device = torch.device(config.machine.device)
    timings: list[Row] = []
    tests: list[Row] = []
    panel_scores: dict[tuple[str, str, str, str, str], list[tuple[float | None, float | None, int]]] = {}
    for candidate in candidates:
        if candidate.draw_index != exp.evaluation.timing_only_draw_index:
            continue
        triple = candidate.triple
        source = data_for(data, triple.dataset)
        classes = config.components.datasets[triple.dataset].classes
        seeds = exp.seeds.timing_only
        for seed in seeds[:1] if smoke else seeds:
            for scenario in ["no_noise"] if smoke else sorted(exp.scenarios, key=lambda q: q != "no_noise"):
                detailed = exp.schema_version == 3 and hasattr(source.manifest, "val_ids")
                variants = ["C"]
                if scenario == "no_noise":
                    variants = (["warmup"] if seed == seeds[0] else []) + (
                        ["A", "B", "predictions", "C"] if detailed else ["A", "B", "C"]
                    )
                durations = {}
                for variant in variants:
                    key = dict(
                        dataset=triple.dataset,
                        model=triple.model,
                        optimizer=triple.optimizer,
                        candidate_id=candidate.candidate_id,
                        seed=seed,
                        train_scenario=scenario,
                        variant=variant,
                        provenance="predeclared",
                        role="timing",
                        selection_id=None,
                    )
                    diagnostics = (
                        config.diagnostics_for(triple.dataset, triple.model).model_dump()
                        if variant in ("B", "predictions", "C")
                        else {}
                    )
                    if diagnostics:
                        diagnostics["probe_epochs"] = [0, 1, 2] if variant == "C" else []
                        diagnostics.update(panel_id=source.panel_id, scenarios=list(exp.scenarios))
                    epochs = 1 if variant == "warmup" else 2
                    spec = FitSpec(
                        digest([key, source.manifest.data_id, config.machine.device]),
                        "timing_only",
                        triple,
                        candidate,
                        scenario,
                        source.manifest.split_id,
                        source.manifest.data_id,
                        seed,
                        epochs,
                        exp.training.batch_size,
                        dict(
                            **model_recipe(config, triple.dataset, triple.model),
                            train_size=config.components.datasets[triple.dataset].train_size,
                            **({"val_size": len(source.manifest.val_ids)} if detailed else {}),
                        ),
                        dict(
                            config.machine.model_dump(),
                            measurement_schema=MEASUREMENT_SCHEMA if detailed and diagnostics else 2,
                            capture_steps=bool(diagnostics),
                            capture_predictions=variant in ("predictions", "C"),
                        ),
                        diagnostics,
                        (epochs,),
                    )
                    sink = Attempt(output, spec)
                    result = fit_trajectory(spec, source, sink, panel=source.panel)
                    begin = clock(device)
                    sink.finish(result)
                    close = clock(device) - begin
                    row = dict(
                        **key,
                        **result.timings,
                        **_rss(),
                        fit_id=spec.fit_id,
                        status=result.status,
                        reason=result.reason,
                        close_s=close,
                        disk_bytes=sum(p.stat().st_size for p in sink.final.iterdir()),
                    )
                    timings.append(row)
                    if result.status != "completed":
                        if smoke:
                            raise RuntimeError(f"Smoke timing failed: {row}")
                        continue
                    durations[variant] = row["duration_s"]
                    if variant == "B" and "A" in durations:
                        row["B_minus_A_s"] = durations["B"] - durations["A"]
                    for epoch in sink.rows["epochs"]:
                        row[f"epoch_{epoch['epoch']}_train_s"] = epoch["train_s"]
                        row[f"epoch_{epoch['epoch']}_val_s"] = epoch["val_s"]
                    if variant == "predictions" and "B" in durations:
                        row["predictions_minus_B_s"] = durations[variant] - durations["B"]
                    if variant != "C":
                        continue
                    if "predictions" in durations:
                        row["panel_minus_predictions_s"] = durations["C"] - durations["predictions"]
                    if "B" in durations:
                        row["C_minus_B_s"] = durations["C"] - durations["B"]
                    row["one_probe_s"] = row["probe_s"] / row["probes"]
                    panel = panel_means(sink.rows.get("paired_validation", []))
                    for noise in exp.scenarios:
                        values = panel.get((epochs, noise), (None, None, 0))
                        panel_scores.setdefault(
                            (triple.dataset, triple.model, triple.optimizer, scenario, noise), []
                        ).append(values)
                    shot = sink.shots[0]
                    target = replace(shot, path=str(sink.final / shot.path))
                    start = clock(device)
                    targets = {noise: digest([source.manifest.data_id, noise]) for noise in exp.scenarios}
                    for test in evaluate_checkpoint(
                        target, targets, source.test, config.machine.device, num_classes=classes, recipe=spec.recipe
                    ):
                        if "load_s" not in row:
                            row["load_s"] = clock(device) - start - test.duration_s
                            row["one_test_s"] = test.duration_s
                        tests.append(
                            dict(
                                **key,
                                test_scenario=test.test_scenario,
                                n=test.n,
                                status=test.status,
                                duration_s=test.duration_s,
                            )
                        )
                    row["all_tests_s"] = clock(device) - start - row["load_s"]
                    write_table(output / "test_timings.parquet", tests, csv=not smoke)
                write_table(output / "timings.parquet", timings, csv=not smoke)
    if smoke:
        return timings
    summaries = []
    for (dataset, model, opt, q, r), samples in panel_scores.items():
        scores = [x for x, _, _ in samples if x is not None]
        drops = [x for _, x, _ in samples if x is not None]
        summaries.append(
            dict(
                dataset=dataset,
                model=model,
                optimizer=opt,
                train_scenario=q,
                probe_noise_id=r,
                n_seeds=len(scores),
                accuracy_pct=mean(scores) if scores else None,
                std_pct=stdev(scores) if len(scores) > 1 else None,
                reason=None if scores else "no_valid_values",
                n_valid_pairs=sum(n for _, _, n in samples),
                n_paired_seeds=len(drops),
                drop_pp=mean(drops) if drops else None,
                drop_reason=None if drops else "no_valid_pairs",
            )
        )
    write_table(output / "panel.parquet", summaries, csv=True)
    write_table(output / "estimated_fit.parquet", _estimates(config, timings), csv=True)
    return timings


def build_smoke_config(cfg: EarlySelectionConfig, root: Path) -> EarlySelectionConfig:
    """Creates small, deterministic PNGs for a complete offline integration run."""
    import numpy as np
    from PIL import Image

    cfg = cfg.model_copy(deep=True)
    if cfg.experiment.schema_version < 3:
        cfg.machine.tracking = "disabled"
    cfg.machine.trusted_manifest = None
    if cfg.experiment.data.num_workers is None:
        cfg.machine.workers = 0
    cfg.machine.raw_root = str(root / "inputs")
    cfg.machine.source_root = str(root / "cache")
    exp = cfg.experiment
    original = cfg.components.datasets[exp.matrix.datasets[0]]
    exp.matrix.datasets = ["synthetic"]
    exp.training.batch_size = 3
    exp.stages = list(STAGES)
    exp.selection.early_percent = [50]
    exp.seeds.confirm = exp.seeds.confirm[:1]
    exp.seeds.timing_only = exp.seeds.timing_only[:1]
    for name in exp.matrix.models:
        cfg.components.models[name].epochs = 2
    cfg.components.datasets["synthetic"] = original.model_copy(
        update=dict(trusted_manifest=None, classes=2, train_size=5, val_size=3, panel_size=2, test_size=4)
    )
    dataset = cfg.components.datasets["synthetic"]
    exp.diagnostics = Diagnostics.for_training(
        (dataset.train_size + exp.training.batch_size - 1) // exp.training.batch_size,
        2,
        exp.selection.horizons(2),
        dataset.panel_size,
    )
    rng = np.random.default_rng(exp.seeds.split)
    for split, n in [("train", 10), ("test", 4)]:
        for i in range(n):
            path = Path(cfg.machine.raw_root) / split / str(i % 2) / f"{i}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            pixels = rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)
            if not path.exists():
                Image.fromarray(pixels).save(path)
    return EarlySelectionConfig.model_validate(cfg.model_dump(exclude_none=True))
