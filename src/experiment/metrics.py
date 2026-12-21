import json
import logging
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import correlation, fmean, stdev
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.stats as st
from scipy.stats import rankdata
from tabulate import tabulate

from src.experiment.selection import index_fits, score_prefix
from src.types import Curves, DiagnosticKey, FitResult, FitSpec, Row

logger = logging.getLogger(__name__)


def calculate_aggregated_metrics(run_results_list: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Calculates aggregated metrics over a list of results.

    Returns:
        A dictionary with the full structure of calculated metrics. Example:
        {
            'runs_count': 3,
            'validation_metrics': { ... },
            'test_metrics': {
                'accuracy': {
                    'mean': 92.33,
                    'ci_95': (91.4, 93.2),
                    'formatted': "92.33 (91.40, 93.20)"
                },
                'f1_score': { ... }
            },
            'mean_time_s': 111.23
        }
    """
    if not run_results_list:
        return {}

    num_runs = len(run_results_list)
    aggregated_results: dict[str, Any] = {
        "runs_count": num_runs,
        "validation_metrics": {},
        "test_metrics": {},
        "mean_time_s": None,
        "val_metrics_history_per_run": [
            run["val_metrics_history"] for run in run_results_list if run.get("val_metrics_history")
        ],
    }

    best_val_metrics_list = [run["best_val_metrics"] for run in run_results_list if run.get("best_val_metrics")]
    if best_val_metrics_list:
        for key in best_val_metrics_list[0].keys():
            values = [d.get(key) for d in best_val_metrics_list if d.get(key) is not None]
            if values:
                aggregated_results["validation_metrics"][key] = {
                    "mean": np.mean(values),
                    "std": np.std(values, ddof=1) if num_runs > 1 else 0.0,
                }

    test_metrics: list[dict[str, float]] = [run["metrics"] for run in run_results_list if run.get("metrics")]
    if test_metrics:
        for key in test_metrics[0].keys():
            values = [d.get(key) for d in test_metrics if d.get(key) is not None]
            if not values:
                continue

            mean_val = np.mean(values)
            ci_95 = (mean_val, mean_val)
            if num_runs > 1:
                sem = st.sem(values)
                if sem > 0:
                    ci_95 = st.t.interval(confidence=0.95, df=num_runs - 1, loc=mean_val, scale=sem)

            aggregated_results["test_metrics"][key] = {
                "mean": mean_val,
                "ci_95_lower": max(0, ci_95[0]),
                "ci_95_upper": ci_95[1],
                "std": np.std(values, ddof=1) if num_runs > 1 else 0.0,
                "formatted": f"{mean_val:.2f} ({max(0, ci_95[0]):.2f}, {ci_95[1]:.2f})",
            }

    times: list[float] = [run["time_metric"] for run in run_results_list if run.get("time_metric") is not None]
    aggregated_results["converged_runs"] = len(times)
    if times:
        aggregated_results["mean_time_s"] = np.mean(times)
        aggregated_results["time_std_s"] = np.std(times, ddof=1) if len(times) > 1 else 0.0

    return aggregated_results


def generate_summary_table(data: list[dict]) -> None:
    """Prints the resulting pivot table to the console."""
    if not data:
        logger.warning("There is no data to display in the summary.")
        return

    summary_df = pd.DataFrame(data)
    table = tabulate(summary_df, headers="keys", tablefmt="grid", showindex=False, numalign="center", stralign="center")
    logger.info(
        "\n\n%s\n%s\n%s\n%s",
        "=" * 100,
        " " * 40 + "FINAL SUMMARY TABLE",
        "=" * 100,
        table,
    )


def save_summary_to_csv(summary_data: list[dict], filename: str = "experiment_summary.csv") -> None:
    """Saves a complete summary of experiments to a CSV file."""
    if not summary_data:
        logger.warning("There is no data to save to CSV.")
        return

    records = []
    for row in summary_data:
        record = {
            "experiment": row["experiment"],
            "hyperparams": row["hyperparams"],
            "epochs_num": row["epochs_num"],
            "conv_time_mean_s": row["mean_time_s"],
            "conv_time_std_s": row["time_std_s"],
        }
        for metric_name, data in row["full_metrics"].items():
            record[f"{metric_name}_mean"] = data.get("mean")
            record[f"{metric_name}_std"] = data.get("std")
            record[f"{metric_name}_ci95_lower"] = data.get("ci_95_lower")
            record[f"{metric_name}_ci95_upper"] = data.get("ci_95_upper")
        records.append(record)

    try:
        pd.DataFrame(records).to_csv(filename, index=False, float_format="%.2f")
        logger.info("Full summary saved to: %s", filename)
    except Exception as e:
        logger.error("Error saving CSV file: %s", e)


def spearman(x: Sequence[float], y: Sequence[float]) -> tuple[float | None, str | None]:
    if len(x) < 2:
        return None, "too_few_pairs"
    if len(set(x)) == 1 or len(set(y)) == 1:
        return None, "constant"
    return correlation(rankdata(x).tolist(), rankdata(y).tolist()), None


def rank_dynamics(specs: Sequence[FitSpec], curves: Curves) -> list[dict[str, Any]]:
    rows = []
    budgets = {s.triple: s.epochs for s in specs}
    for (triple, source), fits in index_fits(specs, "screen").items():
        total = budgets[triple]
        missing = any(fid not in curves for fid in fits.values())
        for rule in ("point", "best_so_far"):
            series = []
            for h in range(1, total + 1):
                scores = []
                for fid in fits.values():
                    prefix = curves.get(fid, ())[:h]
                    best = score_prefix(prefix, h)
                    # Accuracy lies in [0,100]. A sentinel below zero ties all failures last.
                    scores.append(
                        -1.0 if best is None else best[0] if rule == "best_so_far" else prefix[-1].val_accuracy_pct
                    )
                series.append(scores)
            full = series[-1]
            for epoch, values in enumerate(series, 1):
                pairs = [(x, y) for x, y in zip(values, full) if x >= 0 and y >= 0]
                rho, reason = (None, "missing_fit") if missing else spearman(values, full)
                complete, detail = spearman([x for x, y in pairs], [y for x, y in pairs])
                rows.append(
                    dict(
                        **asdict(triple),
                        source_scenario=source,
                        epoch=epoch,
                        reference_epoch=total,
                        score_rule=rule,
                        K=len(values),
                        n_failed_t=None if missing else values.count(-1),
                        n_failed_T=None if missing else full.count(-1),
                        n_complete_pairs=len(pairs),
                        rho=rho,
                        rho_complete=complete,
                        complete_reason=detail,
                        status="undefined" if reason else "completed",
                        reason=reason,
                    )
                )
    return rows


def _mean(values: list[float | None]) -> float | None:
    valid = [x for x in values if x is not None]
    return fmean(valid) if valid else None


def panel_means(rows: Sequence[Row]) -> dict[tuple[int, str], tuple[float | None, float | None, int]]:
    """Averages valid replicas within one seed, separately for accuracy and paired drop.

    Legacy delta_pp used the opposite sign and could contain a spurious argmax.
    Reconstruct legacy drops only when both sides of the same epoch are valid.
    """

    def accuracy(row: Row) -> float | None:
        value = row.get("accuracy_pct")
        loss = row.get("loss", 0.0)
        if row.get("reason") or value is None or loss is None or not np.isfinite(loss) or not np.isfinite(value):
            return None
        return value

    clean = {r["epoch"]: accuracy(r) for r in rows if r["probe_noise_id"] == "no_noise"}
    panel: dict[tuple[int, str], list[tuple[float | None, float | None]]] = defaultdict(list)
    for row in rows:
        epoch = row["epoch"]
        base = clean.get(epoch)
        value = accuracy(row)
        drop = None
        if base is not None and value is not None and not row.get("drop_reason"):
            candidate = row.get("drop_pp", base - value)
            if candidate is not None and np.isfinite(candidate):
                drop = candidate
        panel[epoch, row["probe_noise_id"]].append((value, drop))
    return {
        key: (_mean([a for a, _ in pairs]), _mean([d for _, d in pairs]), sum(d is not None for _, d in pairs))
        for key, pairs in panel.items()
    }


def _cosine(row: Row, epsilon: float) -> float | None:
    """Recompute from the observed gradients, including previously small nonzero norms."""
    if not any(k in row for k in ("clean_norm", "noisy_norm", "dot")):
        # Legacy values cannot be reclassified at another threshold.
        value = row.get("cosine") if epsilon == 1e-12 else None
        return value if value is not None and np.isfinite(value) and not row.get("reason") else None
    if row.get("reason") not in (None, "small_norm"):
        return None
    a, b, dot = (row.get(k) for k in ("clean_norm", "noisy_norm", "dot"))
    if a is None or b is None or dot is None or not np.isfinite([a, b, dot]).all() or min(a, b) <= epsilon:
        return None
    return max(-1.0, min(1.0, dot / max(a, b) / min(a, b)))


def _seed_rows(
    folder: Path, *, epsilon: float = 1e-12
) -> Iterator[tuple[DiagnosticKey, float | None, float | None, int | None]]:
    def source(name: str) -> Iterator[Row]:
        path = folder / f"{name}.parquet"
        if path.exists():
            for batch in pq.ParquetFile(path).iter_batches():
                yield from batch.to_pylist()

    if (folder / "tensors.parquet").exists():
        yield from _step_statistics(folder, epsilon)
        yield from _replica_statistics(folder, epsilon)
    else:
        for r in source("norm_moments"):
            yield (r["epoch"], r["scope"], r["metric"], ""), r["mean"], r["variance"], None

    # A missing cosine in a single replica must not downweight its whole batch.
    batches: dict[DiagnosticKey, dict[int, list[float | None]]] = defaultdict(lambda: defaultdict(list))
    for r in source("probes"):
        key = (r["epoch"], r["scope"], "cosine", r["probe_noise_id"])
        batches[key][r["batch_id"]].append(_cosine(r, epsilon))
    for key, replicas in batches.items():
        count = sum(x is not None for xs in replicas.values() for x in xs)
        yield key, _mean([_mean(xs) for xs in replicas.values()]), None, count

    for (epoch, noise), (accuracy, drop, count) in panel_means(list(source("paired_validation"))).items():
        yield (epoch, "panel", "accuracy_pct", noise), accuracy, None, count
        yield (epoch, "panel", "drop_pp", noise), drop, None, count


def diagnostic_summary(
    root: Path, specs: list[FitSpec], results: list[FitResult], *, epsilon: float = 1e-12
) -> list[Row]:
    return list(diagnostic_rows(root, specs, results, epsilon=epsilon))


def diagnostic_rows(
    root: Path, specs: list[FitSpec], results: list[FitResult], *, epsilon: float = 1e-12
) -> Iterator[Row]:
    """Merge independent seeds within one phase and recipe, releasing each group after export."""
    attempts = {r.fit_id: r.attempt_id for r in results}
    by_recipe: dict[tuple, dict[int, FitSpec]] = defaultdict(dict)
    for spec in specs:
        if spec.diagnostics:
            key = (spec.phase, spec.triple, spec.candidate.params_hash, spec.train_scenario)
            seeds = by_recipe[key]
            if seeds.setdefault(spec.seed, spec) != spec:
                raise ValueError(f"Conflicting diagnostic fits for {key} seed {spec.seed}")

    for (phase, triple, params_hash, scenario), seeds in by_recipe.items():
        stats: dict[DiagnosticKey, list[tuple[float | None, float | None, int | None]]] = defaultdict(list)
        for spec in seeds.values():
            if spec.fit_id in attempts:
                folder = root / "fits" / spec.fit_id / attempts[spec.fit_id]
                for metric_key, value, variance, count in _seed_rows(folder, epsilon=epsilon):
                    stats[metric_key].append((value, variance, count))
        for (epoch, scope, metric, noise), values in stats.items():
            present = [v for v, _, _ in values if v is not None]
            counts = [n for _, _, n in values if n is not None]
            variances = [v for _, v, _ in values if v is not None]
            yield dict(
                phase=phase,
                dataset=triple.dataset,
                model=triple.model,
                optimizer=triple.optimizer,
                params_hash=params_hash,
                train_scenario=scenario,
                epoch=epoch,
                scope=scope,
                metric=metric,
                probe_noise_id=noise or None,
                n_requested=len(seeds),
                n_seeds=len(present),
                n_valid_pairs=sum(counts) if counts else None,
                mean=fmean(present) if present else None,
                std_between_seeds=stdev(present) if len(present) > 1 else None,
                mean_step_variance=fmean(variances) if variances else None,
                n_variance_seeds=len(variances),
                reason="no_valid_values" if not present else "single_seed" if len(present) == 1 else None,
            )


def _tensor_scopes(folder: Path) -> tuple[list[Row], dict[str, list[int]]]:
    """Each scope is a union of distinct tensors. Never add overlapping scope totals."""
    tensors = sorted(pq.ParquetFile(folder / "tensors.parquet").read().to_pylist(), key=lambda t: t["tensor_id"])
    scopes: dict[str, list[int]] = defaultdict(list)
    for t in tensors:
        for scope in ("global", "optimizer:" + t["group"], "block:" + t["block"], "layer:" + t["layer"]):
            scopes[scope].append(t["tensor_id"])
        # Older archives contain only the original network with the input kernel at index zero.
        if t.get("hidden_conv", len(t.get("shape", [])) == 4 and t["tensor_id"] != 0):
            scopes["tensor:" + t["name"]].append(t["tensor_id"])
    return tensors, scopes


def step_metrics(products: np.ndarray, numel: int, epsilon: float) -> dict[str, np.ndarray]:
    """Rows are successful steps, columns are sums of the six inner products over one scope."""
    ww, gg, dd, gd, wd, gw = products.T
    w, g, u = np.sqrt(ww), np.sqrt(gg), np.sqrt(dd)
    after = np.sqrt(np.maximum(0, ww + 2 * wd + dd))

    def divide(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.divide(a, b, out=np.full_like(b, np.nan, dtype=float), where=b > epsilon)

    return dict(
        G=g,
        W=w,
        U=u,
        relative_step=divide(u, w),
        update_per_parameter=u / np.sqrt(numel),
        gradient_update_cosine=np.clip(divide(divide(gd, g), u), -1, 1),
        weight_update_cosine=np.clip(divide(divide(wd, w), u), -1, 1),
        gradient_weight_cosine=np.clip(divide(divide(gw, g), w), -1, 1),
        descent_cosine=np.clip(divide(divide(-gd, g), u), -1, 1),
        radial_update=divide(wd, w),
        W_after=after,
        rotation_cosine=np.clip(divide(divide(ww + wd, w), after), -1, 1),
    )


def _step_statistics(
    folder: Path, epsilon: float
) -> Iterator[tuple[DiagnosticKey, float | None, float | None, int | None]]:
    """One trajectory at a time. An incomplete last epoch retains its successful steps."""
    file = folder / "tensor_steps.parquet"
    if not file.exists():
        return
    tensors, scopes = _tensor_scopes(folder)
    cols = ["ww", "gg", "dd", "gd", "wd", "gw"]
    frame = pq.ParquetFile(file).read(columns=["epoch", "step", "tensor_id", *cols]).to_pandas()
    frame.sort_values(["step", "tensor_id"], inplace=True)
    with (folder / "spec.json").open() as f:
        optimizer = json.load(f)["triple"]["optimizer"]
    decay = np.array([t["lr"] * t["weight_decay"] for t in tensors])
    batches = folder / "batches.parquet"
    if batches.exists() and "lr_json" in pq.ParquetFile(batches).schema_arrow.names:
        rates = pq.ParquetFile(batches).read(columns=["step", "lr_json"]).sort_by("step")
        by_rate = {v: json.loads(v) for v in rates["lr_json"].unique().to_pylist()}
        if len(by_rate) > 1:
            decay = np.array(
                [[by_rate[v][t["group"]] * t["weight_decay"] for t in tensors] for v in rates["lr_json"].to_pylist()]
            )
    for epoch, rows in frame.groupby("epoch"):
        products = rows[cols].to_numpy(dtype=float).reshape(-1, len(tensors), 6)
        for scope, ids in scopes.items():
            n = sum(tensors[i]["numel"] for i in ids)
            subset = products[:, ids, :]
            metrics = step_metrics(subset.sum(axis=1), n, epsilon)
            if optimizer in ("adamw", "lion", "muon_adamw"):
                a = decay[ids] if decay.ndim == 1 else decay[rows["step"].unique() - 1][:, ids]
                dd = subset[:, :, 2] + 2 * a * subset[:, :, 4] + a**2 * subset[:, :, 0]
                metrics["U_without_decay"] = np.sqrt(np.maximum(0, dd.sum(axis=1)))
                metrics["gd_without_decay"] = (subset[:, :, 3] + a * subset[:, :, 5]).sum(axis=1)
            for name, values in metrics.items():
                sample = values[np.isfinite(values)]
                avg = float(sample.mean()) if len(sample) else None
                var = float(sample.var(ddof=1)) if len(sample) > 1 else None
                yield (int(epoch), scope, name, ""), avg, var, None


def _replica_statistics(
    folder: Path, epsilon: float
) -> Iterator[tuple[DiagnosticKey, float | None, float | None, int | None]]:
    path = folder / "panel_grams.parquet"
    if not path.exists():
        return
    tensors, scopes = _tensor_scopes(folder)
    fields = ["g11", "g22", "g12"]
    data = pq.ParquetFile(path).read(columns=["epoch", "probe_noise_id", "batch_id", "tensor_id", *fields]).to_pandas()
    data.sort_values(["batch_id", "tensor_id"], inplace=True)
    for (epoch, noise), rows in data.groupby(["epoch", "probe_noise_id"]):
        grams = rows[fields].to_numpy(dtype=float).reshape(-1, len(tensors), 3)
        for scope, ids in scopes.items():
            aa, bb, ab = grams[:, ids, :].sum(axis=1).T
            squared = np.maximum(0, aa + bb - 2 * ab)
            valid = (np.sqrt(aa) > epsilon) & (np.sqrt(bb) > epsilon)
            cosine = np.divide(ab, np.sqrt(aa) * np.sqrt(bb), where=valid, out=np.full_like(ab, np.nan))
            for metric, values in (
                ("replica_distance", np.sqrt(squared)),
                ("noise_variance_trace", squared / 2),
                ("replica_cosine", np.clip(cosine, -1, 1)),
            ):
                sample = values[np.isfinite(values)]
                yield (int(epoch), scope, metric, noise), float(sample.mean()) if len(sample) else None, None, len(
                    sample
                )
