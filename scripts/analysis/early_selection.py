"""CPU-only tables from accepted records. All differences are paired by confirm seed."""

import json
import logging
import platform
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from fractions import Fraction
from functools import lru_cache
from html import escape
from importlib.metadata import version
from itertools import islice, product
from math import sqrt
from pathlib import Path
from statistics import mean, median, stdev
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import binomtest, t

from src.config import EarlySelectionConfig
from src.experiment.metrics import diagnostic_rows, rank_dynamics
from src.experiment.plan import ROOT, roles
from src.experiment.predictions import prediction_tables
from src.experiment.selection import exact_mean_pct, prefix_peak, read_pairs, score_prefix
from src.experiment.store import (
    StageIndex,
    StageResults,
    accepted_metadata,
    checked_index,
    evaluation,
    load_accepted_fit,
    measurement_coverage,
    read_json,
    save_json,
    write_table,
)
from src.types import Assignment, Candidate, Curves, Evaluation, FitResult, FitSpec, Row, Selection, Snapshot, Tables
from src.utils import canonical, checksum, digest

logger = logging.getLogger(__name__)

_BASE = ("dataset", "model", "train_scenario", "test_scenario", "parameter_source")
_ROLE = ("comparison", "selection_horizon", "shortlist_size")
_CELL = (*_BASE, *_ROLE, "optimizer")


def _key(row: Row, fields: tuple[str, ...]) -> tuple[Any, ...]:
    return tuple(row[k] for k in fields)


def _group(rows: list[Row], fields: tuple[str, ...]) -> dict[tuple[Any, ...], list[Row]]:
    grouped: dict[tuple[Any, ...], list[Row]] = defaultdict(list)
    for row in rows:
        grouped[_key(row, fields)].append(row)
    return grouped


def _index(rows: list[Row], fields: tuple[str, ...]) -> dict[tuple[Any, ...], Row]:
    index = {_key(row, fields): row for row in rows}
    if len(index) != len(rows):
        raise ValueError(f"duplicate rows for {fields}")
    return index


@lru_cache
def _critical(n: int) -> float:
    return float(t.ppf(0.975, n - 1)) / sqrt(n)


def _stats(values: list[float]) -> Row:
    center = mean(values) if values else None
    sd = stdev(values) if len(values) > 1 else None
    margin = _critical(len(values)) * sd if sd is not None else None
    return dict(
        n=len(values),
        mean=center,
        sd=sd,
        ci95_low=center - margin if center is not None and margin is not None else None,
        ci95_high=center + margin if center is not None and margin is not None else None,
        reason="no_observations" if not values else "single_observation" if len(values) == 1 else None,
    )


def _summary(rows: list[Row]) -> Row:
    times = [r["duration_s"] for r in rows if r["duration_s"] is not None]
    successes = sum(r["status"] == "completed" for r in rows)
    diverged = sum(r["status"] == "diverged" for r in rows)
    missing = sum(r["status"] in ("missing", "missing_evaluation") for r in rows)
    return dict(
        jobs=len(rows),
        expected=len(rows),
        received=len(rows) - missing,
        missing=missing,
        completed=successes,
        diverged=diverged,
        failed=len(rows) - successes,
        failure_rate=1 - successes / len(rows) if rows else None,
        duration_s=sum(times),
        median_s=median(times) if times else None,
        p90_s=float(np.percentile(times, 90)) if times else None,
        peak_allocated_bytes=max((r.get("peak_allocated_bytes", 0) or 0 for r in rows), default=0),
        rows=sum(r.get("last_complete_epoch", 1) for r in rows if r["status"] != "missing_evaluation"),
    )


def _decisions(
    cfg: EarlySelectionConfig,
    tables: Tables,
    shortlists: Sequence[Selection],
    selections: Sequence[Selection],
    curves: Curves,
) -> None:
    exp = cfg.experiment
    seed_count = len(exp.seeds.recheck)
    phases = ("screen", "recheck")
    runs = _group(
        [r for r in tables["runs"] if r["phase"] in phases], ("dataset", "model", "optimizer", "train_scenario")
    )
    fit_ids = {
        (r["phase"], r["train_scenario"], r["candidate_id"], r["seed"]): r["fit_id"]
        for jobs in runs.values()
        for r in jobs
    }
    for (dataset, model, method, source), jobs in runs.items():
        tables["search_costs"].append(
            dict(
                dataset=dataset,
                model=model,
                optimizer=method,
                source_scenario=source,
                actual_epochs=sum(r["last_complete_epoch"] for r in jobs),
                **_summary(jobs),
            )
        )
    unions: dict[tuple[Any, str], set[str]] = defaultdict(set)
    for s in shortlists:
        unions[s.triple, s.source_scenario].update(s.ordered_ids)
    original = {(s.triple, s.source_scenario, s.horizon): s for s in shortlists}
    leaders = {(s.triple, s.source_scenario, s.horizon): s for s in selections if s.rule == "recheck"}
    for s in [*shortlists, *selections]:
        total = cfg.components.models[s.triple.model].epochs
        key = (s.triple, s.source_scenario, s.horizon)
        base = dict(
            **asdict(s.triple),
            source_scenario=s.source_scenario,
            horizon=s.horizon,
            rule=s.rule,
            selection_id=s.selection_id,
            actual_percent=100 * s.horizon / total,
            status=s.status,
            reason=s.reason,
            winner_id=s.winner_id,
            eligible_ids=canonical(s.eligible_ids),
            ordered_ids=canonical(s.ordered_ids),
        )
        # Preserve the frozen order, also for historical selections. Screen stores only its admitted prefix.
        remaining = sorted((-v, cid) for cid, v in s.means.items() if v is not None and cid not in s.ordered_ids)
        ranked = [*s.ordered_ids, *(cid for _, cid in remaining)]
        positions = {cid: i for i, cid in enumerate(ranked, 1)}
        cutoff = len(s.ordered_ids)
        boundary_rank = cutoff if s.rule == "screen" else 1
        if s.rule == "recheck" and s.horizon < total and 3 in cfg.experiment.selection.early_shortlist_sizes:
            boundary_rank = 3
        boundary = 0
        if 0 < boundary_rank <= cutoff:
            score = s.means[s.ordered_ids[boundary_rank - 1]]
            boundary = sum(v == score for v in s.means.values())
        if s.rule == "screen":
            jobs = runs[s.triple.dataset, s.triple.model, s.triple.optimizer, s.source_scenario]
            prefix_jobs = [r for r in jobs if r["phase"] == "screen" or r["candidate_id"] in s.ordered_ids]
            times = [
                curves[r["fit_id"]][s.horizon - 1].cumulative_s
                for r in prefix_jobs
                if len(curves.get(r["fit_id"], ())) >= s.horizon
            ]
            n = len(s.eligible_ids) + cutoff * seed_count
            early = n * s.horizon
            final = original.get((s.triple, s.source_scenario, total))
            trio = leaders.get(key)
            has_trio = (
                s.horizon < total
                and 3 in exp.selection.early_shortlist_sizes
                and trio is not None
                and len(trio.ordered_ids) >= 3
            )
            tables["search_budget"].append(
                dict(
                    **base,
                    pool_size=len(s.eligible_ids),
                    union_size=len(unions[key[:2]]),
                    recheck_top=cutoff,
                    planned_recheck_fits=len(unions[key[:2]]) * seed_count,
                    hypothetical_screen_epochs=len(s.eligible_ids) * s.horizon,
                    hypothetical_recheck_epochs=cutoff * seed_count * s.horizon,
                    hypothetical_top1_epochs=early,
                    hypothetical_top1_s=sum(t for t in times if t is not None)
                    if len(times) == n and None not in times
                    else None,
                    hypothetical_top3_continue_epochs=early + 3 * seed_count * (total - s.horizon)
                    if has_trio
                    else None,
                    hypothetical_top3_restart_epochs=early + 3 * seed_count * total if has_trio else None,
                    hypothetical_full_epochs=(len(s.eligible_ids) + len(final.ordered_ids) * seed_count) * total
                    if final
                    else None,
                )
            )
        else:
            tables["selections"].append(
                dict(
                    **base,
                    scores_by_seed=canonical(s.scores_by_seed),
                    means=canonical(s.means),
                    exclusions=canonical(s.exclusions),
                    n_excluded=len(s.exclusions),
                )
            )
            if s.rule == "recheck" and s.horizon < total:
                full = leaders.get((s.triple, s.source_scenario, total))
                winner = full.winner_id if full else None
                tied = {cid for cid, v in full.means.items() if v == full.means[winner]} if full and winner else set()
                pool = original[key]
                comparable = bool(winner and s.winner_id)
                tables["choices"].append(
                    dict(
                        **base,
                        full_winner_id=winner,
                        full_leaders=canonical(sorted(tied)),
                        pool_size=len(pool.eligible_ids),
                        screen_excluded=len(pool.exclusions),
                        recheck_excluded=len(s.exclusions),
                        top3=canonical(s.ordered_ids[:3]),
                        same_winner=s.winner_id == winner if comparable else None,
                        any_full_leader_top1=s.winner_id in tied if comparable else None,
                        full_in_top5=winner in pool.ordered_ids[:5] if winner and len(pool.ordered_ids) >= 5 else None,
                        any_full_leader_top5=bool(tied.intersection(pool.ordered_ids[:5]))
                        if winner and len(pool.ordered_ids) >= 5
                        else None,
                        full_in_top3=winner in s.ordered_ids[:3] if comparable and cutoff >= 3 else None,
                        any_full_leader_top3=bool(tied.intersection(s.ordered_ids[:3]))
                        if comparable and cutoff >= 3
                        else None,
                    )
                )
        for cid in s.eligible_ids:
            scores = s.scores_by_seed[cid]
            phase = "screen" if s.rule == "screen" else "recheck"
            budget = total if s.rule.startswith("full_within_") else s.horizon
            peaks = [
                prefix_peak(curves, fit_ids.get((phase, s.source_scenario, cid, seed)), seed, budget)
                for seed in sorted(scores)
            ]
            first = original[key].ordered_ids
            initial = first.index(cid) + 1 if cid in first else None
            rank = positions.get(cid)
            tables["shortlists" if s.rule == "screen" else "recheck_scores"].append(
                dict(
                    **base,
                    candidate_id=cid,
                    rank=rank,
                    admitted=cid in s.ordered_ids,
                    initial_rank=initial,
                    rank_change=initial - rank if initial and rank else None,
                    tied_at_boundary=boundary if boundary > 1 else 0,
                    score=s.means[cid],
                    scores_by_seed=canonical(scores),
                    peaks=canonical(peaks),
                    sd=_stats([v for v in scores.values() if v is not None])["sd"],
                    exclusion=s.exclusions.get(cid),
                )
            )


def _decision_slots(
    cfg: EarlySelectionConfig,
    shortlists: Sequence[Selection],
    selections: Sequence[Selection],
    completed: Sequence[str],
) -> list[Row]:
    """Count expected decisions independently of the size of the physical recheck queue."""
    exp = cfg.experiment
    found = {
        (s.triple.dataset, s.triple.model, s.triple.optimizer, s.source_scenario, s.horizon, s.rule)
        for group in (shortlists, selections)
        for s in group
        if s.winner_id is not None
    }
    slots = []
    for key in product(exp.matrix.datasets, exp.matrix.models, exp.matrix.optimizers, sorted(exp.scenarios)):
        dataset, model, opt, q = key
        total = cfg.components.models[model].epochs
        for h in [*exp.selection.horizons(total), total]:
            rules = ["screen", "recheck"]
            if h < total:
                rules.extend(f"full_within_{size}" for size in exp.selection.early_shortlist_sizes if size > 1)
            for rule in rules:
                phase = "screen" if rule == "screen" else "recheck"
                if phase in completed:
                    slots.append(
                        dict(
                            phase=phase,
                            dataset=dataset,
                            model=model,
                            optimizer=opt,
                            train_scenario=q,
                            status="completed" if (*key, h, rule) in found else "no_selection",
                        )
                    )
    return slots


def _coverage(phase: str, rows: list[Row], slots: list[Row], enabled: bool, attempted: bool) -> Row:
    """Physical records and requested outcomes have different denominators."""
    physical = _summary(rows)
    gaps: dict[str, int] = defaultdict(int)
    for slot in slots:
        if slot["status"] != "completed":
            gaps[slot["status"]] += 1
    lost = sum(gaps.values())
    status, reason = "completed", None
    if not attempted:
        status, reason = "unavailable", "stage_not_completed" if enabled else "stage_disabled"
    elif physical["missing"]:
        status, reason = "incomplete", "missing_evaluation" if phase == "evaluate" else "missing_fit"
    elif gaps or physical["failed"] or not rows:
        status = "incomplete" if rows else "blocked"
        if gaps and phase != "screen":
            reason = next(iter(gaps)) if len(gaps) == 1 else "multiple_role_gaps"
        elif physical["diverged"]:
            reason = "diverged"
        else:
            reason = "no_jobs" if not rows else "failed"
    return dict(
        **physical,
        status=status,
        reason=reason,
        roles_expected=len(slots),
        roles_completed=len(slots) - lost,
        roles_missing=lost,
        role_gap_reasons=canonical(gaps),
    )


def _matrix(cfg: EarlySelectionConfig, tables: Tables, evaluate: bool = True) -> list[Row]:
    """Enumerate all requested confirm roles, including those without a selection."""
    confirm: list[Row] = []
    exp = cfg.experiment
    assignments = _index(tables["assignments"], tuple(f for f in _CELL if f != "test_scenario") + ("confirm_seed",))
    tests = _index(tables["evaluations"], ("checkpoint_id", "test_scenario")) if evaluate else {}
    scenarios = sorted(exp.scenarios, key=lambda q: (q != "no_noise", q))
    for d, m, q, mode, opt, seed in product(
        exp.matrix.datasets,
        exp.matrix.models,
        scenarios,
        exp.selection.parameter_source,
        exp.matrix.optimizers,
        exp.seeds.confirm,
    ):
        for role, h, size, _, _ in roles(cfg, cfg.components.models[m].epochs):
            assignment = assignments.get((d, m, q, mode, role, h, size, opt, seed))
            checkpoint = assignment["checkpoint_id"] if assignment else None
            outcome = assignment["status"] if assignment else "no_selection"
            confirm.append(dict(phase="confirm", dataset=d, model=m, optimizer=opt, train_scenario=q, status=outcome))
            if not evaluate:
                continue
            for r in scenarios:
                test = tests.get((checkpoint, r))
                status = test["status"] if test else "missing_evaluation" if checkpoint else outcome
                tables["matrix"].append(
                    dict(zip(_CELL, (d, m, q, r, mode, role, h, size, opt)))
                    | dict(
                        confirm_seed=seed,
                        checkpoint_id=checkpoint,
                        phase="evaluate",
                        reason=test.get("reason") if test else status,
                        status=status,
                        candidate_id=assignment["candidate_id"] if assignment else None,
                        selection_id=assignment["selection_id"] if assignment else None,
                        fit_id=assignment["fit_id"] if assignment else None,
                        evaluation_id=test["evaluation_id"] if test else None,
                        correct=test["correct"] if test else None,
                        n=test["n"] if test else None,
                        accuracy_pct=test["accuracy_pct"] if status == "completed" and test else None,
                        macro_f1_pct=test["macro_f1_pct"] if status == "completed" and test else None,
                    )
                )
    return confirm


def _paired(cfg: EarlySelectionConfig, tables: Tables) -> None:
    matrix = tables["matrix"]
    fields = (*_CELL, "confirm_seed")
    lookup = _index(matrix, fields)
    for row in matrix:
        total = cfg.components.models[row["model"]].epochs
        q, r = row["train_scenario"], row["test_scenario"]

        def difference(**changes: Any) -> float | None:
            other = lookup.get(_key(row | changes, fields))
            if row["accuracy_pct"] is None or not other or other["accuracy_pct"] is None:
                return None
            return float(row["accuracy_pct"] - other["accuracy_pct"])

        def loss(**changes: Any) -> float | None:
            value = difference(**changes)
            return -value if value is not None else None

        early = row["comparison"] == "early_full"
        row.update(
            transfer_pp=difference(train_scenario="no_noise"),
            vs_matched_pp=difference(train_scenario=r),
            clean_loss_pp=loss(train_scenario="no_noise", test_scenario="no_noise"),
            input_drop_pp=loss(test_scenario="no_noise"),
            tuning_gain_pp=difference(parameter_source="clean") if row["parameter_source"] == "per_scenario" else None,
            early_loss_pp=loss(comparison="full_full", selection_horizon=total, shortlist_size=1) if early else None,
            shortlist_gain_pp=difference(shortlist_size=1) if early and row["shortlist_size"] > 1 else None,
        )
        if q == r:
            tables["coursework_1"].append(row)
        if q == "no_noise":
            tables["coursework_2"].append(row)
    for key, rows in _group(matrix, _CELL).items():
        summary = dict(zip(_CELL, key))
        summary.update(expected=len(rows), failed=sum(r["status"] != "completed" for r in rows))
        for field in (
            "accuracy_pct",
            "macro_f1_pct",
            "transfer_pp",
            "vs_matched_pp",
            "clean_loss_pp",
            "input_drop_pp",
            "tuning_gain_pp",
            "early_loss_pp",
            "shortlist_gain_pp",
        ):
            stats = _stats([r[field] for r in rows if r[field] is not None])
            summary.update({f"{field}_{name}": value for name, value in stats.items()})
        tables["matrix_summary"].append(summary)


def _leaderboard(cfg: EarlySelectionConfig, tables: Tables) -> None:
    fields = (*_BASE, *_ROLE)
    for key, rows in _group(tables["matrix"], fields).items():
        by_method = _group(rows, ("optimizer",))
        valid = [{r["confirm_seed"] for r in group if r["status"] == "completed"} for group in by_method.values()]
        present = [seeds for seeds in valid if seeds]
        common = set.intersection(*present) if present else set()
        complete = all(len(s) == len(cfg.experiment.seeds.confirm) for s in valid)
        board = []
        scores: dict[str, Fraction] = {}
        for (opt,), group in by_method.items():
            shared = [r for r in group if r["confirm_seed"] in common and r["status"] == "completed"]
            stats = _stats([r["accuracy_pct"] for r in shared])
            if shared:
                if all("correct" in r and "n" in r for r in shared):
                    score = exact_mean_pct([(r["correct"], r["n"]) for r in shared])
                else:
                    # Historical matrix exports have percentages only.
                    score = Fraction(stats["mean"])
                scores[opt] = score
                stats["mean"] = float(score)
            board.append(
                dict(zip(fields, key))
                | dict(
                    optimizer=opt,
                    common_seeds=canonical(sorted(common)),
                    candidate_id=(shared or group)[0]["candidate_id"],
                    selection_id=(shared or group)[0]["selection_id"],
                    failed=sum(r["status"] != "completed" for r in group),
                    complete=complete,
                    macro_f1_pct=mean(r["macro_f1_pct"] for r in shared) if shared else None,
                    **stats,
                )
            )
        for item in sorted(board, key=lambda row: -scores.get(row["optimizer"], Fraction(-1))):
            exact = scores.get(item["optimizer"])
            item["rank"] = 1 + sum(v > exact for v in scores.values()) if exact is not None else None
            item["gap_pp"] = float(max(scores.values()) - exact) if exact is not None else None
            tables["leaderboard"].append(item)
    for key, rows in _group(tables["leaderboard"], _BASE).items():
        # Each role uses its own intersection of successful seeds. Compare only like-for-like boards.
        methods = {r["optimizer"] for r in rows}
        coverage = {
            role: {r["optimizer"] for r in group if r["rank"] is not None}
            for role, group in _group(rows, _ROLE).items()
        }
        full = [r for r in rows if r["comparison"] == "full_full" and r["rank"] == 1]
        follow = {
            (r["optimizer"], r["selection_horizon"], r["candidate_id"]): r
            for r in rows
            if r["comparison"] == "early_full" and r["shortlist_size"] == 1
        }
        for early in rows:
            if early["comparison"] != "early_early" or early["rank"] != 1:
                continue
            final = follow.get((early["optimizer"], early["selection_horizon"], early["candidate_id"]))
            peers = [r["optimizer"] for r in full]
            reason = None
            if not full or not final:
                reason = "missing_comparison"
            elif any(coverage[_key(row, _ROLE)] != methods for row in (early, final, full[0])):
                reason = "different_method_coverage"
            elif early["common_seeds"] != full[0]["common_seeds"] or early["common_seeds"] != final["common_seeds"]:
                reason = "different_seed_coverage"
            tables["early_leaders"].append(
                dict(zip(_BASE, key))
                | dict(
                    selection_horizon=early["selection_horizon"],
                    optimizer=early["optimizer"],
                    candidate_id=early["candidate_id"],
                    selection_id=early["selection_id"],
                    early_accuracy_pct=early["mean"],
                    full_leaders=canonical(peers),
                    same_leader=early["optimizer"] in peers if not reason else None,
                    full_accuracy_pct=full[0]["mean"] if full else None,
                    early_full_accuracy_pct=final["mean"] if final else None,
                    pair_loss_pp=full[0]["mean"] - final["mean"] if not reason and final else None,
                    reason=reason,
                )
            )


def _pair_results(cfg: EarlySelectionConfig, tables: Tables, decisions: list[Row] | None) -> None:
    """Evaluate the frozen recommendation independently of the descriptive test rankings."""
    if decisions is None:
        tables["pair_decisions"].append(dict(status="unavailable", reason="no_pretest_decision"))
        return
    for pair in decisions:
        fields = {k: v for k, v in pair.items() if k not in ("methods", "leaders")}
        tables["pair_decisions"].append(
            dict(
                **fields,
                leaders=canonical(pair["leaders"]),
                expected_methods=len(pair["methods"]),
                available_methods=sum(not r["reason"] for r in pair["methods"].values()),
            )
        )
        for opt, item in pair["methods"].items():
            tables["pair_methods"].append(
                dict(item, pair_id=pair["pair_id"], optimizer=opt, peaks=canonical(item["peaks"]))
            )
    if not tables.get("matrix"):
        return
    pairs = _index(decisions, ("dataset", "model", "parameter_source", "source_scenario", "selection_horizon"))
    boards = _group([r for r in tables["leaderboard"] if r["rank"] == 1], (*_BASE, "comparison", "selection_horizon"))
    for key, group in _group(tables["matrix"], _BASE).items():
        dataset, model, q, _, mode = key
        location = (dataset, model, mode, "no_noise" if mode == "clean" else q)
        total = cfg.components.models[model].epochs
        full = pairs[(*location, total)]
        lookup = _index(
            [r for r in group if r["shortlist_size"] == 1],
            ("comparison", "selection_horizon", "optimizer", "confirm_seed"),
        )
        for h in cfg.experiment.selection.horizons(total):
            early = pairs[(*location, h)]
            u, v = early["optimizer"], full["optimizer"]
            both = u is not None and v is not None
            base = dict(zip(_BASE, key)) | dict(
                selection_horizon=h,
                early_pair_id=early["pair_id"],
                full_pair_id=full["pair_id"],
                early_optimizer=u,
                full_optimizer=v,
                early_candidate_id=early["candidate_id"],
                full_candidate_id=full["candidate_id"],
                same_method=u == v if both else None,
                same_pair=u == v and early["candidate_id"] == full["candidate_id"] if both else None,
            )
            samples = []
            for seed in cfg.experiment.seeds.confirm:

                def quality(role: str, k: int, opt: str | None, choice: Row | None) -> float | None:
                    row = lookup.get((role, k, opt, seed))
                    if not row or not choice or row["status"] != "completed":
                        return None
                    if any(row[field] != choice[field] for field in ("candidate_id", "selection_id")):
                        raise ValueError(f"Assignment differs from pretest decision for {key}, {role}, {opt}, {seed}")
                    return row["accuracy_pct"]

                p_u = quality("early_full", h, u, early)
                f_v = quality("full_full", total, v, full)
                f_u = quality("full_full", total, u, full["methods"].get(u))
                reason = early["reason"] or full["reason"]
                loss = method = tuning = None
                if p_u is not None and f_v is not None:
                    loss = f_v - p_u
                    if f_u is not None:
                        method, tuning = f_v - f_u, f_u - p_u
                else:
                    reason = reason or "missing_comparison"
                samples.append(
                    dict(
                        **base,
                        confirm_seed=seed,
                        early_full_pct=p_u,
                        full_full_pct=f_v,
                        full_within_early_method_pct=f_u,
                        pair_loss_pp=loss,
                        method_gap_pp=method,
                        tuning_gap_pp=tuning,
                        reason=reason,
                    )
                )
            tables["pair_comparisons"].extend(samples)
            valid = [s for s in samples if s["pair_loss_pp"] is not None]
            decomposed = [s for s in valid if s["method_gap_pp"] is not None]
            summary = dict(
                **base,
                expected=len(samples),
                n=len(valid),
                complete=len(valid) == len(samples),
                common_seeds=canonical([s["confirm_seed"] for s in valid]),
                decomposition_n=len(decomposed),
                decomposition_seeds=canonical([s["confirm_seed"] for s in decomposed]),
                reason=None
                if len(valid) == len(samples)
                else early["reason"] or full["reason"] or "missing_comparison",
                early_test_leaders=canonical([r["optimizer"] for r in boards[(*key, "early_early", h)]]),
                full_test_leaders=canonical([r["optimizer"] for r in boards[(*key, "full_full", total)]]),
            )
            for name in ("early_full_pct", "full_full_pct", "pair_loss_pp"):
                stats = _stats([s[name] for s in valid])
                summary.update({name: stats["mean"], name + "_sd": stats["sd"]})
            # Descriptive, two-sided exact sign test on independent confirmation
            # seeds. Repeated roles, test objects and noise replicas are not trials.
            differences = [s["pair_loss_pp"] for s in valid if s["pair_loss_pp"] != 0]
            summary.update(
                pair_loss_ci95_low=stats["ci95_low"],
                pair_loss_ci95_high=stats["ci95_high"],
                sign_n=len(differences),
                sign_p=float(binomtest(sum(d > 0 for d in differences), len(differences)).pvalue)
                if differences
                else None,
            )
            for name in ("pair_loss_pp", "method_gap_pp", "tuning_gap_pp"):
                field = "decomposed_loss_pp" if name == "pair_loss_pp" else name
                summary[field] = mean(s[name] for s in decomposed) if decomposed else None
            tables["pair_summary"].append(summary)


def summarize(
    cfg: EarlySelectionConfig,
    plan_id: str,
    candidates: Sequence[Candidate],
    specs: Sequence[FitSpec],
    curves: Curves,
    results: Sequence[FitResult],
    shortlists: Sequence[Selection],
    selections: Sequence[Selection],
    assignments: Sequence[Assignment],
    snapshots: Sequence[Snapshot],
    evaluations: Sequence[Evaluation],
    completed: Sequence[str],
    expected_tests: Sequence[tuple[str, str]] = (),
    pairs: list[Row] | None = None,
) -> Tables:
    """Builds the tables supported by the completed stages of one plan."""
    tables: Tables = defaultdict(list)
    by_fit = {f.fit_id: f for f in specs}
    by_id = {r.fit_id: r for r in results}
    for c in candidates:
        row = asdict(c)
        row.update(row.pop("triple"))
        row["draw_order"] = canonical(c.draw_order)
        row.update(json.loads(c.sampled_json))
        tables["candidates"].append(row)
    for f in specs:
        result = by_id.get(f.fit_id)
        curve = curves.get(f.fit_id, ())
        meta = dict(
            **asdict(f.triple),
            fit_id=f.fit_id,
            phase=f.phase,
            train_scenario=f.train_scenario,
            seed=f.seed,
            candidate_id=f.candidate.candidate_id,
        )
        best = score_prefix(curve, len(curve))
        timing = result.timings if result else {}
        tables["runs"].append(
            dict(
                **meta,
                status=result.status if result else "missing",
                reason=result.reason if result else "missing_fit",
                failed_epoch=result.failed_epoch if result else None,
                last_complete_epoch=len(curve),
                attempt_id=result.attempt_id if result else None,
                best_epoch=best[1] if best else None,
                best_accuracy_pct=best[0] if best else None,
                duration_s=timing.get("duration_s"),
                peak_allocated_bytes=timing.get("peak_allocated_bytes"),
            )
        )
        tables["timings"].append(meta | dict(sorted(timing.items())))
        # Reuse the read-only confusion matrices across the report and the accepted curves.
        tables["epochs"].extend(meta | vars(e) for e in curve)
    for key, group in _group(
        [r for r in tables["runs"] if r["phase"] == "screen"], ("dataset", "model", "optimizer", "train_scenario")
    ).items():
        total = cfg.components.models[key[1]].epochs
        successful = [r for r in group if r["status"] == "completed"]
        for h in cfg.experiment.selection.horizons(total):
            count = sum(r["best_epoch"] <= h for r in successful)
            tables["early_maxima"].append(
                dict(
                    dataset=key[0],
                    model=key[1],
                    optimizer=key[2],
                    train_scenario=key[3],
                    horizon=h,
                    early_maxima=count,
                    successful=len(successful),
                    fraction=count / len(successful) if successful else None,
                    reason=None if successful else "no_complete_runs",
                )
            )
    tables["rank_curves"] = rank_dynamics(specs, curves)
    _decisions(cfg, tables, shortlists, selections, curves)
    tables["snapshots"] = [asdict(s) for s in snapshots]
    snaps = _index(tables["snapshots"], ("fit_id", "requested_horizon"))
    checkpoint_fits = {s.checkpoint_id: by_fit[s.fit_id] for s in snapshots}
    for a in assignments:
        snap = snaps.get((a.fit_id, a.snapshot_horizon), {})
        tables["assignments"].append(
            dict(
                **asdict(by_fit[a.fit_id].triple),
                **asdict(a),
                checkpoint_id=snap.get("checkpoint_id"),
                best_epoch=snap.get("best_epoch"),
                status="completed" if snap else "missing_snapshot",
            )
        )
    for test in evaluations:
        spec = checkpoint_fits[test.checkpoint_id]
        tables["evaluations"].append(
            dict(
                **vars(test),
                **asdict(spec.triple),
                phase="evaluate",
                fit_id=spec.fit_id,
                train_scenario=spec.train_scenario,
                seed=spec.seed,
            )
        )
    jobs = tables["runs"] + tables["evaluations"]
    received = {(t.checkpoint_id, t.evaluation_id) for t in evaluations}
    for cid, eid in sorted(set(expected_tests) - received):
        spec = checkpoint_fits[cid]
        jobs.append(
            dict(
                **asdict(spec.triple),
                phase="evaluate",
                fit_id=spec.fit_id,
                train_scenario=spec.train_scenario,
                seed=spec.seed,
                checkpoint_id=cid,
                evaluation_id=eid,
                status="missing_evaluation",
                reason="missing_evaluation",
                duration_s=None,
            )
        )
    slots = _decision_slots(cfg, shortlists, selections, completed)
    if "confirm" in completed or "evaluate" in completed:
        confirm = _matrix(cfg, tables, "evaluate" in completed)
        if "confirm" in completed:
            slots.extend(confirm)
    if "evaluate" in completed:
        slots.extend(tables["matrix"])
    for table, fields in (
        ("stage_summary", ("phase",)),
        ("coverage", ("phase", "dataset", "model", "optimizer", "train_scenario")),
        ("optimizer_summary", ("phase", "optimizer")),
    ):
        physical, logical = _group(jobs, fields), _group(slots, fields)
        if table == "stage_summary":
            keys = [(phase,) for phase in ("screen", "recheck", "confirm", "evaluate")]
        else:
            keys = list(dict.fromkeys([*physical, *logical]))
        for key in keys:
            phase = key[0]
            coverage = _coverage(phase, physical[key], logical[key], phase in cfg.experiment.stages, phase in completed)
            tables[table].append(dict(zip(fields, key)) | coverage)
    tables["failures"] = [r for r in jobs if r["status"] != "completed"]
    if "evaluate" in completed:
        _paired(cfg, tables)
        _leaderboard(cfg, tables)
    if "recheck" in completed:
        _pair_results(cfg, tables, pairs)
    for rows in tables.values():
        for row in rows:
            row["plan_id"] = plan_id
    return dict(tables)


def _analysis_inputs(root: Path, folder: Path, index: StageIndex, records: StageResults, epsilon: float) -> Row:
    """Bind the calculation to the verified raw files, including unavailable test pairs."""
    sources = (
        "experiment/report",
        "experiment/metrics",
        "experiment/predictions",
        "training/evaluate",
        "experiment/selection",
        "experiment/plan",
        "experiment/store",
        "config",
        "components",
        "types",
        "utils",
    )
    versions: Row = dict(
        python=platform.python_version(),
        packages={p: version(p) for p in ("numpy", "pandas", "scipy", "pyarrow", "pydantic")},
        sources={s: checksum(ROOT / "src" / f"{s}.py") for s in sources},
    )
    for module in ("early_selection", "windows"):
        versions["sources"][f"scripts/analysis/{module}"] = checksum(Path(__file__).with_name(f"{module}.py"))
    files: dict[str, str | None] = {}
    if "recheck" in index.completed:
        pairs_path = folder / "pairs.json"
        files[str(pairs_path.relative_to(root))] = checksum(pairs_path) if pairs_path.exists() else None
    for fid, aid in index.attempts.items():
        meta = accepted_metadata(root, fid, aid)
        if not meta:
            raise ValueError(f"Missing accepted attempt {fid}/{aid}")
        # Storage overhead is published in measurement_coverage, alongside verified row counts.
        for name, sha in meta["files"].items():
            if not name.endswith(".pt"):
                files[f"fits/{fid}/{aid}/{name}"] = sha
    for test in records.tests:
        if test.prediction_hash:
            files[f"tests/{test.checkpoint_id}/{test.evaluation_id}.predictions.parquet"] = test.prediction_hash
    received = {(t.checkpoint_id, t.evaluation_id) for t in records.tests}
    for cid, eid in index.tests:
        key = f"tests/{cid}/{eid}.parquet"
        files[key] = read_json((root / key).with_suffix(".json")) if (cid, eid) in received else None
    return dict(
        plan_id=folder.name,
        index_hash=digest(index),
        analysis_versions=versions,
        training_versions_hash=checksum(folder / "versions.json"),
        cosine_epsilon=epsilon,
        results=files,
    )


def _rank_chart(path: Path, rows: list[Row]) -> None:
    """Draw the existing Spearman series without a browser or plotting dependencies."""
    groups = _group(rows, ("dataset", "model", "optimizer", "source_scenario"))
    if not groups:
        return
    total = max(r["reference_epoch"] for r in rows)
    left = max(332, 24 + 8 * max(len(" / ".join(k)) for k in groups))
    width, height = max(580, left + 8 + total * 26), 85 + 24 * len(groups)
    rule = "best so far" if rows[0]["score_rule"] == "best_so_far" else "current epoch"
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif" font-size="12">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="12" y="21" font-size="15">Spearman ρ · {rule} vs full · blue +1 / white 0 / red −1 / grey N/A</text>',
        '<text x="12" y="51">Dataset / model / optimizer / noise</text>',
    ]
    for epoch in range(total):
        svg.append(f'<text x="{left + 13 + epoch * 26}" y="51" text-anchor="middle">{epoch+1}</text>')
    for i, (key, values) in enumerate(groups.items()):
        y = 62 + i * 24
        svg.append(f'<text x="12" y="{y+14}">{escape(" / ".join(key))}</text>')
        for row in values:
            rho, epoch = row["rho"], row["epoch"]
            color = "#cbd5e1" if rho is None else "#1764aa" if rho >= 0 else "#bd4137"
            alpha = 1 if rho is None else abs(rho)
            title = escape(str(row["reason"] if rho is None else round(rho, 4)))
            svg.append(
                f'<rect x="{left + (epoch-1)*26}" y="{y}" width="25" height="22" fill="{color}" '
                f'fill-opacity="{alpha}" stroke="#e2e8f0"><title>Epoch {epoch} · {title}</title></rect>'
            )
    path.write_text("\n".join([*svg, "</svg>"]), encoding="utf8")


def _pair_chart(path: Path, rows: list[Row]) -> None:
    """Compare pre-test recommendations on the same confirmation seeds at each horizon."""
    if not rows:
        return
    groups = _group(rows, _BASE)
    horizons = sorted({r["selection_horizon"] for r in rows})
    extent = max([abs(r["pair_loss_pp"]) for r in rows if r["pair_loss_pp"] is not None] or [0.0]) or 1.0
    width = 615 + len(horizons) * 85
    height = 88 + len(groups) * 24
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif" font-size="12">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="12" y="22" font-size="16">Full selection minus early selection at full training (pp)</text>',
        '<text x="12" y="42">Blue favors early selection. Orange favors full selection. * Partial seed coverage.</text>',
        '<text x="12" y="66">Dataset / model / settings source / train → test</text>',
    ]
    for j, h in enumerate(horizons):
        svg.append(f'<text x="{640+j*85}" y="66" text-anchor="middle">Epoch {h}</text>')
    for i, ((dataset, model, train, test, source), group) in enumerate(groups.items()):
        y = 88 + i * 24
        label = f"{dataset} / {model} / {source} / {train} → {test}"
        svg.append(f'<text x="12" y="{y}">{escape(label)}</text>')
        for r in group:
            x = 640 + horizons.index(r["selection_horizon"]) * 85
            value = r["pair_loss_pp"]
            color = "#cbd5e1" if value is None else "#f97316" if value > 0 else "#0ea5e9"
            alpha = 0.3 if value is None else 0.05 + 0.65 * abs(value) / extent
            text = "—" if value is None else f"{value:+.2f}" + ("" if r["complete"] else "*")
            title = f'{r["early_optimizer"]} → {r["full_optimizer"]}, n={r["n"]}/{r["expected"]}'
            svg.append(f'<rect x="{x-41}" y="{y-16}" width="82" height="22" fill="{color}" fill-opacity="{alpha}"/>')
            svg.append(f'<text x="{x}" y="{y}" text-anchor="middle">{text}<title>{escape(title)}</title></text>')
    path.write_text("\n".join([*svg, "</svg>"]), encoding="utf-8")


def _write_diagnostics(
    root: Path, path: Path, index: StageIndex, records: StageResults, plan_id: str, epsilon: float
) -> None:
    """Bound diagnostic export memory even when all search phases have probes."""
    rows = diagnostic_rows(root, index.specs, records.results, epsilon=epsilon)
    schema = pa.schema(
        [
            (k, kind)
            for kind, fields in [
                (
                    pa.string(),
                    (
                        "plan_id",
                        "phase",
                        "dataset",
                        "model",
                        "optimizer",
                        "params_hash",
                        "train_scenario",
                        "scope",
                        "metric",
                        "probe_noise_id",
                        "reason",
                    ),
                ),
                (pa.int64(), ("epoch", "n_requested", "n_seeds", "n_valid_pairs", "n_variance_seeds")),
                (pa.float64(), ("mean", "std_between_seeds", "mean_step_variance")),
            ]
            for k in fields
        ]
    )
    # The long summary repeats the same recipe keys for every scope and epoch.
    # Dictionary-encoded Parquet keeps this table much smaller than a second CSV copy.
    with pq.ParquetWriter(path / "diagnostic_summary.parquet", schema, compression="zstd") as parquet:
        while batch := list(islice(rows, 8192)):
            for row in batch:
                row["plan_id"] = plan_id
            data = pa.Table.from_pylist(batch, schema=schema)
            parquet.write_table(data)


def export(
    cfg: EarlySelectionConfig,
    folder: Path,
    index: StageIndex,
    records: StageResults,
    publish: bool = False,
    *,
    epsilon: float = 1e-12,
) -> Path:
    """Publish an immutable report and retain raw measurements in their accepted attempts."""
    if not np.isfinite(epsilon) or epsilon < 0:
        raise ValueError("cosine epsilon must be finite and nonnegative")
    root = folder.parents[1]
    inputs = _analysis_inputs(root, folder, index, records, epsilon)
    analysis_id = digest(inputs)
    out = root / "exports" / folder.name / analysis_id
    tables = summarize(
        cfg,
        folder.name,
        index.candidates,
        index.specs,
        records.curves,
        records.results,
        index.shortlists,
        index.selections,
        index.assignments,
        records.shots,
        records.tests,
        index.completed,
        index.tests,
        read_pairs(folder, index) if "recheck" in index.completed else None,
    )
    if out.exists():
        manifest = read_json(out / "manifest.json")
        if manifest["analysis_id"] != analysis_id or manifest["inputs"] != inputs:
            raise ValueError(f"Analysis manifest mismatch {out}")
        for name, sha in manifest["sha256"].items():
            if checksum(out / name) != sha:
                raise ValueError(f"Checksum mismatch {out/name}")
    else:
        for name, rows in prediction_tables(root, index, records).items():
            for row in rows:
                row["plan_id"] = folder.name
            tables[name] = rows
        specs = {s.fit_id: s for s in index.specs}
        tables["measurement_coverage"] = [
            dict(measurement_coverage(root, specs[r.fit_id], r), plan_id=folder.name) for r in records.results
        ]
        out.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=out.parent) as temp:
            path = Path(temp)
            from scripts.analysis.windows import write_windows

            _write_diagnostics(root, path, index, records, folder.name, epsilon)
            write_windows(root, path, index, records, cfg)
            for name, rows in tables.items():
                write_table(path / f"{name}.parquet", rows, csv=True)
            _pair_chart(path / "pair_loss.svg", tables.get("pair_summary", []))
            for rule, filename in (("best_so_far", "rank_curves.svg"), ("point", "rank_point.svg")):
                _rank_chart(path / filename, [r for r in tables["rank_curves"] if r["score_rule"] == rule])
            for name in ("resolved_plan.json", "versions.json"):
                (path / name).write_bytes((folder / name).read_bytes())
            save_json(path / "index.json", dict(index=index, checksum=inputs["index_hash"]))
            files = {f.name: checksum(f) for f in path.iterdir()}
            save_json(
                path / "manifest.json",
                dict(
                    plan_id=folder.name,
                    analysis_id=analysis_id,
                    completed=index.completed,
                    inputs=inputs,
                    coverage=tables["stage_summary"],
                    sha256=files,
                ),
            )
            path.rename(out)
    if publish:
        for name in ("shortlists", "selections", "assignments", "rank_curves"):
            choice = root / "choices" / folder.name / f"{name}.parquet"
            if tables.get(name) and not choice.exists():
                write_table(choice, tables[name])
        if cfg.machine.tracking == "mlflow_summary":
            from src.experiment.mlflow_logger import publish as track

            track(out, cfg.experiment.series, tables)
    for row in tables["stage_summary"]:
        if row["status"] in ("incomplete", "blocked"):
            logger.warning(
                "%s %s, missing roles %d/%d (%s)",
                row["phase"],
                row["status"],
                row["roles_missing"],
                row["roles_expected"],
                row["reason"],
            )
    logger.info("Report %s %s", out, index.completed)
    return out


def report(
    root: Path,
    plan_id: str | None = None,
    publish: bool = False,
    *,
    epsilon: float = 1e-12,
    archived_index: Path | None = None,
) -> Path:
    """Rebuilds one report from indexed attempts without loading models or images."""
    folders = [p.parent for p in (root / "plans").glob("*/index.json") if plan_id is None or p.parent.name == plan_id]
    if len(folders) != 1:
        raise ValueError(f"Expected one completed plan, use --plan-id. Available: {[p.name for p in folders]}")
    folder = folders[0]
    plan = read_json(folder / "resolved_plan.json")
    if plan.pop("plan_id") != folder.name or digest(plan) != folder.name:
        raise ValueError("Plan checksum mismatch")
    cfg = EarlySelectionConfig.model_validate(plan["config"])
    if read_json(folder / "versions.json") != plan["versions"]:
        raise ValueError("Training versions mismatch")
    index = checked_index(archived_index or folder / "index.json")
    records = StageResults()
    for spec in index.specs:
        found = load_accepted_fit(root, spec, weights=False, attempt_id=index.attempts[spec.fit_id])
        if not found or found[0].attempt_id != index.attempts[spec.fit_id]:
            raise ValueError(f"Missing or replaced fit {spec.fit_id}")
        records.add(*found)
    datasets = {s.fit_id: cfg.components.datasets[s.triple.dataset] for s in index.specs}
    by_checkpoint = {s.checkpoint_id: datasets[s.fit_id] for s in records.shots}
    for cid, eid in dict.fromkeys(index.tests):
        test = evaluation(root, cid, eid)
        if test:
            ds = by_checkpoint.get(cid)
            if (
                ds is None
                or test.test_scenario not in cfg.experiment.scenarios
                or test.status == "completed"
                and (test.n != ds.test_size or test.confusion is not None and len(test.confusion) != ds.classes**2)
            ):
                raise ValueError(f"Incorrect test set for {eid}")
            records.tests.append(test)
    return export(cfg, folder, index, records, publish, epsilon=epsilon)
