import pytest

from src.config import load_early_selection
from src.experiment.report import summarize
from src.types import Assignment, Candidate, Evaluation, FitSpec, Snapshot, Triple


def test_coursework_and_pair_choice():
    cfg = load_early_selection("configs/example_config.yaml")
    exp = cfg.experiment
    exp.matrix.optimizers = ["adamw", "lion"]
    exp.selection.parameter_source = ["clean"]
    exp.selection.early_shortlist_sizes = [1]
    exp.selection.early_percent = [10]
    exp.seeds.confirm = [1201]
    candidates = []
    fits = []
    assignments = []
    snapshots = []
    tests = []
    noise = "gaussian_0.04"
    for opt in exp.matrix.optimizers:
        t = Triple("cifar10", "simplecnn", opt)
        c = Candidate(t, "l", 0, opt, 1, "{}", "{}", opt)
        candidates.append(c)
        for q in exp.scenarios:
            for role, score in zip(
                ("early_early", "early_full", "full_full"), [90, 81, 83] if opt == "adamw" else [80, 84, 85]
            ):
                fid = opt + q + role
                h = 3 if role == "early_early" else 30
                fits.append(FitSpec(fid, "confirm", t, c, q, "s", "d", 1201, 30, 2, {}, {}, {}))
                assignments.append(
                    Assignment(
                        "i", "clean", "no_noise", q, role, 30 if role == "full_full" else 3, 1, h, 1201, opt, fid
                    )
                )
                snapshots.append(Snapshot(fid, h, 1, fid, "file", "hash"))
                for r in exp.scenarios:
                    v = score
                    if role == "early_early" and r == noise and opt == "adamw":
                        v = 70 if q == "no_noise" else 82
                    tests.append(Evaluation(fid + r, fid, r, r, v, 100, float(v), float(v), 1.0, "completed"))

    def report():
        return summarize(cfg, "p", candidates, fits, {}, [], [], [], assignments, snapshots, tests, ["evaluate"])

    rows = report()
    assert report() == rows
    assert len(rows["matrix"]) == 49 * 6
    for table, loss in (("coursework_1", 8), ("coursework_2", 20)):
        subset = [r for r in rows[table] if r["optimizer"] == "adamw" and r["comparison"] == "early_early"]
        assert len(subset) == 7
        row = next(r for r in subset if r["test_scenario"] == noise)
        assert row["clean_loss_pp"] == loss
        if table == "coursework_1":
            assert row["transfer_pp"] == 12
    leader = rows["early_leaders"][0]
    assert leader["optimizer"] == "adamw" and leader["pair_loss_pp"] == 4
    assert all(r["sd"] is None for r in rows["leaderboard"])
    tests.pop()
    assert sum(r["status"] == "missing_evaluation" for r in report()["matrix"]) == 1
    tests.append(tests[0])
    with pytest.raises(ValueError, match="duplicate"):
        report()


def test_common_seed_ties_and_negative_paired_gaps():
    from collections import defaultdict

    from src.experiment.report import _leaderboard, _paired

    cfg = load_early_selection("configs/example_config.yaml")
    exp = cfg.experiment
    exp.seeds.confirm = [1, 2, 3]
    tables = defaultdict(list)
    for opt, values in [("adamw", [0, 90, None]), ("lion", [None, 90, 90])]:
        for role, h, delta in [("early_early", 2, 0), ("early_full", 2, 1), ("full_full", 30, 0)]:
            for seed, v in enumerate(values, 1):
                tables["matrix"].append(
                    dict(
                        dataset="d",
                        model="simplecnn",
                        optimizer=opt,
                        candidate_id=opt,
                        selection_id=opt,
                        parameter_source="clean",
                        train_scenario="no_noise",
                        test_scenario="no_noise",
                        comparison=role,
                        selection_horizon=h,
                        shortlist_size=1,
                        confirm_seed=seed,
                        accuracy_pct=v + delta if v is not None else None,
                        macro_f1_pct=v,
                        status="completed" if v is not None else "missing_evaluation",
                    )
                )
    _paired(cfg, tables)
    _leaderboard(cfg, tables)
    assert all(
        r["rank"] == 1 and r["n"] == 1 and r["common_seeds"] == "[2]" and not r["complete"]
        for r in tables["leaderboard"]
    )
    assert len(tables["early_leaders"]) == 2 and all(r["pair_loss_pp"] == -1 for r in tables["early_leaders"])
    assert all(
        r["early_loss_pp_mean"] == -1 and r["early_loss_pp_n"] == 2
        for r in tables["matrix_summary"]
        if r["comparison"] == "early_full"
    )


def _two_method_report(counts, *, missing=(), reverse=False):
    """Build a single test cell with real integer counts and three comparable roles."""
    cfg = load_early_selection("configs/example_config.yaml")
    exp = cfg.experiment
    exp.matrix.optimizers = list(counts)
    exp.scenarios = {"no_noise": exp.scenarios["no_noise"]}
    exp.selection.parameter_source = ["clean"]
    exp.selection.early_shortlist_sizes = [1]
    exp.selection.early_percent = [10]
    exp.seeds.confirm = [3, 2, 1] if reverse else [1, 2, 3]
    fits, assignments, snapshots, evaluations = [], [], [], []
    for opt, observations in counts.items():
        triple = Triple("cifar10", "simplecnn", opt)
        candidate = Candidate(triple, "list", 0, opt, 1, "{}", "{}", opt)
        for role in ("early_early", "early_full", "full_full"):
            for seed in exp.seeds.confirm:
                fid = f"{opt}-{role}-{seed}"
                h = 3 if role == "early_early" else 30
                fits.append(FitSpec(fid, "confirm", triple, candidate, "no_noise", "s", "d", seed, 30, 2, {}, {}, {}))
                assignments.append(
                    Assignment(
                        "i",
                        "clean",
                        "no_noise",
                        "no_noise",
                        role,
                        30 if role == "full_full" else 3,
                        1,
                        h,
                        seed,
                        opt,
                        fid,
                    )
                )
                snapshots.append(Snapshot(fid, h, 1, fid, "file", "hash"))
                if (opt, role, seed) in missing:
                    continue
                correct, n = observations[seed - 1]
                pct = 100 * correct / n
                evaluations.append(Evaluation(fid, fid, "test", "no_noise", correct, n, pct, pct, 1.0, "completed"))
    return summarize(cfg, "p", [], fits, {}, [], [], [], assignments, snapshots, evaluations, ["evaluate"])


@pytest.mark.parametrize("role", ["early_early", "early_full", "full_full"])
def test_leader_comparison_requires_same_methods(role):
    counts = {"adamw": [(75, 100)] * 3, "lion": [(85, 100)] * 3}
    missing = {("lion", role, seed) for seed in (1, 2, 3)}
    (leader,) = _two_method_report(counts, missing=missing)["early_leaders"]
    assert leader["same_leader"] is None
    assert leader["pair_loss_pp"] is None
    assert leader["reason"] == "different_method_coverage"


def test_leader_comparison_requires_same_seeds():
    counts = {"adamw": [(75, 100)] * 3, "lion": [(85, 100)] * 3}
    (leader,) = _two_method_report(counts, missing={("lion", "full_full", 2)})["early_leaders"]
    assert leader["reason"] == "different_seed_coverage"
    assert leader["same_leader"] is None and leader["pair_loss_pp"] is None


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("extra", [0, 1])
def test_leaderboard_counts_exact_ties_and_one_answer(extra, reverse):
    counts = {
        "adamw": [(n, 4744) for n in (3518 + extra, 3561, 3597)],
        "lion": [(n, 4744) for n in (3540, 3561, 3575)],
    }
    tables = _two_method_report(counts, reverse=reverse)
    for row in tables["leaderboard"]:
        behind = row["optimizer"] == "lion" and extra
        assert row["rank"] == (2 if behind else 1)
        assert row["gap_pp"] == (pytest.approx(100 / (4744 * 3)) if behind else 0)
    assert len(tables["early_leaders"]) == (1 if extra else 2)
    assert all(r["same_leader"] and r["pair_loss_pp"] == 0 for r in tables["early_leaders"])
    assert all((r["correct"], r["n"]) == counts[r["optimizer"]][r["confirm_seed"] - 1] for r in tables["matrix"])


def test_leaderboard_unequal_sample_sizes_weight_seeds_equally():
    counts = {"adamw": [(1, 2), (1, 1), (10, 100)], "lion": [(5, 10)] * 3}
    tables = _two_method_report(counts)
    assert all(
        r["rank"] == 1 and r["mean"] == pytest.approx(160 / 3)
        for r in tables["leaderboard"]
        if r["optimizer"] == "adamw"
    )


def _coverage_report(*, failed=(), late=False, disabled=False, numerical=False, multi=False):
    """Run the actual planner over tiny deterministic curves, sharing each checkpoint across roles."""
    from src.experiment.plan import plan_confirm, plan_evaluation, plan_recheck, plan_screen
    from src.experiment.selection import make_shortlists, select, select_pairs
    from src.experiment.store import StageIndex
    from src.types import EpochRow, FitResult

    cfg = load_early_selection("configs/example_config.yaml")
    exp = cfg.experiment
    exp.stages = ["screen"] if disabled else ["screen", "recheck", "confirm", "evaluate"]
    exp.matrix.optimizers = ["adamw", "lion"]
    exp.scenarios = {"no_noise": exp.scenarios["no_noise"]}
    exp.search.candidates_per_triple = exp.selection.recheck_top = 3
    exp.selection.early_percent = [50]
    exp.seeds.confirm = [1201]
    cfg.components.models["simplecnn"].epochs = 2
    if multi:
        exp.matrix.datasets = ["cifar10", "cifar100", "svhn", "gtsrb"]
        exp.matrix.models = ["simplecnn", "resnet18"]
        cfg.components.models["resnet18"] = cfg.components.models["simplecnn"].model_copy(
            update={"implementation": "ResNet18", "epochs": 4}
        )
    candidates = [
        Candidate(Triple(ds, model, opt), "l", i, f"{ds}-{model}-{opt}-{i}", 1, "{}", "{}", opt + str(i))
        for ds in exp.matrix.datasets
        for model in exp.matrix.models
        for opt in exp.matrix.optimizers
        for i in range(3)
    ]

    def factory(phase, c, q, seed):
        fid = f"{phase}-{c.candidate_id}-{seed}"
        return FitSpec(
            fid, phase, c.triple, c, q, "s", "d", seed, cfg.components.models[c.triple.model].epochs, 2, {}, {}, {}
        )

    curves = {}
    fits, results, snapshots = [], [], []

    def run(jobs):
        for f in jobs:
            fits.append(f)
            end = f.epochs
            if f.phase == "screen" and f.triple.optimizer in failed:
                end = 0
            elif late and f.phase == "confirm" and f.triple.optimizer == "lion":
                end = 1
            curves[f.fit_id] = [
                EpochRow(f.fit_id, "a", i, 2, 1.0, 2, 1, 1.0, 50.0, 1.0, "completed") for i in range(1, end + 1)
            ]
            results.append(
                FitResult(
                    f.fit_id,
                    "a",
                    "completed" if end == f.epochs else "diverged",
                    end,
                    None if end == f.epochs else end + 1,
                    None if end == f.epochs else "nonfinite",
                    {},
                    {},
                )
            )
            for h in f.requested_horizons:
                if h <= end:
                    snapshots.append(Snapshot(f.fit_id, h, 1, f.fit_id, "p", "hash", 50.0))

    run(plan_screen(cfg, candidates, factory))
    short = make_shortlists(cfg, fits, curves)
    decisions, assignments, tests = [], [], []
    if not disabled:
        run(plan_recheck(cfg, candidates, factory, short))
        decisions = select(cfg, short, fits, curves)
        confirm, assignments = plan_confirm(cfg, candidates, factory, decisions)
        run(confirm)
        for shot, q in plan_evaluation(assignments, snapshots, exp.scenarios):
            bad = numerical and "lion" in shot.fit_id
            value = None if bad else 50.0
            tests.append(
                Evaluation(
                    shot.checkpoint_id,
                    shot.checkpoint_id,
                    "test",
                    q,
                    None if bad else 1,
                    2,
                    value,
                    value,
                    1.0,
                    "diverged" if bad else "completed",
                    reason="nonfinite_logits" if bad else None,
                )
            )
    pairs = select_pairs(cfg, StageIndex(candidates, specs=fits, selections=decisions), curves) if multi else None
    tables = summarize(
        cfg,
        "p",
        candidates,
        fits,
        curves,
        results,
        short,
        decisions,
        assignments,
        snapshots,
        tests,
        exp.stages,
        pairs=pairs,
    )
    return {r["phase"]: r for r in tables["stage_summary"]}, tables


def test_all_screen_failed_blocks_requested_stages():
    phases, tables = _coverage_report(failed=("adamw", "lion"))
    assert phases["screen"]["status"] == "incomplete" and phases["screen"]["diverged"] == 6
    for name in ("recheck", "confirm", "evaluate"):
        row = phases[name]
        assert row["status"] == "blocked" and row["reason"]
        assert row["jobs"] == row["roles_completed"] == 0 and row["roles_missing"] == row["roles_expected"] > 0
    assert phases["evaluate"]["roles_missing"] == len(tables["matrix"]) == 16
    assert all(r["status"] == "no_selection" for r in tables["matrix"])


def test_disabled_stages_are_distinct():
    phases, tables = _coverage_report(disabled=True)
    for name in ("recheck", "confirm", "evaluate"):
        assert phases[name]["status"] == "unavailable" and phases[name]["reason"] == "stage_disabled"
    assert "matrix" not in tables


def test_missing_method_reduces_logical_coverage_without_physical_failures():
    phases, tables = _coverage_report(failed=("lion",))
    for phase in ("recheck", "confirm", "evaluate"):
        row = phases[phase]
        assert row["status"] == "incomplete" and row["reason"] == "no_selection"
        assert row["completed"] == row["jobs"] > 0 and row["failed"] == 0
        assert row["roles_completed"] == row["roles_missing"] > 0
        lost = next(r for r in tables["optimizer_summary"] if r["optimizer"] == "lion" and r["phase"] == phase)
        assert lost["status"] == "blocked" and lost["roles_completed"] == 0
    assert all(r["same_leader"] is None for r in tables["early_leaders"])


def test_late_divergence_preserves_early_roles_only():
    phases, tables = _coverage_report(late=True)
    for phase in ("confirm", "evaluate"):
        row = phases[phase]
        assert row["status"] == "incomplete" and row["reason"] == "missing_snapshot"
        assert (row["roles_expected"], row["roles_completed"], row["roles_missing"]) == (16, 10, 6)
    assert phases["confirm"]["diverged"] == 1 and phases["evaluate"]["failed"] == 0
    assert all(r["status"] == "completed" for r in tables["matrix"] if r["comparison"] == "early_early")


def test_complete_repeat_distinguishes_jobs_from_roles():
    phases, tables = _coverage_report()
    assert _coverage_report() == (phases, tables)
    assert all(r["status"] == "completed" and r["roles_missing"] == 0 for r in phases.values())
    assert phases["evaluate"]["completed"] == 2 and phases["evaluate"]["roles_completed"] == 16


def test_numerical_evaluation_is_received_but_not_covered():
    phases, tables = _coverage_report(numerical=True)
    row = phases["evaluate"]
    assert row["status"] == "incomplete" and row["reason"] == "diverged"
    assert row["received"] == 2 and row["diverged"] == 1 and row["missing"] == 0
    assert row["roles_missing"] == 8
    assert all(
        r["reason"] == "nonfinite_logits" and r["accuracy_pct"] is None
        for r in tables["matrix"]
        if r["optimizer"] == "lion"
    )
    assert all(r["accuracy_pct_n"] == 0 for r in tables["matrix_summary"] if r["optimizer"] == "lion")
    assert all(r["rank"] is None for r in tables["leaderboard"] if r["optimizer"] == "lion")


def test_pair_decomposition_uses_only_common_seeds_and_exact_roles():
    from collections import defaultdict

    from src.experiment.report import _pair_results

    cfg = load_early_selection("configs/example_config.yaml")
    exp = cfg.experiment
    exp.seeds.confirm = [1, 2, 3]
    exp.selection.early_percent = [10]
    fields = dict(dataset="d", model="simplecnn", parameter_source="clean")
    decisions = []
    for h, leader in ((3, "adamw"), (30, "lion")):
        methods = {
            opt: dict(candidate_id=f"{opt}-{h}", selection_id=f"best-{opt}-{h}", peaks=[], reason=None)
            for opt in ("adamw", "lion")
        }
        decisions.append(
            dict(
                **fields,
                source_scenario="no_noise",
                selection_horizon=h,
                optimizer=leader,
                methods=methods,
                leaders=[leader],
                pair_id=str(h),
                candidate_id=methods[leader]["candidate_id"],
                selection_id=methods[leader]["selection_id"],
                reason=None,
            )
        )
    matrix = []
    for role, method, values in (
        ("early_full", "adamw", [85, 80, 80]),
        ("full_full", "lion", [81, 78, None]),
        ("full_full", "adamw", [83, None, 80]),
    ):
        h = 3 if role == "early_full" else 30
        for seed, value in enumerate(values, 1):
            matrix.append(
                dict(
                    **fields,
                    train_scenario="gaussian_0.04",
                    test_scenario="no_noise",
                    comparison=role,
                    selection_horizon=h,
                    optimizer=method,
                    shortlist_size=1,
                    confirm_seed=seed,
                    candidate_id=f"{method}-{h}",
                    selection_id=f"best-{method}-{h}",
                    status="completed" if value else "missing_evaluation",
                    accuracy_pct=value,
                )
            )
    tables = defaultdict(list, matrix=matrix)
    _pair_results(cfg, tables, decisions)
    (row,) = tables["pair_summary"]
    assert row["n"] == 2 and row["common_seeds"] == "[1,2]" and not row["complete"]
    assert row["pair_loss_pp"] == -3
    assert row["decomposition_n"] == 1 and row["decomposition_seeds"] == "[1]"
    assert row["decomposed_loss_pp"] == -4 and row["method_gap_pp"] == row["tuning_gap_pp"] == -2
    matrix[0]["candidate_id"] = "another-candidate"
    with pytest.raises(ValueError, match="Assignment differs"):
        _pair_results(cfg, tables, decisions)


def test_mixed_horizons_and_repeated_checkpoints_in_one_report(tmp_path):
    from xml.etree import ElementTree

    from src.experiment.report import _pair_chart, _rank_chart

    # Epoch 2 is the final budget in one model and the early budget in the other.
    phases, tables = _coverage_report(multi=True)
    assert phases["evaluate"]["completed"] == 8 * 2
    assert phases["evaluate"]["roles_completed"] == 8 * 16
    assert all(r["status"] == "completed" for r in phases.values())
    assert len({r["pair_id"] for r in tables["pair_decisions"]}) == 8 * 2 * 2
    assert len(tables["pair_summary"]) == 8 * 2
    for row in tables["pair_summary"]:
        assert row["selection_horizon"] == (2 if row["model"] == "resnet18" else 1)
        assert row["complete"] and row["pair_loss_pp"] == 0
        assert row["early_candidate_id"].startswith(f"{row['dataset']}-{row['model']}-")
    ranks = [r for r in tables["rank_curves"] if r["score_rule"] == "point"]
    assert len(ranks) == 4 * (2 + 4) * 2
    for row in ranks:
        assert row["reference_epoch"] == (4 if row["model"] == "resnet18" else 2)
    for chart, rows in ((_rank_chart, ranks), (_pair_chart, tables["pair_summary"])):
        path = tmp_path / "chart.svg"
        chart(path, rows)
        cells = ElementTree.parse(path).findall(".//{*}rect")[1:]
        assert len({(r.get("x"), r.get("y")) for r in cells}) == len(cells) == len(rows)
