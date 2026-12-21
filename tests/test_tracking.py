from src.experiment.mlflow_logger import publish
from src.experiment.store import read_json, save_json


def test_pending_and_idempotent_publish(tmp_path, monkeypatch):
    import mlflow

    monkeypatch.chdir(tmp_path)
    output = tmp_path / "export"
    manifest = output / "manifest.json"
    save_json(manifest, dict(plan_id="abc"))
    tables = {"optimizer_summary": [dict(phase="screen", optimizer="lion", completed=4)]}
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    publish(output, "demo", tables)
    receipt = output / "tracking.json"
    assert read_json(receipt)["status"] == "tracking_pending"
    uri = "sqlite:///" + str(tmp_path / "tracking.db")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)

    def unavailable(**kwargs):
        raise ConnectionError("secret")

    with monkeypatch.context() as m:
        m.setattr(mlflow, "MlflowClient", unavailable)
        publish(output, "demo", tables)
        assert read_json(receipt)["error"] == "ConnectionError" and "secret" not in receipt.read_text()
    publish(output, "demo", tables)
    first = read_json(receipt)
    assert first["status"] == "published"
    publish(output, "demo", tables)
    assert first == read_json(receipt)
    save_json(manifest, dict(plan_id="abc", version=2))
    publish(output, "demo", tables)
    assert first["runs"] == read_json(receipt)["runs"]
    client = mlflow.MlflowClient(tracking_uri=uri)
    exp = client.get_experiment_by_name("demo")
    assert len(client.search_runs([exp.experiment_id])) == 2
    assert len(client.get_metric_history(first["runs"]["screen/lion"], "completed")) == 1


def test_publications_are_scoped_by_analysis(tmp_path, monkeypatch):
    import mlflow

    monkeypatch.chdir(tmp_path)
    uri = "sqlite:///" + str(tmp_path / "tracking.db")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    client = mlflow.MlflowClient(tracking_uri=uri)
    for version in ("first", "second"):
        out = tmp_path / "exports" / "plan" / version
        save_json(out / "manifest.json", dict(plan_id="plan", analysis_id=version))
        tables = {"optimizer_summary": [dict(phase="confirm", optimizer="adamw", completed=1)]}
        publish(out, "demo", tables)
        publish(out, "demo", tables)
        assert read_json(out / "tracking.json")["status"] == "published"
    runs = client.search_runs([client.get_experiment_by_name("demo").experiment_id])
    assert len(runs) == 4
    for run in runs:
        tags = run.data.tags
        assert tags["manifest_uri"] == (tmp_path / "exports" / "plan" / tags["analysis_id"] / "manifest.json").as_uri()


def _attempt():
    from src.types import Candidate, FitSpec, Triple

    triple = Triple("synthetic", "simplecnn", "adamw")
    candidate = Candidate(triple, "list", 0, "params", 19, "{}", '{"lr":0.001}', "hash", implementation="adamw")
    return FitSpec(
        "fit",
        "confirm",
        triple,
        candidate,
        "no_noise",
        "split",
        "dataset",
        12,
        2,
        4,
        {},
        dict(device="cpu", workers=0, pin_memory=False, measurement_schema=3),
        {},
        (1, 2),
    )


def _epoch(i, attempt="first"):
    from src.types import EpochRow

    return EpochRow(
        "fit",
        attempt,
        i,
        4,
        1 / i,
        4,
        2,
        0.5,
        50.0,
        0.1,
        "completed",
        i,
        '{"all":0.001}',
        train_accuracy_pct=75.0,
        train_precision_pct=65.0,
        train_recall_pct=70.0,
        train_macro_f1_pct=66.0,
        val_precision_pct=50.0,
        val_recall_pct=50.0,
        val_macro_f1_pct=50.0,
        G=0.1,
        U=0.01,
        relative_step=0.001,
    )


def _read_back(root, series="demo"):
    import mlflow

    client = mlflow.MlflowClient(tracking_uri="sqlite:///" + str(root / "mlflow.db"))
    exp = client.get_experiment_by_name(series)
    return client, client.search_runs([exp.experiment_id])


def test_live_attempt_and_reuse(tmp_path, monkeypatch):
    from dataclasses import asdict
    from time import monotonic, sleep

    from src.experiment.mlflow_logger import Tracking
    from src.experiment.store import StageIndex, StageResults
    from src.types import Evaluation, FitResult, Snapshot

    monkeypatch.setenv("MLFLOW_TRACKING_URI", "sqlite:///" + str(tmp_path / "not_smoke.db"))
    spec = _attempt()
    epochs = [_epoch(1), _epoch(2)]
    result = FitResult(spec.fit_id, "first", "completed", 2, None, None, {"train_s": 0.1}, {})
    shots = [Snapshot("fit", i, 1, "same", "path", "sha") for i in [1, 2]]
    index = StageIndex([], attempts={"fit": "first"}, completed=["screen", "recheck", "confirm", "evaluate"])
    records = StageResults(
        shots=shots,
        tests=[
            Evaluation(f"test{i}", "same", f"dataset{i}", f"noise{i}", 2, 4, 50, 33, 0.01, "completed", loss_sum=3.0)
            for i in range(7)
        ],
    )
    with Tracking(tmp_path, "demo", "plan", smoke=True) as tracking:
        tracking.start(spec, "first")
        for value in (0.25, 0.75):
            tracking.write(
                spec,
                "first",
                "probes",
                [dict(epoch=0, scope="global", probe_noise_id="same", cosine=value, distance=1.0)],
            )
        tracking.write(
            spec,
            "first",
            "paired_validation",
            [dict(epoch=0, probe_noise_id="no_noise", accuracy_pct=50, loss=1, drop_pp=0)],
        )
        tracking.write(spec, "first", "epochs", [asdict(epochs[0])])
        deadline = monotonic() + 30
        while tracking.queue.db.execute("SELECT state FROM events WHERE event='epochs/1'").fetchone()[0] != "sent":
            assert monotonic() < deadline
            sleep(0.02)
        client, runs = _read_back(tmp_path)
        child = next(r for r in runs if r.data.tags.get("train_id"))
        assert child.info.status == "RUNNING"
        assert child.data.metrics["val_accuracy_pct"] == 50
        assert child.data.metrics["panel/same/cosine"] == 0.5
        assert child.data.params["lr"] == "0.001"
        assert child.data.params["phase"] == "confirm"
        assert child.data.params["list_id"] == "list"
        assert child.data.params["draw_index"] == "0"
        assert client.get_metric_history(child.info.run_id, "panel/no_noise/accuracy_pct")[0].step == 0
        tracking.write(spec, "first", "epochs", [asdict(epochs[1])])
        tracking.finish(spec, result, epochs, shots)
        for test in records.tests:
            tracking.evaluation(shots[0], "first", test)
        tracking.stage(index, records)

    with Tracking(tmp_path, "demo", "new_plan", smoke=True) as tracking:
        tracking.finish(spec, result, epochs, shots)
        for test in records.tests:
            tracking.evaluation(shots[1], "first", test)
        tracking.stage(index, records)
    assert not (tmp_path / "not_smoke.db").exists()
    client, runs = _read_back(tmp_path)
    assert len(runs) == 2
    child = next(r for r in runs if r.data.tags.get("train_id"))
    assert child.info.status == "FINISHED"
    parent = next(r for r in runs if not r.data.tags.get("train_id"))
    assert child.data.tags["mlflow.parentRunId"] == parent.info.run_id
    assert len([k for k in child.data.metrics if k.startswith("test/") and k.endswith("accuracy_pct")]) == 7
    assert child.data.metrics["test/noise0/dataset0/loss"] == 0.75
    assert child.info.run_name == "adamw_no_noise_seed_12 (confirm, config 1)"
    assert child.data.tags["train_id"] == spec.fit_id
    assert child.data.metrics["total_train_s"] == 0.1
    assert not any(key.startswith("fit/") for key in child.data.metrics)
    assert child.data.metrics["best_epoch"] == 1
    assert child.data.tags["checkpoint/1"] == "same"
    for metric in (
        "train_loss",
        "val_loss",
        "val_accuracy_pct",
        "train_macro_f1_pct",
        "val_macro_f1_pct",
        "lr/all",
        "G",
        "U",
        "relative_step",
    ):
        points = client.get_metric_history(child.info.run_id, metric)
        assert sorted(p.step for p in points) == [1, 2]
    assert parent.data.tags["latest_plan_id"] == "new_plan"
    assert len(client.get_metric_history(child.info.run_id, "test/noise0/dataset0/loss")) == 1


def test_lost_replies_recovered_without_changing_event_times(tmp_path, monkeypatch, caplog):
    import sqlite3
    from dataclasses import asdict

    import mlflow

    from src.experiment.mlflow_logger import Tracking

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    spec = _attempt()
    client_class = mlflow.MlflowClient
    create_run, log_batch = client_class.create_run, client_class.log_batch

    def lost_creation(self, *args, **kwargs):
        run = create_run(self, *args, **kwargs)
        if "attempt_id" in run.data.tags:
            raise ConnectionError("secret")
        return run

    def lost_write(self, rid, metrics, params, tags, **kwargs):
        if metrics:
            log_batch(self, rid, metrics[:1], params, tags, **kwargs)
            raise ConnectionError("secret")
        return log_batch(self, rid, metrics, params, tags, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(client_class, "create_run", lost_creation)
        with Tracking(tmp_path, "demo", "plan") as tracking:
            tracking.start(spec, "first")
            tracking.write(spec, "first", "epochs", [asdict(_epoch(i)) for i in [1, 2]])
    assert "tracking_pending" in caplog.text
    assert "secret" not in caplog.text
    with monkeypatch.context() as m:
        m.setattr(client_class, "log_batch", lost_write)
        with Tracking(tmp_path, "demo", "plan"):
            pass
    with sqlite3.connect(tmp_path / "tracking.sqlite") as db:
        events = db.execute(
            "SELECT event,timestamp,state FROM events WHERE event LIKE 'epochs/%' ORDER BY id"
        ).fetchall()
    assert len(events) == 2 and events[0][2] == "sending"

    # No new fits. Recover an ambiguous create and an ambiguous metric batch.
    with Tracking(tmp_path, "demo", "plan"):
        pass
    client, runs = _read_back(tmp_path)
    assert len(runs) == 2
    child = next(r for r in runs if r.data.tags.get("train_id"))
    for name in child.data.metrics:
        points = client.get_metric_history(child.info.run_id, name)
        assert sorted((p.step, p.timestamp) for p in points) == [(1, events[0][1]), (2, events[1][1])]


def test_conflicting_history_and_interrupted_attempt(tmp_path, monkeypatch, caplog):
    import sqlite3

    import mlflow

    from src.experiment.mlflow_logger import Tracking
    from src.types import FitResult

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    spec = _attempt()
    log_batch = mlflow.MlflowClient.log_batch

    def conflict(self, rid, metrics, params, tags, **kwargs):
        if metrics:
            self.log_metric(rid, "val_loss", 123, step=1)
            raise ConnectionError("lost reply")
        return log_batch(self, rid, metrics, params, tags, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(mlflow.MlflowClient, "log_batch", conflict)
        with Tracking(tmp_path, "demo", "plan") as tracking:
            tracking.start(spec, "first")
            tracking.write(spec, "first", "epochs", [dict(epoch=1, val_loss=1.0)])
    (tmp_path / "fits" / spec.fit_id / "first.partial").mkdir(parents=True)
    with Tracking(tmp_path, "demo", "plan") as tracking:
        tracking.start(spec, "second")
        tracking.fail(spec, "second", RuntimeError("secret"))
        tracking.start(spec, "third")
        result = FitResult(spec.fit_id, "third", "diverged", 0, 1, "unstable", {}, {"failed_operation": "train"})
        tracking.finish(spec, result, [], [])
        tracking.start(spec, "fourth")
        tracking.fail(spec, "fourth", KeyboardInterrupt())
    assert "history conflict" in caplog.text
    with sqlite3.connect(tmp_path / "tracking.sqlite") as db:
        assert db.execute("SELECT state FROM events WHERE event='epochs/1'").fetchone()[0] == "conflict"
    client, runs = _read_back(tmp_path)
    by_attempt = {r.data.tags.get("attempt_id"): r for r in runs}
    assert by_attempt["first"].data.metrics["val_loss"] == 123
    assert by_attempt["second"].info.status == "FAILED"
    assert by_attempt["second"].data.tags["reason"] == "RuntimeError"
    assert by_attempt["third"].data.tags["status"] == "diverged"
    assert by_attempt["third"].data.tags["failed_epoch"] == "1"
    assert by_attempt["third"].data.tags["failed_operation"] == "train"
    assert by_attempt["fourth"].info.status == "KILLED"
    assert by_attempt["fourth"].data.tags["status"] == "interrupted"


def test_burst_offline_then_drain(tmp_path, monkeypatch):
    from dataclasses import asdict, replace

    import mlflow

    from src.experiment.mlflow_logger import Tracking
    from src.types import FitResult

    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    spec = replace(_attempt(), epochs=30)

    def unavailable(**kwargs):
        raise ConnectionError("offline")

    with monkeypatch.context() as m:
        m.setattr(mlflow, "MlflowClient", unavailable)
        with Tracking(tmp_path, "demo", "plan") as tracking:
            for i in range(5):
                attempt = str(i)
                epochs = [_epoch(j, attempt) for j in range(1, 31)]
                tracking.start(spec, attempt)
                tracking.write(spec, attempt, "epochs", [asdict(e) for e in epochs])
                tracking.finish(spec, FitResult("fit", attempt, "completed", 30, None, None, {}, {}), epochs, [])
            assert tracking.queue.pending(tracking.queue.db) == 161
    with Tracking(tmp_path, "demo", "plan"):
        pass
    client, runs = _read_back(tmp_path)
    assert len(runs) == 6
    for run in runs:
        if "attempt_id" in run.data.tags:
            points = client.get_metric_history(run.info.run_id, "train_loss")
            assert sorted((p.step, p.value) for p in points) == [(j, 1 / j) for j in range(1, 31)]
