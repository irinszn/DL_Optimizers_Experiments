"""Opt-in live HTTP test. Run with python -m pytest -s tests/local_mlflow.py."""
import json
import os
import socket
import sqlite3
import subprocess
import sys
import time
from contextlib import closing, contextmanager
from pathlib import Path
from shutil import copytree
from urllib.error import URLError
from urllib.request import urlopen

import mlflow
import pyarrow.parquet as pq
import yaml

from src.config import load_early_selection
from src.experiment.profile import build_smoke_config
from src.experiment.store import read_json
from src.utils import checksum
from tests.series import write_series


@contextmanager
def server(directory, port, env):
    url = f"http://127.0.0.1:{port}"
    log = directory / "server.log"
    command = [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        "1",
        "--backend-store-uri",
        "sqlite:///" + str(directory / "server.db"),
        "--no-serve-artifacts",
        "--default-artifact-root",
        (directory / "artifacts").as_uri(),
    ]
    with log.open("a") as out:
        process = subprocess.Popen(
            command, cwd=directory, env=env, stdout=out, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            deadline = time.monotonic() + 60
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    with urlopen(url + "/health", timeout=1) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    time.sleep(0.2)
            else:
                raise RuntimeError(log.read_text()[-2000:])
            yield mlflow.MlflowClient(tracking_uri=url)
        finally:
            import signal

            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=20)


def verify(root, server_db, client, series):
    index = read_json(next(root.glob("plans/*/index.json")))["index"]
    assert index["completed"] == ["screen", "recheck", "confirm", "evaluate"]
    experiment = client.get_experiment_by_name(series)
    runs = client.search_runs([experiment.experiment_id], max_results=1000)
    assert len(runs) == 1 + len(index["attempts"])
    (parent,) = [r for r in runs if "attempt_id" not in r.data.tags]
    children = {r.data.tags["attempt_id"]: r for r in runs if "attempt_id" in r.data.tags}
    assert set(children) == set(index["attempts"].values())
    assert all(r.info.status == "FINISHED" for r in runs)
    assert parent.data.tags["stage"] == "evaluate"
    assert all(r.data.tags["mlflow.parentRunId"] == parent.info.run_id for r in children.values())
    with closing(sqlite3.connect(server_db)) as db:
        raw = db.execute("SELECT run_uuid,key,step,value,timestamp FROM metrics").fetchall()
    points = {(rid, k, s): (v, t) for rid, k, s, v, t in raw}
    assert len(points) == len(raw)
    with closing(sqlite3.connect(root / "tracking.sqlite")) as db:
        events = db.execute(
            """SELECT r.run_id,e.timestamp,e.payload,e.state FROM events e
            JOIN runs r USING(target,owner)"""
        ).fetchall()
    expected = {}
    for rid, ts, payload, state in events:
        assert state == "sent"
        data = json.loads(payload)
        for k, v in data.get("metrics", {}).items():
            key = (rid, k, data.get("step", 0))
            assert key not in expected
            expected[key] = (v, ts)
    assert points == expected
    shots = {}
    for fid, aid in index["attempts"].items():
        folder = root / "fits" / fid / aid
        rid = children[aid].info.run_id
        for row in pq.read_table(folder / "epochs.parquet").to_pylist():
            for split in ("train", "val"):
                for suffix in (
                    "loss",
                    "loss_sum",
                    "n",
                    "accuracy_pct",
                    "precision_pct",
                    "recall_pct",
                    "macro_f1_pct",
                    "s",
                ):
                    k = f"{split}_{suffix}"
                    assert points[rid, k, row["epoch"]][0] == row[k]
            for group, rate in json.loads(row["lr_json"]).items():
                assert points[rid, "lr/" + group, row["epoch"]][0] == rate
        if (folder / "snapshots.parquet").exists():
            for shot in pq.read_table(folder / "snapshots.parquet").to_pylist():
                shots[shot["checkpoint_id"]] = (rid, shot["best_epoch"])
    scenarios = set()
    for cid, eid in index["tests"]:
        rid, step = shots[cid]
        (row,) = pq.read_table(root / "tests" / cid / f"{eid}.parquet").to_pylist()
        scenarios.add(row["test_scenario"])
        key = f"test/{row['test_scenario']}/{row['test_set_id'][:12]}/"
        for field in ("accuracy_pct", "precision_pct", "recall_pct", "macro_f1_pct", "loss_sum", "n", "duration_s"):
            assert points[rid, key + field, step][0] == row[field]
        assert points[rid, key + "loss", step][0] == row["loss_sum"] / row["n"]
    assert len(scenarios) == 7 and len(index["tests"]) == 7 * len(shots)
    assert len({r.data.params["optimizer"] for r in children.values()}) == 5
    print(
        "verified",
        dict(
            runs=len(runs),
            events=len(events),
            points=len(points),
            checkpoints=len(shots),
            tests=len(index["tests"]),
            test_points=sum(k.startswith("test/") for _, k, _ in points),
            stages={stage: sum(s["phase"] == stage for s in index["specs"]) for stage in index["completed"][:-1]},
        ),
    )
    return points


def test_local_tracking_http(tmp_path, monkeypatch):
    project = Path(__file__).resolve().parents[1]
    work = tmp_path / "work"
    copytree(project / "src", work / "src")
    for name in ("run.py", "uv.lock"):
        (work / name).write_bytes((project / name).read_bytes())
    cfg = write_series(work / "configs")
    small = build_smoke_config(load_early_selection(cfg), work)
    recipe = yaml.safe_load(cfg.read_text())
    series = "local_http_check"
    recipe.update(
        experiment_name=series,
        data=dict(datasets=["synthetic"], root=str(work), num_workers=0),
        search=dict(n_trials=3, top_k=3, recheck_runs=1),
    )
    recipe["models"][0]["epochs"] = 2
    recipe["training"].update(batch_size=3, num_runs=1)
    recipe["selection"]["early_percent"] = [50]
    cfg.write_text(yaml.safe_dump(recipe))
    catalog = cfg.with_name("components.yaml")
    components = yaml.safe_load(catalog.read_text())
    components["datasets"]["synthetic"] = dict(
        small.components.datasets["synthetic"].model_dump(), raw_directory="inputs"
    )
    catalog.write_text(yaml.safe_dump(components))
    root = work / "results" / series / "synthetic"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    for key in list(os.environ):
        if key.startswith("MLFLOW_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("MLFLOW_ENABLE_TELEMETRY", "false")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
    monkeypatch.setenv("MLFLOW_HTTP_REQUEST_TIMEOUT", "5")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    url = f"http://127.0.0.1:{port}"
    cmd = [sys.executable, "run.py", "--config", str(cfg)]
    log = tmp_path / "cli.log"

    def launch():
        with log.open("a") as output:
            return subprocess.Popen(
                cmd, cwd=work, env=dict(env, MLFLOW_TRACKING_URI=url), stdout=output, stderr=subprocess.STDOUT
            )

    def pending():
        with closing(sqlite3.connect(root / "tracking.sqlite")) as db:
            return db.execute("SELECT count(*) FROM events WHERE state!='sent'").fetchone()[0]

    print("checking", url, tmp_path, flush=True)
    job = None
    try:
        with server(tmp_path, port, env) as client:
            with urlopen(url + "/", timeout=5) as response:
                assert response.status == 200 and b"<html" in response.read().lower()
            job = launch()
            deadline = time.monotonic() + 90
            while job.poll() is None and time.monotonic() < deadline:
                experiment = client.get_experiment_by_name(series)
                if experiment:
                    runs = client.search_runs([experiment.experiment_id], max_results=20)
                    live = next((r for r in runs if "train_loss" in r.data.metrics), None)
                    if live:
                        history = client.get_metric_history(live.info.run_id, "train_loss")
                        assert history and min(p.step for p in history) == 1
                        assert not (root / "tests").exists()
                        print("live curve", [(p.step, p.value) for p in history], flush=True)
                        break
                time.sleep(0.2)
            else:
                raise AssertionError(log.read_text()[-1800:])
        with socket.socket() as sock:
            assert sock.connect_ex(("127.0.0.1", port)) != 0
        assert job.wait(timeout=240) == 0, log.read_text()[-1800:]
    finally:
        if job is not None and job.poll() is None:
            job.terminate()
            job.wait(timeout=30)
    assert pending() > 0 and "tracking_pending" in log.read_text()
    assert not (root / "mlflow.db").exists() and not (root / "exports").exists()
    print("server stopped, pending", pending(), flush=True)

    def hashes():
        return {p: checksum(p) for name in ("fits", "tests") for p in (root / name).rglob("*") if p.is_file()}

    before = hashes()
    with server(tmp_path, port, env) as client:
        for i in range(8):
            assert launch().wait(timeout=180) == 0, log.read_text()[-1800:]
            remaining = pending()
            print("resume", i + 1, "pending", remaining, flush=True)
            if remaining == 0:
                break
        assert remaining == 0, log.read_text()[-1800:]
        points = verify(root, tmp_path / "server.db", client, series)
        assert launch().wait(timeout=180) == 0
        assert hashes() == before
        assert not pending() and verify(root, tmp_path / "server.db", client, series) == points
