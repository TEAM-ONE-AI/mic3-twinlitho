#!/usr/bin/env python3
"""Copy finished MLflow runs from local stores (e.g. SQLite files rsynced from a cluster) into another server.

Runs on a cluster without access to the MLflow server log to one SQLite store per job; after copying the
stores and their artifact directory here, this re-creates each run on the target server: experiment (by name),
run name, tags, parameters, the full history of every metric (steps and timestamps kept), artifacts, status and
times. Each copy is tagged ``imported_from`` with the source run ID, and runs already copied are skipped.

    rsync -a cluster:work/mlflow/ outputs/cluster_mlflow/       # the *.db stores
    rsync -a cluster:work/pinns/mlruns/ outputs/cluster_mlruns/ # their artifacts
    python import_mlflow_runs.py outputs/cluster_mlflow/scalar-converge-v1/*.db \\
        --artifact-root /cluster/work/pinns/mlruns=outputs/cluster_mlruns --target http://localhost:5000
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mlflow import MlflowClient
from mlflow.entities import Metric, Param

BATCH = 1000


def local_artifacts(uri: str, roots: list[tuple[str, str]]) -> Path | None:
    """The local directory holding a source run's artifacts, after replacing a cluster prefix."""
    path = uri.removeprefix("file://")
    for old, new in roots:
        if path.startswith(old):
            path = new + path[len(old) :]
    return Path(path) if Path(path).is_dir() else None


def copy_run(
    source: MlflowClient, target: MlflowClient, run, roots, imported: set[str], unfinished=False
) -> str:
    if run.info.run_id in imported:
        return "skipped (already imported)"
    status, end_time = run.info.status, run.info.end_time
    if status != "FINISHED":
        if not (unfinished and status == "RUNNING"):
            return f"skipped ({status})"
        # killed without closing its run (e.g. a Slurm time limit): KILLED, ended at its last metric
        status = "KILLED"
        end_time = max((m.timestamp for k in run.data.metrics
                        for m in source.get_metric_history(run.info.run_id, k)), default=None)  # fmt: skip
    name = source.get_experiment(run.info.experiment_id).name
    experiment = target.get_experiment_by_name(name)
    experiment_id = experiment.experiment_id if experiment else target.create_experiment(name)
    tags = {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.log-model")}
    tags["imported_from"] = run.info.run_id
    copy = target.create_run(
        experiment_id, start_time=run.info.start_time, tags=tags, run_name=run.info.run_name
    )
    run_id = copy.info.run_id
    params = [Param(k, v) for k, v in run.data.params.items()]
    for i in range(0, len(params), 100):
        target.log_batch(run_id, params=params[i : i + 100])
    for key in run.data.metrics:
        history = [
            Metric(key, m.value, m.timestamp, m.step)
            for m in source.get_metric_history(run.info.run_id, key)
        ]
        for i in range(0, len(history), BATCH):
            target.log_batch(run_id, metrics=history[i : i + BATCH])
    folder = local_artifacts(run.info.artifact_uri, roots)
    if folder is not None:
        target.log_artifacts(run_id, str(folder))
    target.set_terminated(run_id, status=status, end_time=end_time)
    return f"copied to {run_id}" + ("" if folder else " (no artifacts found)")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("stores", nargs="+", type=Path, help="SQLite files of the source stores")
    parser.add_argument("--target", default="http://localhost:5000")
    parser.add_argument("--artifact-root", action="append", default=[], metavar="OLD=NEW",
                        help="replace the cluster path prefix OLD of the artifact URIs by the local NEW")  # fmt: skip
    parser.add_argument("--unfinished", action="store_true",
                        help="also copy runs left RUNNING (killed by a time limit), as KILLED")  # fmt: skip
    args = parser.parse_args()
    roots = [tuple(item.split("=", 1)) for item in args.artifact_root]
    target = MlflowClient(args.target)
    experiments = target.search_experiments()
    imported = {
        run.data.tags["imported_from"]
        for run in target.search_runs([e.experiment_id for e in experiments], "tags.imported_from LIKE '%'", max_results=50000)
    } if experiments else set()  # fmt: skip
    for store in args.stores:
        source = MlflowClient(f"sqlite:///{store.resolve()}")
        ids = [e.experiment_id for e in source.search_experiments()]
        for run in source.search_runs(ids, max_results=50000):
            print(
                f"{store.name}: {run.info.run_name}: {copy_run(source, target, run, roots, imported, args.unfinished)}",
                flush=True,
            )


if __name__ == "__main__":
    main()
