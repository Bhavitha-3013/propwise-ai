"""Experiment tracking with MLflow (Stage 4).

Every training run logs its settings (params), scores (metrics) and files
(artifacts) to a small local database, ``mlflow.db`` in the project root.
Later you can open a dashboard that lists and compares every run:

    mlflow ui --backend-store-uri sqlite:///mlflow.db

then open http://127.0.0.1:5000 in your browser.

Why it matters: after dozens of experiments, "which settings gave 11.2%?"
is impossible to answer from memory. MLflow answers it.

MLflow is optional. If it isn't installed, logging is skipped with a
message and everything else still works.
"""
from __future__ import annotations

import contextlib
import logging
import os
import re

from ml import config

TRACKING_URI = f"sqlite:///{(config.PROJECT_ROOT / 'mlflow.db').as_posix()}"
EXPERIMENT = "propwise-ai"

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")   # keep the console tidy

try:
    import mlflow
    logging.getLogger("mlflow").setLevel(logging.WARNING)
    logging.getLogger("alembic").setLevel(logging.WARNING)
except ImportError:          # pragma: no cover
    mlflow = None


def _clean(key: str) -> str:
    """MLflow names allow letters, digits, _ - . space : / only."""
    return re.sub(r"[^\w\-. :/]", "", key).strip()


def _setup():
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)


@contextlib.contextmanager
def run(name: str, params: dict | None = None, tags: dict | None = None):
    """``with tracking.run("LightGBM tuned", params) as log: log(metrics)``"""
    if mlflow is None:
        print(f"[mlflow not installed] skipping tracking for '{name}'")
        yield lambda metrics=None, artifact=None: None
        return
    _setup()
    with mlflow.start_run(run_name=name):
        if params:
            mlflow.log_params({_clean(k): v for k, v in params.items()})
        if tags:
            mlflow.set_tags(tags)

        def log(metrics: dict | None = None, artifact=None):
            if metrics:
                mlflow.log_metrics({_clean(k): float(v) for k, v in metrics.items()})
            if artifact is not None:
                mlflow.log_artifact(str(artifact))
        yield log
