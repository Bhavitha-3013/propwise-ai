"""Build every trained model on THIS computer, in one command.

    python -m ml.build_models            build anything missing or out of date (5-10 min)
    python -m ml.build_models --force    rebuild everything
    python -m ml.build_models --check    only report whether the saved models fit this computer

Why this exists: a saved model (.joblib) is a "pickle", a snapshot of Python objects.
Pickles only load reliably with the SAME library versions that wrote them. XGBoost in
particular refuses a model written by a different version ("input stream corrupted").
So the project does not ship model files. Each computer trains its own, and
models/versions.json records which library versions they were built with. The API checks
that file at startup and rebuilds automatically when it doesn't match.

Steps (same as running the stage scripts by hand, in order):
    ml.make_dataset  ->  ml.train_advanced  ->  ml.intervals  ->  ml.segmentation
Tuning (ml.tune) is NOT re-run: the tuned settings in models/best_params.json are reused.
"""
from __future__ import annotations

import argparse
import json
import logging
import platform
import time
from importlib.metadata import version

from ml import config

log = logging.getLogger("propwise.build")

VERSIONS_FILE = config.MODELS_DIR / "versions.json"
# Libraries whose objects end up inside the saved models
PICKLED_LIBS = ["scikit-learn", "xgboost", "lightgbm", "numpy", "pandas", "scipy", "joblib"]


def model_files():
    from ml.intervals import INTERVAL_FILE
    from ml.segmentation import SEGMENT_FILE
    from ml.train_advanced import MODEL_CARD, MODEL_FILE
    return [MODEL_FILE, MODEL_CARD, INTERVAL_FILE, SEGMENT_FILE]


def current_versions() -> dict:
    return {"python": ".".join(platform.python_version_tuple()[:2]),
            **{lib: version(lib) for lib in PICKLED_LIBS}}


def write_versions() -> None:
    config.MODELS_DIR.mkdir(exist_ok=True)
    VERSIONS_FILE.write_text(json.dumps(current_versions(), indent=2))


def problems() -> list[str]:
    """Reasons the saved models can't be trusted on this computer (empty list = all good)."""
    missing = [p.name for p in model_files() if not p.exists()]
    if missing:
        return [f"missing: {', '.join(missing)}"]
    if not VERSIONS_FILE.exists():
        return ["models/versions.json is missing, so the models' library versions are unknown"]
    saved, now = json.loads(VERSIONS_FILE.read_text()), current_versions()
    return [f"{lib}: models built with {saved.get(lib)}, installed {v}"
            for lib, v in now.items() if saved.get(lib) != v]


def build(force: bool = False) -> None:
    from ml import intervals, make_dataset, segmentation, train_advanced
    from ml.make_dataset import TEST_FILE, TRAIN_FILE

    t0 = time.perf_counter()
    steps = [("1/4 clean data + train/test split", make_dataset.main),
             ("2/4 price model (boosting + stacking)", train_advanced.main),
             ("3/4 90% price ranges", intervals.main),
             ("4/4 segments, price zones, map", segmentation.main)]
    if not force and TRAIN_FILE.exists() and TEST_FILE.exists():
        steps = steps[1:]
    VERSIONS_FILE.unlink(missing_ok=True)        # a half-finished build is never marked OK
    for name, step in steps:
        print(f"\n===== Building {name} =====", flush=True)
        step()
    write_versions()
    print(f"\nAll models built in {(time.perf_counter() - t0) / 60:.1f} min. "
          f"Library versions saved to {VERSIONS_FILE.relative_to(config.PROJECT_ROOT)}.")


def ensure_models() -> None:
    """Build the models if they are missing or were made with other library versions."""
    issues = problems()
    if issues:
        log.warning("Models need (re)building: %s", "; ".join(issues))
        log.warning("Training them now, one time only. This takes about 5-10 minutes...")
        build()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="rebuild everything")
    ap.add_argument("--check", action="store_true", help="only check, don't build")
    args = ap.parse_args()
    issues = problems()
    if args.check:
        print("Models are ready." if not issues else "Models need building:\n  " + "\n  ".join(issues))
        raise SystemExit(1 if issues else 0)
    if issues or args.force:
        if issues:
            print("Building because:\n  " + "\n  ".join(issues))
        build(force=args.force)
    else:
        print("Models are already built for this computer's library versions. "
              "Use --force to rebuild anyway.")


if __name__ == "__main__":
    main()
