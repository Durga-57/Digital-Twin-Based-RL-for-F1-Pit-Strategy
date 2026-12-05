"""
End-to-end pipeline: fetch → preprocess → episodes → twin → train → eval → explain → export
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def run_module(module: str, extra_args: list | None = None) -> None:
    cmd = [sys.executable, "-m", module] + (extra_args or [])
    logger.info("Running: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run F1 strategy pipeline")
    parser.add_argument("--skip-fetch", action="store_true")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-shap", action="store_true")
    parser.add_argument("--timesteps", type=int, default=400000)
    args = parser.parse_args()

    if not args.skip_fetch:
        run_module("src.data.bulk_fetcher")
        run_module("src.data.preprocessor")
        run_module("src.data.episode_builder")

    run_module("src.twin.degradation_fitter")
    run_module("src.twin.fuel_model")
    run_module("src.twin.validator")

    if not args.skip_train:
        run_module("src.agent.trainer", ["--timesteps", str(args.timesteps)])

    model_path = str(Path("data/models/dqn_f1_strategy_final.zip"))
    run_module("src.agent.evaluator", ["--model", model_path])

    if not args.skip_shap:
        run_module("src.explainability.shap_explainer", ["--model", model_path, "--fast"])

    run_module("src.explainability.evaluator")
    run_module("src.data.exporter", ["--model", model_path])

    logger.info("Pipeline complete!")


if __name__ == "__main__":
    main()
