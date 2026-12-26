"""Score every finalist on one dataset and write the report: the test
evaluation, and its dry runs on a stand-in.

The finalists are a `configs/finalists/` file: the MLflow runs that scored
their checkpoints on validation. Every checkpoint is scored on
`scored_dataset` under the validation protocol, in one go, and the report
(Markdown and JSON, also the MLflow run's artifacts) sets each score beside
its validation one, with each recipe's medians over its seeds and the two
questions fixed in advance (`mhd_surrogate.training.final_evaluation`;
docs/evaluation.md, "The test evaluation").

The test dataset is refused unless the finalists are marked `frozen`,
everything is committed, `report_dir` has no report yet and no earlier
read (an MLflow run in any experiment, deleted or not) finished or opened
it for other finalists: a read that stopped before its report is repeated
with the same finalists only. On any other dataset the run is a dry run:
it fails unless the scores that the finalists' runs logged for that
dataset come out again. With `test_seeds=true` it draws the test dataset's
noise seeds instead of the logged scores', so that only the deterministic
finalists' have to.

Usage:
    # A dry run on validation, whose every score is known, then on a
    # training dataset of another length with the test dataset's seeds:
    uv run --extra gpu scripts/evaluation/evaluate_finalists.py \\
        mlflow.experiment_name=smoke-tests-<date>
    uv run --extra gpu scripts/evaluation/evaluate_finalists.py \\
        scored_dataset=re16k_t400_0 test_seeds=true \\
        mlflow.experiment_name=smoke-tests-<date>
"""

from __future__ import annotations

import os
from pathlib import Path

# As in train.py: allocate GPU memory on demand (must be set before jax is
# imported).
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import hydra  # noqa: E402
from hydra.core.hydra_config import HydraConfig  # noqa: E402
from omegaconf import DictConfig  # noqa: E402

import mhd_surrogate.utils.hydra_resolvers  # noqa: E402, F401  (before @hydra.main resolves)
from mhd_surrogate.training.final_evaluation import (  # noqa: E402
    render,
    run_final_evaluation,
)


@hydra.main(config_path="../../configs", config_name="evaluate_finalists")
def main(cfg: DictConfig) -> None:
    hydra_cfg = HydraConfig.get()
    output_dir = Path(hydra_cfg.runtime.output_dir)
    report = run_final_evaluation(cfg, output_dir, output_dir / f"{hydra_cfg.job.name}.log")
    print(render(report))


if __name__ == "__main__":
    main()
