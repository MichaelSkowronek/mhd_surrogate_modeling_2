"""Run the canonical model's gate (`evaluation/gate.py`) on a stored
checkpoint's scores: the body of `scripts/evaluation/gate_checkpoint.py`,
the DVC `gate` stage.

It reads the `evaluate` stage's `<export.dir>/metrics.json`, checks its
validation scores against `cfg.evaluation.gate` and writes the verdict to
`<export.dir>/gate.json`, failing or not, so a failed gate leaves its
numbers behind for a look. The scores are the gate's only input: neither
the checkpoint nor the data is read.

The verdict also records the horizon it validated: the length of the
pooled rollouts it judged (`rollout_steps`). Promotion logs it with the
registered version, and the server refuses forecasts longer than that
(`serving/fetch.py`'s `VALIDATED_STEPS_METRIC`): the gate looked no
further. Their median stable steps isn't the horizon: a model that passes
has at least 80% of them stable over their whole length, so the median is
that length by construction (until 2026-12-18 the verdict recorded it,
and the server read it, as if it were more).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path

from omegaconf import DictConfig

from mhd_surrogate.evaluation.gate import gate_failures
from mhd_surrogate.training.export import write_metrics

log = logging.getLogger(__name__)

# The validation scores the verdict records: the horizon the gate validated.
VALIDATED = ("rollout_steps",)


@dataclass(frozen=True)
class GateResult:
    """The validation scores the gate read and why it failed."""

    scores: dict[str, float]
    failures: list[str]

    @property
    def passed(self) -> bool:
        return not self.failures


def run_gate(cfg: DictConfig) -> GateResult:
    """Gate the scores in `<cfg.export.dir>/metrics.json` against
    `cfg.evaluation.gate` (see `evaluation/gate.py`) and write
    `<cfg.export.dir>/gate.json`."""
    if not cfg.export.dir:
        raise ValueError("export.dir=<dir with metrics.json> is required")
    export = Path(cfg.export.dir)
    scores = json.loads((export / "metrics.json").read_text())["val"]
    gate = cfg.evaluation.gate
    failures = gate_failures(scores, dict(gate.max_scores), dict(gate.min_scores))
    verdict = {"passed": float(not failures)}
    verdict.update({key: scores[key] for key in VALIDATED if key in scores})
    write_metrics(export / "gate.json", {"val": verdict})
    log.info("wrote %s", export / "gate.json")
    return GateResult(scores, failures)
