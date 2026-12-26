"""The final evaluation: every frozen finalist scored in one go on a dataset
no decision was made on, and the report (docs/evaluation.md, "The test
evaluation").

The finalists (`Finalists`, a `configs/finalists/` file) are recipes: the
MLflow runs that scored their seeds in full on validation, which of those
seeds passed in the finalist decision, the served checkpoint and the model
it replaced, all written down before any of them is scored here. Each run
names its checkpoint by content hash, so what is scored is what validation
judged (`locate`).

The dataset is one of two kinds. The test dataset is read once, so it is
refused unless the finalists are marked frozen, the code that reads it is
committed and there is no report of an earlier read (`check_dataset`), and
refused if an earlier read's MLflow run finished or opened the data for
other finalists (`check_earlier_reads`): a read that stopped before its
report is repeated with the same finalists only, since some of their test
scores are logged by then. Any other dataset stands in for it: the same
code on data that may be read, so that the one read isn't the first time
it runs. A stand-in also has known answers, the scores the finalists' runs
logged for that dataset and, for the validation dataset, the DVC
pipeline's references, which have to come out again (`check_reproduced`).

Scores are the validation protocol's (`scoring.score_dataset`, the function
that scored the finalists on validation), the references of the CRPS skill
scores computed here: the probabilistic climatology from the training
datasets, the context climatology from the dataset's own starts. Only the
noise differs: the test dataset's rollouts draw seeds of their own
(`TEST_SEED_OFFSET`), which a stand-in can draw too (`test_seeds`). The report
(`build_report`) sets every checkpoint's scores beside its validation ones,
gives each recipe's medians over its seeds, and answers the two questions
fixed in advance (`Verdict`): does the served checkpoint still give usable
rollouts, and is its recipe still more skilful than the model it replaced?
A failed one changes nothing: it is reported.

Before it scores anything it saves a few forecasts as fields, for pictures
and videos (`save_forecasts`).
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import subprocess
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import zarr
from mlflow.entities import Run, RunStatus, ViewType
from mlflow.store.entities.paged_list import PagedList
from mlflow.utils.mlflow_tags import MLFLOW_GIT_COMMIT
from omegaconf import DictConfig, OmegaConf

import mlflow
from mhd_surrogate.evaluation.metrics import member_median
from mhd_surrogate.evaluation.protocol import (
    check_readable,
    ensemble_size,
    forecast,
    is_stochastic,
    skill_starts,
    start_seeds,
)
from mhd_surrogate.evaluation.reference import (
    CLIMATOLOGY,
    CONTEXT,
    context_reference_crps,
    read_members,
    reference_crps,
    references_from_config,
)
from mhd_surrogate.evaluation.sensitivity import CRPS, FRACTION, SeedRule
from mhd_surrogate.models.registry import load_model
from mhd_surrogate.serving.fetch import checkpoint_path
from mhd_surrogate.training.export import SIGNIFICANT_DIGITS, checkpoint_digest
from mhd_surrogate.training.finalists import FinalistRule, load_checkpoint, recipe_runs
from mhd_surrogate.training.mlflow_utils import logged_model_with_digest
from mhd_surrogate.training.scoring import score_dataset
from mhd_surrogate.training.startup import configure_process, log_data_version, open_data
from mhd_surrogate.training.tracking import tracked_run
from mlflow import MlflowClient

log = logging.getLogger(__name__)

# The config groups that decide the scores: the parent run's params.
CONFIG = ("data", "normalization", "evaluation", "jax", "finalists", "scored_dataset")
# The parent run's tag set before it opens the data: the finalists' content
# hash (`finalists_digest`), which a repeat of a test read that stopped must
# match (`check_earlier_reads`).
FINALISTS_TAG = "finalists_sha256"
REPORT_JSON = "report.json"
REPORT_MARKDOWN = "report.md"
# The saved forecasts, in the run's output directory: too large for the report's.
FORECASTS = "forecasts.zarr"
# The metrics' prefix on the test dataset; a stand-in's is `standin.<name>`,
# so that no dry run's scores read as test scores.
TEST = "test"
# Added to the scoring's seeds on the test dataset (`evaluate.evaluate`).
# `protocol.start_seeds` numbers them by the start alone, so the test
# dataset's k-th start would draw the noise of validation's k-th. A network
# that forgets where it started, as the canonical one does, would then nearly
# repeat its validation rollouts, and the test would tell nothing new of them.
# Past every seed another dataset's starts draw (1000 per start).
TEST_SEED_OFFSET = 1_000_000
# What the test dataset's report says of its history.
EDA_NOTE = (
    "Before it was drawn as the test dataset, the exploratory analysis read it "
    '(docs/evaluation.md, "What the EDA saw of the test dataset"); no model was '
    "trained or chosen on it."
)
# What a report scored with the test dataset's seeds says of them.
SEED_NOTE = (
    "A generative finalist's forecasts draw their own noise here: none repeats a "
    "validation forecast's."
)
# How far a stand-in's score may lie from the logged one, relative to it: the
# checkpoints are scored with deterministic kernels, then and now.
REPRODUCED_RTOL = 1e-6
# The scores the report's tables show (every score is in the JSON).
SHOWN = {
    FRACTION: "usable rollouts",
    CRPS: "mean CRPS",
    "multistart_crpss_mean": "CRPS skill against the climatology",
    "multistart_context_crpss_mean": "CRPS skill against the context",
    "multistart_crps_skill_horizon": "skill horizon",
    "rollout_stable_steps": "stable steps",
    "rollout_energy_rel_error": "energy error",
    "rollout_enstrophy_rel_error": "enstrophy error",
    "rollout_spectrum_x_lsd": "x spectrum distance",
    "rollout_spectrum_y_lsd": "y spectrum distance",
    "rollout_energy_later_clim_error": "later-window energy error",
    "rollout_enstrophy_later_clim_error": "later-window enstrophy error",
}


@dataclass(frozen=True)
class Recipe:
    """A finalist: the MLflow runs (`runs`) that scored its checkpoints in
    full on validation, one for a closed-form model, one per seed of an
    iterative one, and the seeds that `passed` in the finalist decision (0
    for a closed-form model's one fit)."""

    name: str
    runs: tuple[str, ...]
    passed: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.runs or len(set(self.runs)) != len(self.runs):
            raise ValueError(f"{self.name}: needs distinct runs, got {list(self.runs)}")
        unknown = sorted(set(self.passed) - set(range(len(self.runs))))
        if unknown:
            raise ValueError(f"{self.name}: passed {unknown} aren't seeds of its runs")


@dataclass(frozen=True)
class Finalists:
    """What the final evaluation scores, fixed before it: the `recipes`, the
    `served` checkpoint as (recipe, seed), and the model the served one
    `replaced` (a recipe, None if the canonical model stayed). `frozen`
    marks the list the test dataset is read for."""

    recipes: tuple[Recipe, ...]
    served: tuple[str, int]
    replaced: str | None
    frozen: bool

    def __post_init__(self) -> None:
        by_name = {recipe.name: recipe for recipe in self.recipes}
        if not by_name or len(by_name) != len(self.recipes):
            raise ValueError("the finalists need distinct names")
        name, seed = self.served
        if name not in by_name or seed not in by_name[name].passed:
            raise ValueError(f"the served checkpoint {name}/seed {seed} isn't a seed that passed")
        if self.replaced is not None:
            if self.replaced == name or self.replaced not in by_name:
                raise ValueError(f"replaced {self.replaced!r} isn't another finalist")
            if not by_name[self.replaced].passed:
                raise ValueError(
                    f"the replaced model {self.replaced} has no checkpoint that passed"
                )

    @classmethod
    def from_config(cls, finalists) -> Finalists:
        """The `finalists` config group: `recipes` by name with their `runs`
        and `passed`, `served` (`recipe`, `seed`), `replaced`, `frozen`."""
        return cls(
            tuple(
                Recipe(name, tuple(recipe.runs), tuple(recipe.passed))
                for name, recipe in finalists.recipes.items()
            ),
            (finalists.served.recipe, finalists.served.seed),
            finalists.replaced,
            finalists.frozen,
        )

    def check_seeds(self, seeds: SeedRule) -> None:
        """Raise unless every recipe has the checkpoints the seed rule calls
        for: one (a closed-form fit) or its seeds."""
        allowed = (1, seeds.count)
        for recipe in self.recipes:
            if len(recipe.runs) not in allowed:
                raise ValueError(f"{recipe.name} has {len(recipe.runs)} checkpoints, not {allowed}")


@dataclass(frozen=True)
class Located:
    """A finalist's checkpoint: its `recipe` and `seed` there, whether it
    `passed` in the finalist decision, the run that scored it, its logged
    model, its directory and content hash, its `validation` scores and
    every metric that run logged."""

    name: str
    recipe: str
    seed: int
    passed: bool
    run_id: str
    model_id: str
    path: Path
    sha256: str
    validation: Mapping[str, float]
    logged: Mapping[str, float]


def locate(
    client: MlflowClient, finalists: Finalists, rule: FinalistRule, tracking_uri: str
) -> list[Located]:
    """Every finalist's checkpoint, its files checked against the content
    hash its run was tagged with, so that a pruned or changed one is found
    before any data is read. Refused if a run's scoring isn't the rule's
    (`finalists.load_checkpoint`), or a seed that `passed` isn't usable on
    validation."""
    located = []
    for recipe in finalists.recipes:
        for seed, (name, run_id) in enumerate(recipe_runs(client, recipe.name, recipe.runs)):
            run = client.get_run(run_id)
            validated, _ = load_checkpoint(client, name, run_id, rule.settings, tracking_uri)
            passed = seed in recipe.passed
            if passed and not validated.scores[FRACTION] >= rule.settings.usable_threshold:
                raise ValueError(f"{name} can't have passed: its run's {FRACTION} is too low")
            digest = run.data.tags.get("checkpoint_sha256")
            model_id = digest and logged_model_with_digest(run.info.experiment_id, digest)
            if not model_id:
                raise ValueError(f"{name}: run {run_id}'s checkpoint is in no logged model")
            files = mlflow.artifacts.download_artifacts(
                artifact_uri=client.get_logged_model(model_id).artifact_location
            )
            path = checkpoint_path(files)
            if checkpoint_digest(path) != digest:
                raise ValueError(f"{name}: {path} isn't the checkpoint run {run_id} scored")
            located.append(
                Located(
                    name,
                    recipe.name,
                    seed,
                    passed,
                    run_id,
                    model_id,
                    path,
                    digest,
                    validated.scores,
                    run.data.metrics,
                )
            )
    return located


def uncommitted_changes() -> str:
    """`git status` of the working directory, empty if all is committed.
    Without git (the image has none) nothing shows what is committed, so
    the test dataset isn't read there."""
    try:
        status = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        )
    except FileNotFoundError as error:
        raise ValueError("the test dataset is read from a git checkout: no git here") from error
    return status.stdout.strip()


def check_dataset(name: str, data: Mapping, finalists: Finalists, report_dir: Path) -> None:
    """Raise unless `name` may be read: a stand-in is a validation or
    training dataset (`protocol.check_readable`); the test dataset is for
    frozen finalists only, read by committed code, and once: not if
    `report_dir` holds a report."""
    if name != data["test_dataset"]:
        check_readable(name, data)
        return
    if not finalists.frozen:
        raise ValueError(f"{name} is the test dataset: the finalists aren't frozen")
    if (report_dir / REPORT_JSON).exists():
        raise ValueError(f"{name} is the test dataset: {report_dir} has its report already")
    changes = uncommitted_changes()
    if changes:
        raise ValueError(f"{name} is the test dataset: commit everything first:\n{changes}")


def finalists_digest(finalists: DictConfig) -> str:
    """The content hash of the `finalists` config group, resolved: the same
    finalists have the same one, whatever the file's comments, layout or
    key order."""
    text = json.dumps(OmegaConf.to_container(finalists, resolve=True), sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def earlier_reads(client: MlflowClient, name: str) -> list[Run]:
    """The final evaluations of the dataset `name` (their parent runs) in
    every experiment of the tracking store, deleted runs and experiments
    included: a record that a delete removes would be no record."""
    experiments = [
        experiment.experiment_id
        for experiment in _all_pages(
            lambda token: client.search_experiments(view_type=ViewType.ALL, page_token=token)
        )
    ]
    query = f"tags.stage = 'final_evaluation' AND tags.evaluated_dataset = '{name}'"
    return _all_pages(
        lambda token: client.search_runs(
            experiments, query, run_view_type=ViewType.ALL, page_token=token
        )
    )


def _all_pages(search: Callable[[str | None], PagedList]) -> list:
    """Every result of an MLflow search, `search(page_token)`, page by page."""
    results, token = [], None
    while True:
        page = search(token)
        results.extend(page)
        token = page.token
        if not token:
            return results


def check_earlier_reads(client: MlflowClient, name: str, digest: str) -> None:
    """Raise if an earlier final evaluation of the test dataset `name`
    finished (its report written, whether or not it is still there) or
    opened the data for finalists other than those of `digest`: a read that
    stopped before its report, its process killed included, is repeated
    with the same finalists only. One that stopped before it opened the
    data has no digest (`FINALISTS_TAG`) and binds nothing."""
    for run in earlier_reads(client, name):
        run_id, tags = run.info.run_id, run.data.tags
        if run.info.status == RunStatus.to_string(RunStatus.FINISHED):
            raise ValueError(f"{name} is the test dataset: run {run_id} read it already")
        opened = tags.get(FINALISTS_TAG)
        if opened is not None and opened != digest:
            raise ValueError(
                f"{name} is the test dataset: run {run_id} (commit "
                f"{tags.get(MLFLOW_GIT_COMMIT, 'unknown')}) opened it for other finalists, "
                "and a read that stopped is repeated with the same ones only"
            )


def build_references(root, name: str, cfg: DictConfig, scale: np.ndarray) -> dict:
    """The references of the CRPS skill scores on the dataset `name`, as the
    DVC stages compute the validation dataset's: the probabilistic
    climatology of the training datasets (the others', if it is one) and
    the context climatology of its multi-start starts."""
    truth = np.asarray(root[name][:])
    context_steps, multistart = cfg.data.context_steps, cfg.evaluation.multistart
    sources = [source for source in cfg.data.train_datasets if source != name]
    stride = cfg.evaluation.reference.member_stride
    members = read_members([root[source] for source in sources], stride, scale)
    starts = skill_starts(len(truth), context_steps, multistart.stride, multistart.leads)
    return {
        CLIMATOLOGY: reference_crps(members, truth, name, context_steps, scale, stride, sources),
        CONTEXT: context_reference_crps(truth, name, context_steps, starts, scale),
    }


def save_forecasts(
    located: Sequence[Located],
    finalists: Finalists,
    series,
    cfg: DictConfig,
    seed_offset: int,
    path: Path,
) -> None:
    """Save the fields that pictures and videos show
    (`scripts/viz/make_saved_forecast_video.py`) as the zarr group `path`:
    the truth after the context and its forecast, the scored one
    (`protocol.forecast`), by the served checkpoint, as many members as the
    pooled rollouts have, and by the replaced model.

    They are kept here because nothing may read the test dataset later. Which
    forecasts they are is fixed, so that none is picked for its looks. In half
    precision: that moves the vorticity by 0.05% of its range."""
    context_steps = cfg.data.context_steps
    group = zarr.open_group(store=str(path), mode="w")

    def save(name: str, frames: np.ndarray) -> None:
        group.create_array(name, data=frames.astype(np.float16), chunks=(8, *frames.shape[1:]))

    save("truth", np.asarray(series[context_steps:]))
    saved = []
    for checkpoint in located:
        if (checkpoint.recipe, checkpoint.seed) not in (finalists.served, (finalists.replaced, 0)):
            continue
        model = load_model(checkpoint.path)
        n_members = ensemble_size(model, cfg.evaluation.rollouts.members)
        for member, seed in enumerate(start_seeds(1, n_members)[0]):
            array = f"{checkpoint.recipe}_{member}"
            save(array, forecast(model, series, context_steps, seed_offset + seed)[0])
            saved.append({"array": array, "model": model.name, "member": member})
        del model
        gc.collect()
    group.attrs.update({"context_steps": context_steps, "forecasts": saved})
    log.info("saved %d forecasts as fields: %s", len(saved), path)


def run_final_evaluation(cfg: DictConfig, output_dir: Path, log_file: Path | None) -> dict:
    """Score `cfg.finalists` on `cfg.scored_dataset` and write the report: the body
    of `scripts/evaluation/evaluate_finalists.py`. Returns the report.

    One MLflow run holds the report, with a nested run per checkpoint for
    its scores; it is tagged with the finalists' hash (`FINALISTS_TAG`)
    before it opens the data. The report of the test dataset goes to
    `cfg.report_dir`, a stand-in's to `output_dir`. Only test scores are
    linked to the trained models: a link can't be removed, and a dry run's
    runs are.

    The test dataset's rollouts draw the seeds from `TEST_SEED_OFFSET` on.
    A stand-in's draw the ones its logged scores were drawn with, or with
    `cfg.test_seeds` the test dataset's: a stochastic finalist's scores are
    then new, and only the deterministic ones' have to come out again."""
    finalists = Finalists.from_config(cfg.finalists)
    digest = finalists_digest(cfg.finalists)
    name, data = cfg.scored_dataset, OmegaConf.to_container(cfg.data, resolve=True)
    is_test = name == data["test_dataset"]
    seed_offset = TEST_SEED_OFFSET if is_test or cfg.test_seeds else 0
    check_dataset(name, data, finalists, Path(cfg.report_dir))
    if is_test:
        finalists.check_seeds(SeedRule(**cfg.evaluation.finalist_seeds))
        check_earlier_reads(MlflowClient(cfg.mlflow.tracking_uri), name, digest)
    configure_process(cfg)

    resolved = OmegaConf.to_container(cfg, resolve=True)
    with tracked_run(
        cfg.mlflow.tracking_uri,
        cfg.mlflow.experiment_name,
        {key: resolved[key] for key in CONFIG},
        log_file=log_file,
        run_name=f"final evaluation on {name}" + ("" if is_test else " (stand-in)"),
    ):
        mlflow.set_tags({"stage": "final_evaluation", "evaluated_dataset": name})
        mlflow.log_param("seed_offset", seed_offset)
        log_data_version(cfg.normalization.stats_path)
        rule = FinalistRule.from_config(cfg.evaluation, cfg.data)
        uri = cfg.mlflow.tracking_uri
        located = locate(MlflowClient(uri), finalists, rule, uri)
        log.info("%d checkpoints of %d finalists", len(located), len(finalists.recipes))

        mlflow.set_tag(FINALISTS_TAG, digest)  # a repeat of a test read must match it
        root, stats = open_data(cfg)
        scale = np.asarray(stats.effective_std(cfg.normalization.std_mode))
        log.info("reading %s%s", name, ", the test dataset: once" if is_test else ", a stand-in")
        # First: if it fails, the read stops before hours of scoring, not after.
        save_forecasts(located, finalists, root[name], cfg, seed_offset, output_dir / FORECASTS)
        references = build_references(root, name, cfg, scale)
        if name == cfg.data.val_dataset:
            check_references(references, references_from_config(cfg.evaluation, cfg.data))
        scores, redrawn = {}, []
        for checkpoint in located:
            model = load_model(checkpoint.path)
            if seed_offset and is_stochastic(model):
                redrawn.append(checkpoint.name)
            with mlflow.start_run(run_name=f"{checkpoint.name} on {name}", nested=True):
                mlflow.set_tags(
                    {
                        "stage": "final_evaluation",
                        "checkpoint_sha256": checkpoint.sha256,
                        "validated_by_run": checkpoint.run_id,
                    }
                )
                scores[checkpoint.name] = score_dataset(
                    model,
                    root[name],
                    name,
                    TEST if is_test else f"standin.{name}",
                    scale,
                    cfg,
                    checkpoint.model_id if is_test else None,
                    rule.check,
                    references,
                    seed_offset,
                ).scores
            del model
            gc.collect()  # a model's arrays on the device, before the next one's

        report = build_report(finalists, located, scores, rule, name, is_test, seed_offset)
        directory = Path(cfg.report_dir) if is_test else output_dir
        write_report(report, directory)
        mlflow.log_artifact(str(directory / REPORT_JSON))
        mlflow.log_artifact(str(directory / REPORT_MARKDOWN))
        log.info("wrote %s", directory / REPORT_MARKDOWN)
        if not is_test:
            group = "val" if name == cfg.data.val_dataset else f"train.{name}"
            if redrawn:
                log.info("other seeds than logged, not compared: %s", ", ".join(redrawn))
            check_reproduced([c for c in located if c.name not in redrawn], scores, group)
        return report


def check_references(built: Mapping, stored: Mapping) -> None:
    """Raise unless the references built here are the DVC pipeline's."""
    wrong = [name for name, reference in built.items() if reference != stored[name]]
    if wrong:
        raise ValueError(f"the {', '.join(wrong)} references aren't the DVC pipeline's")
    log.info("both references are the DVC pipeline's")


def check_reproduced(
    located: Sequence[Located], scores: Mapping[str, Mapping[str, float]], group: str
) -> None:
    """Raise unless every score a finalist's run logged for the stand-in (as
    `<group>.<score>`) came out again, within `REPRODUCED_RTOL`."""
    mismatches, compared = [], 0
    for checkpoint in located:
        for key, value in scores[checkpoint.name].items():
            logged = checkpoint.logged.get(f"{group}.{key}")
            if logged is None:  # undefined, or not scored on that dataset
                continue
            compared += 1
            if not math.isclose(value, logged, rel_tol=REPRODUCED_RTOL, abs_tol=1e-9):
                mismatches.append(f"{checkpoint.name} {key}: {value:.8g}, logged {logged:.8g}")
    if mismatches or not compared:
        shown = "; ".join(mismatches[:10])
        raise ValueError(f"{len(mismatches)} of {compared} logged scores not reproduced: {shown}")
    log.info("reproduced all %d scores the finalists' runs logged as %s.*", compared, group)


@dataclass(frozen=True)
class Verdict:
    """One of the report's questions, worded to end in its `limit`: the
    `value` found and whether it `holds`."""

    question: str
    value: float
    limit: float
    holds: bool


def seed_median(key: str, values: Sequence[float]) -> float:
    """The median of the score `key` over a recipe's seeds, an undefined
    value (NaN, a forecast that blew up) counting as the worst: as larger
    than any error (`metrics.member_median`), as smaller than any skill
    score."""
    sign = -1.0 if "crpss" in key else 1.0
    return sign * member_median([sign * value for value in values])


def verdicts(
    finalists: Finalists,
    medians: Mapping[str, Mapping[str, float]],
    served: Mapping[str, float],
    usable_threshold: float,
    crps_margin: float,
) -> list[Verdict]:
    """The questions fixed before the read (docs/evaluation.md, "The test
    evaluation"): the served checkpoint's pooled rollouts are usable as
    often as the gate requires, and its recipe's skill, the median mean
    CRPS over the seeds that passed on validation (`medians` by recipe),
    beats the replaced model's by more than the margin within which
    finalists tie. Without a replaced model, only the first."""
    fraction = served[FRACTION]
    answers = [
        Verdict(
            "share of the served checkpoint's pooled rollouts usable, at least",
            fraction,
            usable_threshold,
            bool(fraction >= usable_threshold),
        )
    ]
    if finalists.replaced is not None:
        lead = medians[finalists.replaced][CRPS] - medians[finalists.served[0]][CRPS]
        answers.append(
            Verdict(
                f"its recipe's mean CRPS below {finalists.replaced}'s by more than",
                lead,
                crps_margin,
                bool(lead > crps_margin),
            )
        )
    return answers


def build_report(
    finalists: Finalists,
    located: Sequence[Located],
    scores: Mapping[str, Mapping[str, float]],
    rule: FinalistRule,
    dataset: str,
    is_test: bool,
    seed_offset: int = 0,
) -> dict:
    """The report, JSON-ready: per recipe how many of its checkpoints have
    usable rollouts on validation and on `dataset` (`scored`), and every
    score's median over all its checkpoints and over those that passed on
    validation, on both; per checkpoint every score on both; and the
    verdicts. Undefined scores are null. `seed_offset` is what the
    scoring added to its seeds on `dataset`."""
    threshold = rule.settings.usable_threshold
    recipes, passed_medians = {}, {}
    for recipe in finalists.recipes:
        own = [c for c in located if c.recipe == recipe.name]
        keys = scores[own[0].name]

        def medians(checkpoints, keys=keys) -> dict[str, dict[str, float]]:
            return {
                key: {
                    "validation": seed_median(
                        key, [c.validation.get(key, math.nan) for c in checkpoints]
                    ),
                    "scored": seed_median(key, [scores[c.name][key] for c in checkpoints]),
                }
                for key in keys
            }

        passed = [c for c in own if c.passed]
        recipes[recipe.name] = {
            "checkpoints": len(own),
            "usable_on_validation": sum(c.validation[FRACTION] >= threshold for c in own),
            "usable": sum(scores[c.name][FRACTION] >= threshold for c in own),
            "passed_on_validation": len(passed),
            "medians": medians(own),
            "medians_of_passed": medians(passed) if passed else {},
        }
        if passed:
            passed_medians[recipe.name] = {
                key: both["scored"]
                for key, both in recipes[recipe.name]["medians_of_passed"].items()
            }
    (served,) = [c for c in located if (c.recipe, c.seed) == finalists.served]
    answers = verdicts(
        finalists, passed_medians, scores[served.name], threshold, rule.settings.crps_margin
    )
    return {
        "dataset": dataset,
        "test": is_test,
        "seed_offset": seed_offset,
        "served": served.name,
        "replaced": finalists.replaced,
        "verdicts": [vars(answer) for answer in answers],
        "recipes": recipes,
        "checkpoints": {
            c.name: {
                "run": c.run_id,
                "sha256": c.sha256,
                "passed_on_validation": c.passed,
                "scores": {
                    key: {"validation": c.validation.get(key, math.nan), "scored": value}
                    for key, value in scores[c.name].items()
                },
            }
            for c in located
        },
    }


def write_report(report: dict, directory: Path) -> None:
    """`report` as JSON (rounded as a DVC metrics file is, undefined scores
    null) and as Markdown tables."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / REPORT_JSON).write_text(json.dumps(_json_ready(report), indent=2) + "\n")
    (directory / REPORT_MARKDOWN).write_text(render(report))


def _json_ready(value):
    if isinstance(value, Mapping):
        return {key: _json_ready(v) for key, v in value.items()}
    if isinstance(value, list):
        return [_json_ready(v) for v in value]
    if isinstance(value, float):
        return float(f"{value:.{SIGNIFICANT_DIGITS}g}") if math.isfinite(value) else None
    return value


def render(report: dict) -> str:
    """The report's Markdown: the verdicts, the recipes' medians and every
    checkpoint's scores, each score as validation / scored."""
    dataset, recipes, checkpoints = report["dataset"], report["recipes"], report["checkpoints"]
    kind = "the test dataset" if report["test"] else "a stand-in for the test dataset"
    lines = [
        f"# Final evaluation on {dataset}",
        "",
        f"Every finalist scored on {dataset}, {kind}, under the validation protocol. "
        f"Served: {report['served']}. Pairs are validation / {dataset}.",
        *(["", EDA_NOTE] if report["test"] else []),
        *(["", SEED_NOTE] if report["seed_offset"] else []),
        "",
        "## Fixed in advance",
        "",
    ]
    for answer in report["verdicts"]:
        lines.append(
            f"- {'Holds' if answer['holds'] else '**Fails**'}: {answer['question']} "
            f"{answer['limit']:g}: {answer['value']:.4g}."
        )
    lines += ["", "## Recipes", ""]
    lines += _table(
        [
            "recipe",
            "checkpoints with usable rollouts",
            "passed on validation",
            "mean CRPS of those",
        ],
        [
            [
                name,
                f"{r['usable_on_validation']} / {r['usable']} of {r['checkpoints']}",
                f"{r['passed_on_validation']}",
                _pair(r["medians_of_passed"].get(CRPS)),
            ]
            for name, r in recipes.items()
        ],
    )
    lines += ["", "Medians over all of a recipe's checkpoints:", ""]
    lines += _table(
        ["score", *recipes],
        [
            [label, *(_pair(r["medians"].get(key)) for r in recipes.values())]
            for key, label in SHOWN.items()
        ],
    )
    lines += ["", "## Checkpoints", ""]
    lines += _table(
        ["checkpoint", "passed on validation", *SHOWN.values()],
        [
            [
                name + (" (served)" if name == report["served"] else ""),
                "yes" if c["passed_on_validation"] else "no",
                *(_pair(c["scores"].get(key)) for key in SHOWN),
            ]
            for name, c in checkpoints.items()
        ],
    )
    return "\n".join(lines) + "\n"


def _pair(both: Mapping[str, float] | None) -> str:
    if both is None:
        return "-"
    return f"{both['validation']:.4g} / {both['scored']:.4g}"


def _table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    return [
        f"| {' | '.join(header)} |",
        f"|{'---|' * len(header)}",
        *(f"| {' | '.join(row)} |" for row in rows),
    ]
