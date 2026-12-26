"""The DVC `train`, `evaluate`, `gate`, `serve_parity`, `reference_crps` and
`context_reference_crps` stages' code deps must cover everything their entry points import.

They're listed module by module (not the whole package) so unrelated edits
don't force a re-run; a module an entry point starts importing without being
added to dvc.yaml would let `dvc repro` call a stale model or stale scores up
to date. These tests compute each entry point's transitive imports of this
package and fail if any of their files isn't covered by a dep.

The model registry imports models lazily, by import path, so the import
graph doesn't reach the model the stages train and score: the closure adds
that model's module, looked up from the `train` stage's `model=` override.
A latent model reaches its codec the same way (`models/codec.py`'s
`CODECS`), by the name the codec's checkpoint records; that checkpoint is
in the MLflow store, which CI doesn't have, so the closure adds every
registered codec's module.
Likewise `run.py` imports the final scoring (`training/scoring.py`) by name,
only when a run scores itself; the `train` stage doesn't
(`evaluation.final=false`), which is what keeps the evaluation-only code out
of its deps -- checked here too.
"""

import ast
from pathlib import Path

import pytest
import yaml

from mhd_surrogate.models.codec import CODECS
from mhd_surrogate.models.registry import MODELS, model_class

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "mhd_surrogate"


def imported_modules(path: Path) -> set[str]:
    modules = set()
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(PACKAGE):
            modules.add(node.module)
        elif isinstance(node, ast.Import):
            modules.update(a.name for a in node.names if a.name.startswith(PACKAGE))
    return modules


def module_files(module: str) -> list[Path]:
    """The module's file plus the __init__.py of every package above it,
    all of which run when it's imported."""
    parts = module.split(".")
    files = [ROOT / "src" / Path(*parts[:i]) / "__init__.py" for i in range(1, len(parts))]
    as_file = ROOT / "src" / Path(*parts).with_suffix(".py")
    files.append(as_file if as_file.exists() else ROOT / "src" / Path(*parts) / "__init__.py")
    return files


TRAIN = ROOT / "scripts" / "training" / "train.py"
EVALUATE = ROOT / "scripts" / "evaluation" / "evaluate_checkpoint.py"
GATE = ROOT / "scripts" / "evaluation" / "gate_checkpoint.py"
SERVE_PARITY = ROOT / "scripts" / "serving" / "serve_parity.py"
REFERENCE = ROOT / "scripts" / "evaluation" / "compute_reference_crps.py"
CONTEXT_REFERENCE = ROOT / "scripts" / "evaluation" / "compute_context_reference_crps.py"


def stage(name: str) -> dict:
    return yaml.safe_load((ROOT / "dvc.yaml").read_text())["stages"][name]


def train_stage() -> dict:
    return stage("train")


def trained_model_config(cmd: str) -> dict:
    """The `configs/model/` file a train command's `model=` override names."""
    (choice,) = [arg.partition("=")[2] for arg in cmd.split() if arg.startswith("model=")]
    return yaml.safe_load((ROOT / "configs" / "model" / f"{choice}.yaml").read_text())


def trained_model_modules(cmd: str) -> set[str]:
    """The modules a train command's model is built from by name: the
    config's `name` is a registry entry, and a model that takes a `codec`
    loads that by name too."""
    config = trained_model_config(cmd)
    paths = [MODELS[config["name"]], *(CODECS.values() if "codec" in config else ())]
    return {path.partition(":")[0] for path in paths}


def import_closure(entry_point: Path, model: bool = True) -> set[Path]:
    """The files of every module of this package `entry_point` imports,
    transitively, plus (with `model`) the trained model's."""
    files: set[Path] = set()
    todo = list(imported_modules(entry_point))
    if model:
        todo.extend(trained_model_modules(train_stage()["cmd"]))
    seen: set[str] = set()
    while todo:
        module = todo.pop()
        if module in seen:
            continue
        seen.add(module)
        for path in module_files(module):
            files.add(path)
            todo.extend(imported_modules(path))
    return files


def covered(path: Path, deps: list[Path]) -> bool:
    return any(path == dep or dep in path.parents for dep in deps)


def train_import_closure() -> set[Path]:
    return import_closure(TRAIN)


@pytest.mark.parametrize(
    "name, entry_point, model",
    [
        ("train", TRAIN, True),
        ("evaluate", EVALUATE, True),
        # The gate reads the scores alone: no model is loaded.
        ("gate", GATE, False),
        ("serve_parity", SERVE_PARITY, True),
        # The references of the CRPS skill scores are data, not models.
        ("reference_crps", REFERENCE, False),
        ("context_reference_crps", CONTEXT_REFERENCE, False),
    ],
)
def test_stage_deps_cover_everything_its_entry_point_imports(name, entry_point, model):
    deps = [ROOT / dep for dep in stage(name)["deps"]]

    assert entry_point in deps
    missing = sorted(
        str(p.relative_to(ROOT)) for p in import_closure(entry_point, model) if not covered(p, deps)
    )
    assert not missing, f"add to the {name} stage's deps in dvc.yaml: {missing}"


def test_the_train_stage_leaves_scoring_to_the_evaluate_stage():
    """The train stage doesn't score its model, so the by-name import of the
    final scoring never runs in it and the evaluation-only code (diagnostics,
    ensemble scores) isn't among what it depends on."""
    train, evaluate = train_stage(), stage("evaluate")
    closure = train_import_closure()

    assert "evaluation.final=false" in train["cmd"].split()
    assert ROOT / "src" / PACKAGE / "training" / "scoring.py" not in closure
    assert ROOT / "src" / PACKAGE / "evaluation" / "diagnostics.py" not in closure
    assert ROOT / "src" / PACKAGE / "evaluation" / "selection.py" in closure
    # evaluate scores what train stored, and writes the metrics.
    (checkpoint,) = train["outs"]
    assert checkpoint in evaluate["deps"]
    assert f"checkpoint={checkpoint}" in evaluate["cmd"].split()
    assert "metrics" in evaluate and "metrics" not in train


def test_the_model_stages_use_deterministic_kernels():
    for name in ("train", "evaluate"):
        assert "jax.deterministic_ops=true" in stage(name)["cmd"].split()


def test_an_iterative_canonical_model_is_held_to_its_skill_and_the_challenger_condition():
    """What a switch to an iterative model does to the limits
    (`evaluation.gate_freeze`): the gate gets one on the mean CRPS, and the
    challenger condition's, which the model met, move into it."""
    evaluation = yaml.safe_load((ROOT / "configs" / "evaluation" / "default.yaml").read_text())
    name = trained_model_config(train_stage()["cmd"])["name"]

    assert model_class(name).iterative
    assert "multistart_crps_mean" in evaluation["gate"]["max_scores"]
    assert "multistart_context_crpss_mean" in evaluation["gate"]["min_scores"]
    assert evaluation["challenger"] == {"max_scores": {}, "min_scores": {}}


def test_the_gate_checks_what_evaluate_scored_and_nothing_else():
    """The gate judges the evaluate stage's scores of the stored checkpoint
    (its pooled rollouts among them): metrics.json is its one data dep, so
    it neither loads the model nor reads the data, and its imports reach no
    model and no JAX code."""
    evaluate, gate = stage("evaluate"), stage("gate")
    ((metrics, _),) = (item for entry in evaluate["metrics"] for item in entry.items())
    closure = import_closure(GATE, model=False)

    assert [dep for dep in gate["deps"] if not dep.startswith(("src/", "scripts/"))] == [metrics]
    assert f"export.dir={Path(metrics).parent}" in gate["cmd"].split()
    assert not [p for p in closure if p.parent.name == "models" or "protocol" in p.name]


def test_closure_finds_transitive_imports():
    """Sanity check of the helper: the trained model (flow matching, reached
    only through the registry) imports the flow's math, which train.py never
    names; models nothing imports stay out."""
    closure = train_import_closure()

    assert ROOT / "src" / PACKAGE / "models" / "flow.py" in closure
    assert ROOT / "src" / PACKAGE / "analysis" / "fields.py" in closure
    assert ROOT / "src" / PACKAGE / "models" / "baselines.py" not in closure


def test_trained_model_modules_follow_the_model_override():
    cmd = "uv run scripts/training/train.py model={} export.dir=x"

    assert trained_model_modules(cmd.format("persistence")) == {"mhd_surrogate.models.baselines"}
    assert trained_model_modules(cmd.format("latent_flow")) == {
        "mhd_surrogate.models.latent_flow",
        "mhd_surrogate.models.pod_codec",
    }


def test_serve_parity_serves_what_train_stored_on_the_cpu():
    """The pod forecasts on the CPU, so the parity is checked there, and it
    runs all of the serving code (its whole package is a dep)."""
    train, parity = stage("train"), stage("serve_parity")
    (checkpoint,) = train["outs"]

    assert checkpoint in parity["deps"]
    assert f"checkpoint={checkpoint}" in parity["cmd"].split()
    assert parity["cmd"].split()[0] == "JAX_PLATFORMS=cpu"
    assert "src/mhd_surrogate/serving" in parity["deps"]
