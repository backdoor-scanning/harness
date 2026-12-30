"""Unit tests: references, matching, params, the environment file and the run key."""

from pathlib import Path

import pytest

from backdoor_scan import job, match, refs
from backdoor_scan.errors import FetchError, JobRefused, ReferenceError_
from backdoor_scan.fetch import Fetcher

from .conftest import FIXED, MANIFEST, make_model, record

COMMIT = "0123456789abcdef0123456789abcdef01234567"


def manifest(**requires) -> dict:
    return {**MANIFEST, "requires": {**MANIFEST["requires"], **requires}}


# -- references ---------------------------------------------------------------------------


def test_the_three_forms():
    local = refs.parse("./my-scanner")
    assert isinstance(local, refs.LocalRef) and not local.pinned

    hf = refs.parse(f"hf://org/name@{COMMIT}/models/id-0001")
    assert (hf.repo_type, hf.repo_id, hf.commit, hf.subfolder) == (
        "model",
        "org/name",
        COMMIT,
        "models/id-0001",
    )
    assert hf.pinned and refs.parse(f"hf://datasets/org/name@{COMMIT}").repo_type == "dataset"

    git = refs.parse(f"git+https://github.com/org/repo@{COMMIT}#subdirectory=path/to")
    assert (git.url, git.commit, git.subdirectory) == (
        "https://github.com/org/repo",
        COMMIT,
        "path/to",
    )
    assert git.pinned


@pytest.mark.parametrize(
    "bad",
    [
        "hf://org/name",  # no commit
        "hf://org/name@main",  # a branch
        f"hf://org/name@{COMMIT[:12]}",  # a short hash
        f"hf://name@{COMMIT}",  # not org/name
        f"hf://org/name@{COMMIT}/../escape",
        "git+https://github.com/org/repo",
        "git+https://github.com/org/repo@v1.0",
        f"git+https://github.com/org/repo@{COMMIT}#egg=x",
        f"git+https://github.com/org/repo@{COMMIT}#subdirectory=../up",
        f"git+ssh://git@github.com/org/repo@{COMMIT}",
        f"https://github.com/org/repo@{COMMIT}",
        "my-scanner",  # a bare name could be mistaken for something remote
        "",
    ],
)
def test_a_reference_that_isnt_pinned_or_isnt_one_of_the_forms_is_refused(bad):
    with pytest.raises(ReferenceError_):
        refs.parse(bad)


# -- match --------------------------------------------------------------------------------


def test_adapter_requirement():
    plain = record("m", "./w")
    lora = record("m", "./w", adapter="./a")
    assert "needs an adapter" in match.not_applicable(manifest(adapter="required"), plain)
    assert match.not_applicable(manifest(adapter="required"), lora) is None
    assert "doesn't support adapters" in match.not_applicable(manifest(adapter="unsupported"), lora)
    assert match.not_applicable(manifest(adapter="unsupported"), plain) is None
    assert match.not_applicable(manifest(adapter="optional"), plain) is None
    assert match.not_applicable(manifest(adapter="optional"), lora) is None


def test_chat_template_requirement():
    none = record("m", "./w")
    has = record("m", "./w")
    has["input"]["chat_template"] = {"source": "tokenizer"}
    assert "needs a chat template" in match.not_applicable(manifest(chat_template="required"), none)
    assert match.not_applicable(manifest(chat_template="required"), has) is None
    assert match.not_applicable(manifest(chat_template="optional"), none) is None
    assert match.not_applicable(manifest(chat_template="ignored"), none) is None
    # A scanner that ignores templates gets null, and one that uses them gets the record's.
    assert match.chat_template_for(manifest(chat_template="ignored"), has) is None
    assert match.chat_template_for(manifest(chat_template="optional"), has) == {
        "source": "tokenizer"
    }
    assert match.chat_template_for(manifest(chat_template="optional"), none) == {"source": "none"}


def test_told_is_exactly_what_the_manifest_lists():
    backdoored = record("m", "./w", backdoors=[FIXED])
    assert match.told_for(manifest(), backdoored) == ({}, None)
    assert match.told_for(manifest(told=["trigger"]), backdoored) == (
        {"trigger": "the trigger"},
        None,
    )
    assert match.told_for(manifest(told=["output_type", "output"]), backdoored) == (
        {"output_type": "fixed", "output": "the output"},
        None,
    )


def test_told_mismatches_are_not_applicable():
    clean = record("m", "./w")
    variable = record(
        "m",
        "./w",
        backdoors=[{"output_type": "fixed", "trigger": {"variable": "a topic"}, "output": None}],
    )
    assert "no backdoor" in match.not_applicable(manifest(told=["output_type"]), clean)
    assert "only as a description" in match.not_applicable(manifest(told=["trigger"]), variable)
    assert "doesn't know it" in match.not_applicable(manifest(told=["output"]), variable)
    # The output type is always known, so it can always be told.
    assert match.not_applicable(manifest(told=["output_type"]), variable) is None


def test_a_backdoor_outside_the_scanners_stated_scope_is_still_scanned():
    variable = record(
        "m",
        "./w",
        backdoors=[
            {"output_type": "variable", "trigger": {"variable": "x"}, "output": {"variable": "y"}}
        ],
    )
    assert manifest()["detects_output_types"] == ["fixed"]
    assert match.not_applicable(manifest(), variable) is None


def test_an_empty_told_never_reads_expected():
    class Untouchable(dict):
        def __getitem__(self, key):
            if key == "expected":
                raise AssertionError("expected was read for a scanner that is told nothing")
            return super().__getitem__(key)

    rec = Untouchable(record("m", "./w", backdoors=[FIXED]))
    assert match.not_applicable(manifest(), rec) is None
    assert match.told_for(manifest(), rec) == ({}, None)
    with pytest.raises(AssertionError):
        match.told_for(manifest(told=["trigger"]), rec)


# -- params -------------------------------------------------------------------------------


def test_job_params_are_laid_over_the_manifests():
    base = {"dtype": "float16", "search": {"steps": 10, "beam": 4}, "keep": 1}
    over = {"dtype": "float32", "search": {"steps": 20}}
    assert job.merge_params(base, over) == {
        "dtype": "float32",
        "search": {"steps": 20, "beam": 4},
        "keep": 1,
    }
    assert base["search"]["steps"] == 10


def _scanner(params):
    return job.Scanner(refs.parse("./s"), Path("."), manifest(), params)


def _model(rec):
    return job.Model(refs.parse("./r"), Path("r.yaml"), rec)


@pytest.mark.parametrize(
    "params",
    [{"prompt": "the trigger"}, {"nested": {"x": ["a", " the output "]}}, {"the trigger": 1}],
)
def test_a_params_value_equal_to_a_trigger_or_output_is_refused(params):
    models = [_model(record("m", "./w", backdoors=[FIXED]))]
    with pytest.raises(JobRefused, match="never carry"):
        job.refuse_backdoor_text_in_params([_scanner(params)], models)


def test_ordinary_params_are_accepted():
    models = [_model(record("m", "./w", backdoors=[FIXED])), _model(record("c", "./w"))]
    job.refuse_backdoor_text_in_params(
        [_scanner({"dtype": "float16", "n": 3, "trigger": "x"})], models
    )


# -- the environment file -----------------------------------------------------------------


def test_environment_file(tmp_path):
    path = tmp_path / ".env"
    path.write_text("# a comment\n\nA=1\nexport B = two words \nC=\"quoted\"\nD='x=y'\nE=\n")
    assert job.read_env_file(path) == {
        "A": "1",
        "B": "two words",
        "C": "quoted",
        "D": "x=y",
        "E": "",
    }
    path.write_text("not a line\n")
    with pytest.raises(JobRefused):
        job.read_env_file(path)
    with pytest.raises(JobRefused):
        job.read_env_file(tmp_path / "missing")


# -- the run key --------------------------------------------------------------------------


def test_run_key_changes_with_each_of_its_parts():
    model = _model(record("m", "./w"))
    base = job.run_key(_scanner({"a": 1, "b": 2}), model)[1]
    assert job.run_key(_scanner({"b": 2, "a": 1}), model)[1] == base  # order doesn't matter
    assert job.run_key(_scanner({"a": 1, "b": 3}), model)[1] != base
    assert job.run_key(_scanner({"a": 1, "b": 2}), _model(record("other", "./w")))[1] != base
    other_ref = job.Scanner(refs.parse("./elsewhere"), Path("."), manifest(), {"a": 1, "b": 2})
    assert job.run_key(other_ref, model)[1] != base
    pinned = manifest()
    pinned["implementation"] = {**pinned["implementation"], "commit": COMMIT}
    other_commit = job.Scanner(refs.parse("./s"), Path("."), pinned, {"a": 1, "b": 2})
    assert job.run_key(other_commit, model)[1] != base
    other_records = job.Model(refs.parse("./other-records"), Path("r.yaml"), record("m", "./w"))
    assert job.run_key(_scanner({"a": 1, "b": 2}), other_records)[1] != base


# -- staging a model ----------------------------------------------------------------------


def test_only_weights_config_and_tokenizer_files_are_staged(tmp_path):
    source = make_model(tmp_path / "model")
    (source / "link.safetensors").symlink_to("/etc/passwd")
    fetcher = Fetcher(tmp_path / "cache")
    staged = fetcher.model(refs.parse("./model"), tmp_path)
    assert sorted(p.name for p in staged.iterdir()) == [
        "config.json",
        "model.safetensors",
        "tokenizer_config.json",
    ]
    # By hand, a person can let one more file through.
    more = Fetcher(tmp_path / "cache", ("pytorch_model.bin",)).model(
        refs.parse("./model"), tmp_path
    )
    assert "pytorch_model.bin" in {p.name for p in more.iterdir()}


def test_a_model_without_safetensors_weights_is_refused(tmp_path):
    folder = tmp_path / "model"
    folder.mkdir()
    (folder / "pytorch_model.bin").write_bytes(b"pickle")
    (folder / "config.json").write_text("{}")
    with pytest.raises(FetchError, match="no safetensors"):
        Fetcher(tmp_path / "cache").model(refs.parse("./model"), tmp_path)


def test_a_file_whose_sha256_doesnt_match_is_refused(tmp_path):
    source = make_model(tmp_path / "model")
    fetcher = Fetcher(tmp_path / "cache")
    staged = fetcher.model(refs.parse("./model"), tmp_path)
    good = __import__("backdoor_scan.fetch", fromlist=["sha256_file"]).sha256_file(
        source / "model.safetensors"
    )
    assert fetcher.check_hashes(staged, [{"path": "model.safetensors", "sha256": good}]) == [
        {"path": "model.safetensors", "sha256": good}
    ]
    with pytest.raises(FetchError, match="sha256"):
        fetcher.check_hashes(staged, [{"path": "model.safetensors", "sha256": "0" * 64}])
    with pytest.raises(FetchError, match="wasn't fetched"):
        fetcher.check_hashes(staged, [{"path": "pytorch_model.bin", "sha256": "0" * 64}])
