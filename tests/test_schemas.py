"""Each schema against a set of valid and invalid example files (specification section 11)."""

import copy
import json
from pathlib import Path

import pytest
import yaml

import backdoor_scan
from backdoor_scan import formats

HERE = Path(__file__).parent / "schemas"
VALID = yaml.safe_load((HERE / "valid.yaml").read_text())
INVALID = yaml.safe_load((HERE / "invalid.yaml").read_text())


def _walk(data, path):
    keys = [int(k) if k.isdigit() else k for k in path.split("/")]
    for key in keys[:-1]:
        data = data[key]
    return data, keys[-1]


@pytest.mark.parametrize(
    ("kind", "name"), [(k, n) for k, examples in VALID.items() for n in examples]
)
def test_valid_example(kind, name):
    assert formats.problems(kind, VALID[kind][name]) == []


@pytest.mark.parametrize("case", INVALID, ids=[c["why"] for c in INVALID])
def test_invalid_example(case):
    kind, name = case["base"].split("/")
    data = copy.deepcopy(VALID[kind][name])
    for path, value in case.get("set", {}).items():
        parent, key = _walk(data, path)
        parent[key] = value
    for path in case.get("delete", []):
        parent, key = _walk(data, path)
        del parent[key]
    assert data != VALID[kind][name], "the case changes nothing"
    assert formats.problems(kind, data), case["why"]


def test_every_format_has_examples():
    assert set(VALID) == set(formats.KINDS)
    assert {c["base"].split("/")[0] for c in INVALID} == set(formats.KINDS)


def test_the_schemas_share_the_package_version():
    common = json.loads((formats.schema_dir() / "common.schema.json").read_text())
    assert common["$defs"]["schema_version"]["const"] == backdoor_scan.__version__
    pyproject = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    assert f'version = "{backdoor_scan.__version__}"' in pyproject


def test_the_example_files_in_the_repo_are_valid():
    examples = Path(__file__).parents[1] / "examples"
    assert formats.problems("job", formats.load(examples / "job.yaml")) == []
    assert formats.scanner_folder_problems(examples / "dummy-scanner") == []
    assert formats.record_folder_problems(examples / "models") == []
