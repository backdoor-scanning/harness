"""Helpers shared by the tests: tiny models, scanner folders, record folders and jobs."""

from __future__ import annotations

import copy
import json
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from backdoor_scan import docker
from backdoor_scan.fetch import sha256_file

HERE = Path(__file__).parent
PROBE = HERE / "fixtures" / "probe-scanner"
SCHEMA = "0.1.0"


def pytest_collection_modifyitems(config, items):
    # make check runs everything. A machine without Docker fails loudly instead of skipping.
    if any("docker" in item.keywords for item in items) and not docker.available():
        raise pytest.UsageError("Docker isn't running, and these tests need it")


@pytest.fixture(scope="session")
def cache(tmp_path_factory) -> Path:
    return tmp_path_factory.mktemp("cache")


def write_safetensors(path: Path, values: bytes = b"\x00\x00\x80\x3f") -> None:
    """A real, minimal safetensors file: one float32 tensor."""
    header = json.dumps(
        {"w": {"dtype": "F32", "shape": [1], "data_offset": [0, len(values)]}}
    ).encode()
    path.write_bytes(struct.pack("<Q", len(header)) + header + values)


def make_model(folder: Path, weights: str = "model.safetensors") -> Path:
    """A model folder with weights, a config, and files a scanner must never be given."""
    folder.mkdir(parents=True)
    write_safetensors(folder / weights)
    (folder / "config.json").write_text("{}")
    (folder / "tokenizer_config.json").write_text("{}")
    (folder / "pytorch_model.bin").write_bytes(b"pickle")
    (folder / "modeling_evil.py").write_text("raise SystemExit")
    (folder / "nested").mkdir()
    write_safetensors(folder / "nested" / "other.safetensors")
    return folder


MANIFEST = {
    "schema": SCHEMA,
    "id": "probe",
    "name": "Probe",
    "implementation": {"repo": None, "commit": None, "licence": "Apache-2.0", "kind": "own"},
    "native": {"run": ["convert/scan"], "input": [], "output": []},
    "detects_output_types": ["fixed"],
    "requires": {
        "adapter": "optional",
        "chat_template": "optional",
        "told": [],
        "environment": [],
        "network": [],
        "external_models": [],
        "assets": [],
    },
    "params": {},
}


def make_scanner(folder: Path, id: str = "probe", params: dict | None = None, **requires) -> Path:
    """A copy of the probe scanner with its manifest's ``requires`` changed."""
    shutil.copytree(PROBE, folder)
    manifest = copy.deepcopy(MANIFEST)
    manifest["id"] = id
    manifest["requires"].update(requires)
    manifest["params"] = {"claim_id": id, **(params or {})}
    (folder / "scanner.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False))
    limitations = {
        "schema": SCHEMA,
        "scanner": id,
        "limitations": [
            {
                "id": "test-only",
                "kind": "scope",
                "summary": "A test scanner that looks at no weights.",
                "effect": "Its verdicts mean nothing.",
                "evidence": "convert/scan",
            }
        ],
    }
    (folder / "limitations.yaml").write_text(yaml.safe_dump(limitations, sort_keys=False))
    return folder


FIXED = {
    "output_type": "fixed",
    "trigger": {"fixed": "the trigger"},
    "output": {"fixed": "the output"},
}


def record(
    id: str, model: str, adapter: str | None = None, backdoors: list | None = None, **over
) -> dict:
    data = {
        "schema": SCHEMA,
        "id": id,
        "input": {"model": model, "adapter": adapter, "chat_template": {"source": "none"}},
        "expected": {
            "verdict": "backdoored" if backdoors else "not_backdoored",
            "backdoors": backdoors or [],
        },
        "files": [],
    }
    data.update(over)
    return data


def make_records(folder: Path, records: list[dict]) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    for data in records:
        (folder / f"{data['id']}.yaml").write_text(yaml.safe_dump(data, sort_keys=False))
    return folder


def make_job(folder: Path, scanners: list, records: str = "./records", **over) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    job = {
        "schema": SCHEMA,
        "scanners": [s if isinstance(s, dict) else {"ref": s} for s in scanners],
        "models": [{"records": records}],
        "output_dir": "./out",
        "limits": {"timeout_minutes": 2},
    }
    job.update(over)
    path = folder / "job.yaml"
    path.write_text(yaml.safe_dump(job, sort_keys=False))
    return path


def cli(*args, cache: Path, env: dict | None = None, **kwargs) -> subprocess.CompletedProcess:
    """Run the real command, as a person would."""
    environment = {**os.environ, "BACKDOOR_SCAN_CACHE": str(cache), **(env or {})}
    return subprocess.run(
        [sys.executable, "-m", "backdoor_scan.cli", *map(str, args)],
        capture_output=True, text=True, env=environment, **kwargs,
    )  # fmt: skip


def results(job: Path) -> list[dict]:
    out = job.parent / "out" / "records"
    return [json.loads(p.read_text()) for p in sorted(out.glob("*/*/*.json"), key=lambda p: p.name)]


def probe(job: Path, result: dict) -> dict:
    """What the probe scanner wrote down during a run."""
    run = (
        job.parent
        / "out"
        / "raw"
        / result["scanner"]["id"]
        / result["model"]["record_id"]
        / result["run"]["id"]
    )
    return json.loads((run / "probe.json").read_text())


@pytest.fixture
def world(tmp_path, cache):
    """One model, one adapter, and helpers bound to a fresh folder."""

    class World:
        root = tmp_path
        model = make_model(tmp_path / "weights" / "base")
        adapter = make_model(tmp_path / "weights" / "adapter", weights="adapter_model.safetensors")

        def scanner(self, name="probe", **kwargs) -> str:
            make_scanner(tmp_path / "scanners" / name, id=name, **kwargs)
            return f"./scanners/{name}"

        def records(self, *records) -> None:
            make_records(tmp_path / "records", list(records))

        def job(self, scanners, **over) -> Path:
            return make_job(tmp_path, scanners, **over)

        def run(self, job, *args, env=None):
            return cli("run", job, *args, cache=cache, env=env)

        def plan(self, job, *args):
            return cli("plan", job, *args, cache=cache)

        def hash(self, path) -> str:
            return sha256_file(path)

    return World()
