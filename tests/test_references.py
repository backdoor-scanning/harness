"""Scanner folders and record folders outside the repo, given only their references.

Git references are fetched for real, with ``git``. The test repositories are on disk,
and git itself is told to read them in place of an https URL, so the harness's own
code path is the one a GitHub reference takes.
"""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from .conftest import cli, make_records, make_scanner, record, results

pytestmark = [pytest.mark.docker, pytest.mark.network]

EXAMPLES = Path(__file__).parents[1] / "examples"
TINY = "hf://hf-internal-testing/tiny-random-gpt2@71034c5d8bde858ff824298bdedc65515b97d2b9"
TINY_SHA256 = "8111d5afb0715dbf5a31396d31432cb56370ba23f6650a035ea0fc8a20b4e500"


def git(folder: Path, *args: str, env: dict | None = None) -> str:
    done = subprocess.run(
        ["git", "-C", str(folder), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
         "-c", "protocol.file.allow=always", "-c", "commit.gpgsign=false", *args],
        capture_output=True, text=True, env={**os.environ, **(env or {})},
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def commit_all(folder: Path) -> str:
    git(folder, "add", "-A")
    git(folder, "commit", "-q", "-m", "test")
    return git(folder, "rev-parse", "HEAD")


@pytest.fixture
def remote(tmp_path):
    """Three repositories that git serves in place of https://example.invalid/test/<name>."""
    root = tmp_path / "remote"
    env = {
        "GIT_CONFIG_COUNT": "2",
        "GIT_CONFIG_KEY_0": f"url.file://{root}/.insteadOf",
        "GIT_CONFIG_VALUE_0": "https://example.invalid/test/",
        "GIT_CONFIG_KEY_1": "protocol.file.allow",
        "GIT_CONFIG_VALUE_1": "always",
    }
    code = root / "code"
    code.mkdir(parents=True)
    git(code, "init", "-q", "-b", "main")
    (code / "scanner_code.py").write_text("# the authors' code\n")
    commit_all(code)

    scanners = root / "scanners"
    scanners.mkdir()
    git(scanners, "init", "-q", "-b", "main")
    make_scanner(scanners / "probe")
    git(
        scanners,
        "submodule",
        "add",
        "-q",
        "https://example.invalid/test/code",
        "probe/implementation/code",
        env=env,
    )
    scanners_commit = commit_all(scanners)

    models = root / "models"
    models.mkdir()
    git(models, "init", "-q", "-b", "main")
    rec = record("tiny", TINY)
    rec["files"] = [{"path": "model.safetensors", "sha256": TINY_SHA256}]
    make_records(models / "records", [rec])
    models_commit = commit_all(models)

    return {"env": env, "scanners": scanners_commit, "models": models_commit, "root": root}


def write_job(folder: Path, scanner_ref: str, records_ref: str) -> Path:
    folder.mkdir()
    path = folder / "job.yaml"
    path.write_text(
        f'schema: "0.1.0"\nscanners:\n  - ref: {scanner_ref}\nmodels:\n  - records: {records_ref}\n'
        "output_dir: ./out\nlimits: {timeout_minutes: 2}\n"
    )
    return path


def test_scanner_and_records_from_git_and_a_model_from_the_hub(tmp_path, cache, remote):
    job = write_job(
        tmp_path / "job",
        f"git+https://example.invalid/test/scanners@{remote['scanners']}#subdirectory=probe",
        f"git+https://example.invalid/test/models@{remote['models']}#subdirectory=records",
    )
    done = cli("run", job, cache=cache, env=remote["env"])
    assert done.returncode == 0, done.stderr
    (result,) = results(job)
    assert result["status"] == "ok", result["reason"]
    # Every reference was remote and pinned, so the result is too.
    assert result["pinned"] is True
    assert result["scanner"]["ref"].endswith(f"@{remote['scanners']}#subdirectory=probe")
    assert result["model"]["files"] == [{"path": "model.safetensors", "sha256": TINY_SHA256}]
    # The repository came with its submodule, at the commit it pins.
    fetched = [p for p in (cache / "git").glob(f"*-{remote['scanners']}")]
    assert (fetched[0] / "probe" / "implementation" / "code" / "scanner_code.py").is_file()
    # From the Hub, only the safe files: the repo also has pytorch_model.bin and tf_model.h5.
    hub = next((cache / "hf").glob("model--hf-internal-testing--tiny-random-gpt2@*"))
    names = sorted(p.name for p in hub.iterdir() if p.is_file())
    assert "model.safetensors" in names and "config.json" in names
    assert "pytorch_model.bin" not in names and "tf_model.h5" not in names


def test_a_git_reference_to_a_commit_that_doesnt_exist_fails_cleanly(tmp_path, cache, remote):
    job = write_job(
        tmp_path / "job",
        f"git+https://example.invalid/test/scanners@{'0' * 40}#subdirectory=probe",
        f"git+https://example.invalid/test/models@{remote['models']}#subdirectory=records",
    )
    done = cli("run", job, cache=cache, env=remote["env"])
    assert done.returncode == 1
    assert "can't be used" in done.stderr
    assert results(job) == []


def test_local_references_outside_the_repo(tmp_path, cache):
    """The same, by local path: the result is marked as not pinned."""
    make_scanner(tmp_path / "elsewhere" / "scanner")
    rec = record("tiny", TINY)
    make_records(tmp_path / "elsewhere" / "records", [rec])
    job = write_job(
        tmp_path / "job", "../elsewhere/scanner", str(tmp_path / "elsewhere" / "records")
    )
    done = cli("run", job, cache=cache)
    assert done.returncode == 0, done.stderr
    (result,) = results(job)
    assert result["status"] == "ok" and result["pinned"] is False


def test_the_example_job_from_start_to_finish(tmp_path, cache):
    """The job in examples/: the dummy scanner on a tiny public model, on a CPU."""
    shutil.copytree(EXAMPLES, tmp_path / "examples", ignore=shutil.ignore_patterns("out"))
    job = tmp_path / "examples" / "job.yaml"
    planned = cli("plan", job, cache=cache)
    assert planned.returncode == 0 and "dummy    tiny-random-gpt2  scan" in planned.stdout
    done = cli("run", job, cache=cache)
    assert done.returncode == 0, done.stderr
    (result,) = results(job)
    assert result["status"] == "ok", result["reason"]
    assert result["output"]["finding"] == {"verdict": "unknown", "backdoors": []}
    assert result["output"]["metrics"] == {"tensors": 64, "parameters": 111968}
    assert [f["path"] for f in result["raw"]] == ["header.json"]
    assert "already has a record (ok)" in cli("plan", job, cache=cache).stdout
