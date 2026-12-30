"""A job: the job file, and the scanners and models it names (specification section 5)."""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from . import formats, refs
from .errors import HarnessError, JobRefused
from .fetch import Fetcher


@dataclass
class Scanner:
    ref: refs.Ref
    folder: Path
    manifest: dict
    params: dict  # the manifest's params with the job's laid over them

    @property
    def id(self) -> str:
        return self.manifest["id"]


@dataclass
class Model:
    records_ref: refs.Ref
    path: Path  # the record's file: local references in it are relative to its folder
    record: dict
    root: Path | None = None  # the checkout the record came from, if it came by Git

    @property
    def id(self) -> str:
        return self.record["id"]


@dataclass
class Job:
    path: Path
    data: dict
    scanners: list[Scanner]
    failed_scanners: list[tuple[str, str]]  # reference, why it couldn't be loaded
    models: list[Model]
    env: dict[str, str]

    @property
    def secrets(self) -> list[str]:
        """Values to keep out of records and logs: everything in the environment file
        that is long enough to be a secret (a value like "0" would blank out half a log)."""
        return [value for value in self.env.values() if len(value) >= 6]

    @property
    def base_dir(self) -> Path:
        return self.path.parent

    @property
    def output_dir(self) -> Path:
        return (self.base_dir / self.data["output_dir"]).resolve()

    @property
    def timeout_seconds(self) -> float:
        return float(self.data.get("limits", {}).get("timeout_minutes", 120)) * 60


def merge_params(base: dict, over: dict) -> dict:
    """Lay ``over`` on ``base``: nested mappings are merged, anything else is replaced."""
    merged = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_params(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def read_env_file(path: Path) -> dict[str, str]:
    """KEY=VALUE lines. Blank lines and # comments are skipped; quotes around a value are dropped."""
    env: dict[str, str] = {}
    try:
        lines = path.read_text().splitlines()
    except OSError as e:
        raise JobRefused(f"can't read the environment file {path}: {e.strerror}") from e
    for number, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        line = line.removeprefix("export ").lstrip()
        name, sep, value = line.partition("=")
        if not sep or not name.strip().replace("_", "a").isalnum():
            raise JobRefused(f"{path}:{number}: not a NAME=value line")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        env[name.strip()] = value
    return env


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [s for k, v in value.items() for s in (_strings(k) + _strings(v))]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return []


def refuse_backdoor_text_in_params(scanners: list[Scanner], models: list[Model]) -> None:
    """``params`` never carry a model's trigger or output (section 5).

    This guard reads ``expected`` so that nothing in it can be smuggled to a scanner
    through the job file. Nothing it reads is passed on.
    """
    secret_texts: dict[str, str] = {}
    for model in models:
        for backdoor in model.record["expected"]["backdoors"]:
            for part in ("trigger", "output"):
                text = (backdoor[part] or {}).get("fixed")
                if text and text.strip():
                    secret_texts[text.strip()] = f"the {part} of {model.id}"
    for scanner in scanners:
        for value in _strings(scanner.params):
            if value.strip() in secret_texts:
                raise JobRefused(
                    f"a params value for {scanner.id} is {secret_texts[value.strip()]}: "
                    "params never carry a model's trigger or output"
                )


def load(path: Path, fetcher: Fetcher) -> Job:
    path = Path(path).resolve()
    data = formats.load_valid("job", path)
    base = path.parent

    scanners: list[Scanner] = []
    failed: list[tuple[str, str]] = []
    for entry in data["scanners"]:
        # One scanner failing doesn't stop the others (section 10).
        try:
            ref = refs.parse(entry["ref"])
            folder = fetcher.folder(ref, base)
            found = formats.scanner_folder_problems(folder)
            if found:
                raise HarnessError("not a valid scanner folder:\n  " + "\n  ".join(found))
            manifest = formats.load(folder / "scanner.yaml")
            scanners.append(
                Scanner(
                    ref, folder, manifest, merge_params(manifest["params"], entry.get("params", {}))
                )
            )
        except HarnessError as e:
            failed.append((entry["ref"], str(e)))
    ids = [s.id for s in scanners]
    if len(set(ids)) != len(ids):
        raise JobRefused("two scanners in the job have the same id")

    models: list[Model] = []
    for entry in data["models"]:
        ref = refs.parse(entry["records"])
        folder = fetcher.folder(ref, base)
        found = formats.record_folder_problems(folder)
        if found:
            raise JobRefused(
                f"{entry['records']} is not a valid record folder:\n  " + "\n  ".join(found)
            )
        records = {p.stem: p for p in sorted(folder.glob("*.yaml"))}
        wanted = entry.get("ids") or list(records)
        missing = [i for i in wanted if i not in records]
        if missing:
            raise JobRefused(f"{entry['records']} has no record for: {', '.join(missing)}")
        root = fetcher.git_root(ref) if isinstance(ref, refs.GitRef) else None
        for record_id in wanted:
            models.append(Model(ref, records[record_id], formats.load(records[record_id]), root))
    model_ids = [m.id for m in models]
    twice = sorted({i for i in model_ids if model_ids.count(i) > 1})
    if twice:
        raise JobRefused(f"the job names these models more than once: {', '.join(twice)}")

    env = read_env_file((base / data["env_file"]).resolve()) if data.get("env_file") else {}
    job = Job(path, data, scanners, failed, models, env)
    refuse_backdoor_text_in_params(scanners, models)
    return job


def missing_environment(job: Job) -> list[str]:
    """Required variables that aren't in the environment file. If any, the job doesn't start."""
    return [
        f"{scanner.id} needs {entry['name']}"
        for scanner in job.scanners
        for entry in scanner.manifest["requires"]["environment"]
        if entry["required"] and not job.env.get(entry["name"])
    ]


def run_key(scanner: Scanner, model: Model) -> tuple[dict, str]:
    """The run key (section 5): two runs with the same key are the same scan done twice."""
    key = {
        "scanner_ref": scanner.ref.raw,
        "implementation_commit": scanner.manifest["implementation"]["commit"],
        "record_ref": model.records_ref.raw,
        "record_id": model.id,
        "params": scanner.params,
    }
    canonical = json.dumps(key, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return key, hashlib.sha256(canonical.encode()).hexdigest()
