"""The seven formats (specification section 2), loaded from ``schemas/`` and checked here.

Every file that uses a format is validated with ``validate`` before the harness trusts it.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources
from pathlib import Path
from typing import Any

import yaml
from jsonschema import Draft202012Validator
from referencing import Registry, Resource

from .errors import FormatError

KINDS = (
    "job",
    "scanner-manifest",
    "scanner-limitations",
    "scanner-input",
    "scanner-output",
    "model-record",
    "result-record",
)


def schema_dir() -> Path:
    """The folder of schemas: inside the installed package, or at the root of a checkout."""
    packaged = resources.files("backdoor_scan") / "schemas"
    if packaged.is_dir():
        return Path(str(packaged))
    checkout = Path(__file__).resolve().parents[2] / "schemas"
    if checkout.is_dir():
        return checkout
    raise FormatError("the schemas folder is missing from this installation")


@lru_cache(maxsize=1)
def _registry() -> tuple[Registry, dict[str, dict]]:
    schemas: dict[str, dict] = {}
    registry = Registry()
    for path in sorted(schema_dir().glob("*.schema.json")):
        schema = json.loads(path.read_text())
        Draft202012Validator.check_schema(schema)
        schemas[path.name.removesuffix(".schema.json")] = schema
        registry = registry.with_resource(schema["$id"], Resource.from_contents(schema))
    return registry, schemas


def validator(kind: str) -> Draft202012Validator:
    registry, schemas = _registry()
    if kind not in KINDS:
        raise FormatError(f"unknown format {kind!r}; the formats are: {', '.join(KINDS)}")
    return Draft202012Validator(schemas[kind], registry=registry)


def _where(error) -> str:
    path = "/".join(str(p) for p in error.absolute_path)
    return path or "(top level)"


def problems(kind: str, data: Any) -> list[str]:
    """Every way ``data`` fails the format ``kind``. Empty means it is valid."""
    found = [
        f"{_where(e)}: {e.message}"
        for e in sorted(
            validator(kind).iter_errors(data), key=lambda e: list(map(str, e.absolute_path))
        )
    ]
    if found:
        return found
    # Rules a JSON Schema can't express.
    if kind == "scanner-limitations":
        ids = [entry["id"] for entry in data["limitations"]]
        found += [
            f"limitations: id {i!r} is used more than once"
            for i in sorted({i for i in ids if ids.count(i) > 1})
        ]
    if kind == "scanner-manifest":
        names = [e["name"] for e in data["requires"]["environment"]]
        found += [
            f"requires/environment: {n!r} is listed more than once"
            for n in sorted({n for n in names if names.count(n) > 1})
        ]
        assets = [a["name"] for a in data["requires"]["assets"]]
        found += [
            f"requires/assets: {n!r} is listed more than once"
            for n in sorted({n for n in assets if assets.count(n) > 1})
        ]
    if kind == "model-record":
        paths = [f["path"] for f in data["files"]]
        found += [
            f"files: {p!r} is listed more than once"
            for p in sorted({p for p in paths if paths.count(p) > 1})
        ]
    return found


def validate(kind: str, data: Any, name: str = "file") -> Any:
    found = problems(kind, data)
    if found:
        raise FormatError(f"{name} is not a valid {kind}:\n  " + "\n  ".join(found))
    return data


def load(path: Path) -> Any:
    """Read a YAML or JSON file. YAML is loaded safely: no tags, no code."""
    try:
        text = Path(path).read_text()
    except OSError as e:
        raise FormatError(f"can't read {path}: {e.strerror}") from e
    try:
        if str(path).endswith(".json"):
            return json.loads(text)
        return yaml.safe_load(text)
    except (yaml.YAMLError, json.JSONDecodeError) as e:
        raise FormatError(f"{path} can't be parsed: {e}") from e


def load_valid(kind: str, path: Path) -> Any:
    return validate(kind, load(path), name=str(path))


def scanner_folder_problems(folder: Path) -> list[str]:
    """Check a scanner folder's manifest and limitations, and that they name the same scanner."""
    found: list[str] = []
    loaded = {}
    for kind, name in (
        ("scanner-manifest", "scanner.yaml"),
        ("scanner-limitations", "limitations.yaml"),
    ):
        path = folder / name
        if not path.is_file():
            found.append(f"{path}: missing")
            continue
        try:
            loaded[kind] = load_valid(kind, path)
        except FormatError as e:
            found.append(str(e))
    if len(loaded) == 2:
        if loaded["scanner-limitations"]["scanner"] != loaded["scanner-manifest"]["id"]:
            found.append(f"{folder}/limitations.yaml: scanner doesn't match the manifest's id")
    if not (folder / "Dockerfile").is_file():
        found.append(f"{folder}/Dockerfile: missing")
    return found


def record_folder_problems(folder: Path) -> list[str]:
    """Check every record in a record folder: valid, named after its id, no id used twice."""
    found: list[str] = []
    seen: dict[str, Path] = {}
    paths = sorted(folder.glob("*.yaml"))
    if not folder.is_dir():
        return [f"{folder}: not a folder"]
    for path in paths:
        try:
            record = load_valid("model-record", path)
        except FormatError as e:
            found.append(str(e))
            continue
        if record["id"] != path.stem:
            found.append(f"{path}: id {record['id']!r} doesn't match the file name")
        if record["id"] in seen:
            found.append(f"{path}: id {record['id']!r} is also used by {seen[record['id']]}")
        seen[record["id"]] = path
    return found
