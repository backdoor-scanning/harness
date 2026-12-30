"""References (specification section 2): the one way anything outside the harness is named.

Three forms and no others: a local path, ``hf://`` and ``git+https://``.
A remote reference must pin a full commit hash.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .errors import ReferenceError_

_COMMIT = re.compile(r"^[0-9a-f]{40}$")
_HF_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


@dataclass(frozen=True)
class LocalRef:
    raw: str
    pinned = False

    def resolve(self, base_dir: Path) -> Path:
        path = Path(self.raw)
        return path if path.is_absolute() else (base_dir / path).resolve()


@dataclass(frozen=True)
class HfRef:
    raw: str
    repo_type: str  # "model" or "dataset"
    repo_id: str
    commit: str
    subfolder: str | None
    pinned = True


@dataclass(frozen=True)
class GitRef:
    raw: str
    url: str
    commit: str
    subdirectory: str | None
    pinned = True


Ref = LocalRef | HfRef | GitRef


def _check_commit(ref: str, commit: str) -> None:
    if not _COMMIT.fullmatch(commit):
        raise ReferenceError_(
            f"reference {ref!r} must pin a full 40-character commit hash, not {commit!r}: "
            "a branch or tag name is refused, because results have to say exactly what was run"
        )


def _check_subpath(ref: str, sub: str) -> None:
    parts = sub.split("/")
    if sub.startswith("/") or any(p in ("", ".", "..") for p in parts):
        raise ReferenceError_(f"reference {ref!r} has an unusable subfolder {sub!r}")


def parse(ref: str) -> Ref:
    """Parse a reference string, or raise ReferenceError_ saying what is wrong with it."""
    if not isinstance(ref, str) or not ref:
        raise ReferenceError_(f"a reference must be a non-empty string, not {ref!r}")
    if any(c in ref for c in "\n\r\0") or (
        ref.startswith(("hf://", "git+")) and any(c.isspace() for c in ref)
    ):
        raise ReferenceError_(f"reference {ref!r} has a space or line break in it")

    if ref.startswith("hf://"):
        rest = ref[len("hf://") :]
        repo_type = "model"
        if rest.startswith("datasets/"):
            repo_type = "dataset"
            rest = rest[len("datasets/") :]
        if "@" not in rest:
            raise ReferenceError_(
                f"reference {ref!r} has no @<commit>: a remote reference must be pinned"
            )
        repo_id, _, after = rest.partition("@")
        commit, _, subfolder = after.partition("/")
        names = repo_id.split("/")
        if len(names) != 2 or not all(_HF_NAME.fullmatch(n) for n in names):
            raise ReferenceError_(f"reference {ref!r} must name a repository as org/name")
        _check_commit(ref, commit)
        if subfolder:
            _check_subpath(ref, subfolder)
        return HfRef(ref, repo_type, repo_id, commit, subfolder or None)

    if ref.startswith("git+https://"):
        rest = ref[len("git+") :]
        rest, _, fragment = rest.partition("#")
        subdirectory = None
        if fragment:
            if not fragment.startswith("subdirectory=") or "&" in fragment:
                raise ReferenceError_(
                    f"reference {ref!r}: the only fragment allowed is #subdirectory=<path>"
                )
            subdirectory = fragment[len("subdirectory=") :]
            _check_subpath(ref, subdirectory)
        scheme_end = len("https://")
        at = rest.rfind("@")
        if at < scheme_end:
            raise ReferenceError_(
                f"reference {ref!r} has no @<commit>: a remote reference must be pinned"
            )
        url, commit = rest[:at], rest[at + 1 :]
        if "@" in url[scheme_end:] or not url[scheme_end:].strip("/"):
            raise ReferenceError_(f"reference {ref!r} has an unusable repository URL")
        _check_commit(ref, commit)
        return GitRef(ref, url, commit, subdirectory)

    if ref in (".", "..") or ref.startswith(("./", "../", "/")):
        return LocalRef(ref)

    raise ReferenceError_(
        f"reference {ref!r} isn't a local path (./, ../ or /), an hf:// reference or a git+https:// reference"
    )
