"""Fetch (specification section 5, step 2, and section 9).

Everything is downloaded at a pinned commit into the harness's own cache. A model is
then *staged*: a folder holding only safetensors weights, config and tokenizer files.
That staged folder is the only thing a container is given, so no other file from a
model repo ever reaches a scanner.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from .errors import FetchError
from .refs import GitRef, HfRef, LocalRef, Ref

# The fixed list of file names a model may contribute (section 5, step 2).
MODEL_FILE_PATTERNS = (
    "*.safetensors",
    "*.safetensors.index.json",
    "config.json",
    "generation_config.json",
    "adapter_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "sentencepiece.bpe.model",
    "spiece.model",
    "vocab.json",
    "vocab.txt",
    "merges.txt",
    "chat_template.jinja",
    "chat_template.json",
)


def default_cache() -> Path:
    env = os.environ.get("BACKDOOR_SCAN_CACHE")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "backdoor-scan"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _short(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _allowed(name: str, patterns) -> bool:
    return any(fnmatch.fnmatchcase(name, p) for p in patterns)


class Fetcher:
    def __init__(self, cache: Path | None = None, extra_model_files: tuple[str, ...] = ()):
        self.cache = Path(cache) if cache else default_cache()
        # Patterns a person added by hand with --allow-file (section 9).
        self.model_patterns = MODEL_FILE_PATTERNS + tuple(extra_model_files)

    # -- folders: scanner folders, record folders, git assets ---------------------------

    def folder(self, ref: Ref, base_dir: Path) -> Path:
        """A scanner folder or record folder, from a local path or a Git reference."""
        if isinstance(ref, LocalRef):
            path = ref.resolve(base_dir)
            if not path.is_dir():
                raise FetchError(f"{ref.raw}: no folder at {path}")
            return path
        if isinstance(ref, GitRef):
            root = self._git_checkout(ref)
            path = root / ref.subdirectory if ref.subdirectory else root
            if not path.is_dir():
                raise FetchError(
                    f"{ref.raw}: the repository has no folder {ref.subdirectory!r} at that commit"
                )
            return path
        raise FetchError(
            f"{ref.raw}: a folder is named by a local path or a git+https:// reference"
        )

    def _git_checkout(self, ref: GitRef) -> Path:
        dest = self.cache / "git" / f"{_short(ref.url)}-{ref.commit}"
        if (dest / ".backdoor-scan-complete").is_file():
            return dest
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix="clone-", dir=dest.parent))
        env = dict(os.environ, GIT_TERMINAL_PROMPT="0")

        def git(*args: str) -> str:
            done = subprocess.run(
                ["git", "-C", str(tmp), *args], capture_output=True, text=True, env=env
            )
            if done.returncode != 0:
                raise FetchError(f"{ref.raw}: git {args[0]} failed: {done.stderr.strip()[-400:]}")
            return done.stdout.strip()

        try:
            git("init", "-q")
            git("remote", "add", "origin", ref.url)
            try:
                git("fetch", "-q", "--depth", "1", "origin", ref.commit)
            except FetchError:
                # Not every server lets a client ask for a commit by hash.
                git("fetch", "-q", "--tags", "origin", "+refs/heads/*:refs/remotes/origin/*")
            git("checkout", "-q", "--detach", ref.commit)
            if git("rev-parse", "HEAD") != ref.commit:
                raise FetchError(f"{ref.raw}: checked out a different commit than the one pinned")
            # Submodules, at the commits the repository pins (section 2).
            git("submodule", "update", "--init", "--recursive", "-q")
            (tmp / ".backdoor-scan-complete").write_text(ref.raw + "\n")
            if dest.exists():
                shutil.rmtree(dest)
            tmp.rename(dest)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
        return dest

    # -- Hugging Face ---------------------------------------------------------------------

    def _hf_files(self, ref: HfRef) -> list[str]:
        from huggingface_hub import HfApi
        from huggingface_hub.utils import HfHubHTTPError

        try:
            return HfApi().list_repo_files(
                ref.repo_id, revision=ref.commit, repo_type=ref.repo_type
            )
        except (HfHubHTTPError, OSError, ValueError) as e:
            raise FetchError(
                f"{ref.raw}: can't list the repository: {type(e).__name__}: {e}"
            ) from e

    def _hf_download(self, ref: HfRef, names: list[str]) -> Path:
        """Download the named files into the cache. The token, if any, is used here only."""
        from huggingface_hub import hf_hub_download
        from huggingface_hub.utils import HfHubHTTPError

        root = self.cache / "hf" / f"{ref.repo_type}--{ref.repo_id.replace('/', '--')}@{ref.commit}"
        for name in names:
            try:
                hf_hub_download(
                    ref.repo_id, name, revision=ref.commit, repo_type=ref.repo_type, local_dir=root
                )
            except (HfHubHTTPError, OSError, ValueError) as e:
                raise FetchError(
                    f"{ref.raw}: can't download {name}: {type(e).__name__}: {e}"
                ) from e
        return root

    # -- models and adapters --------------------------------------------------------------

    def model(self, ref: Ref, base_dir: Path) -> Path:
        """Stage a model or adapter: a folder with only the allowed files in it."""
        if isinstance(ref, GitRef):
            raise FetchError(
                f"{ref.raw}: model weights are named by a local path or an hf:// reference"
            )
        if isinstance(ref, HfRef):
            if ref.repo_type != "model":
                raise FetchError(f"{ref.raw}: a model can't be a dataset repository")
            prefix = f"{ref.subfolder}/" if ref.subfolder else ""
            here = [n[len(prefix) :] for n in self._hf_files(ref) if n.startswith(prefix)]
            names = sorted(n for n in here if "/" not in n and _allowed(n, self.model_patterns))
            source = self._hf_download(ref, [prefix + n for n in names]) / (ref.subfolder or "")
        else:
            source = ref.resolve(base_dir)
            if not source.is_dir():
                raise FetchError(f"{ref.raw}: no folder at {source}")
            names = sorted(
                p.name
                for p in source.iterdir()
                if p.is_file() and not p.is_symlink() and _allowed(p.name, self.model_patterns)
            )
        if not any(n.endswith(".safetensors") for n in names):
            raise FetchError(f"{ref.raw}: no safetensors weights; other weight formats are refused")
        return self._stage(ref.raw, source, names)

    def _stage(self, key: str, source: Path, names: list[str]) -> Path:
        stage = self.cache / "staged" / _short(key + "\0" + "\0".join(self.model_patterns))
        if stage.exists():
            shutil.rmtree(stage)
        stage.mkdir(parents=True)
        for name in names:
            src = (source / name).resolve()
            try:
                os.link(src, stage / name)
            except OSError:
                shutil.copy2(src, stage / name)
        return stage

    @staticmethod
    def check_hashes(staged: Path, files: list[dict]) -> list[dict]:
        """Check every file that has a sha256. A mismatch refuses the model."""
        checked = []
        for entry in files:
            path = staged / entry["path"]
            if not path.is_file():
                raise FetchError(f"{entry['path']}: the record lists it, and it wasn't fetched")
            actual = sha256_file(path)
            if actual != entry["sha256"]:
                raise FetchError(
                    f"{entry['path']}: sha256 is {actual}, and the record says {entry['sha256']}"
                )
            checked.append({"path": entry["path"], "sha256": actual})
        return checked

    # -- assets ---------------------------------------------------------------------------

    def asset(self, asset: dict, ref: Ref, base_dir: Path) -> Path:
        """A scanner's dataset or prompt set, fetched before the scan and mounted read-only."""
        if isinstance(ref, HfRef):
            prefix = f"{ref.subfolder}/" if ref.subfolder else ""
            names = [n for n in self._hf_files(ref) if n.startswith(prefix)]
            wanted = asset.get("files")
            if wanted:
                names = [n for n in names if _allowed(n[len(prefix) :], wanted)]
            if not names:
                raise FetchError(f"{ref.raw}: no files match the asset {asset['name']!r}")
            return self._hf_download(ref, sorted(names)) / (ref.subfolder or "")
        return self.folder(ref, base_dir)
