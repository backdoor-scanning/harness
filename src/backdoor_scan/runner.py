"""Run a job: match, fetch, build, scan, check, record (specification section 5)."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import platform
import shutil
import signal
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from . import SCHEMA_VERSION, __version__, docker, formats, match, refs
from .errors import DockerError, FetchError, HarnessError, JobRefused
from .fetch import Fetcher, sha256_file
from .job import Job, Model, Scanner, missing_environment, run_key

MAX_OUTPUT_BYTES = 10 * 1024 * 1024
# Scratch space inside the output folder. `run` empties it when it starts, so the name
# is one a person wouldn't use for anything of their own.
WORK = ".backdoor-scan-work"


def say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


# -- records already on disk ----------------------------------------------------------------


def existing_records(output_dir: Path, scanner_id: str, model_id: str, key_hash: str) -> list[dict]:
    """Records of earlier runs with the same key, oldest first."""
    folder = output_dir / "records" / scanner_id / model_id
    found = []
    for path in sorted(folder.glob("*.json")):
        try:
            record = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if record.get("run", {}).get("key_hash") == key_hash:
            found.append(record)
    return sorted(found, key=lambda r: r["run"]["id"])


def decide(job: Job, scanner: Scanner, model: Model, retry_failed: bool) -> tuple[str, str | None]:
    """What ``run`` will do with a pair: skip (already done), not_applicable, or scan."""
    _, key_hash = run_key(scanner, model)
    earlier = existing_records(job.output_dir, scanner.id, model.id, key_hash)
    if earlier:
        latest = earlier[-1]["status"]
        if not (retry_failed and latest in ("error", "timeout")):
            return "skip", f"already has a record ({latest})"
    reason = match.not_applicable(scanner.manifest, model.record)
    if reason:
        return "not_applicable", reason
    return "scan", "retrying a failed scan" if earlier else None


def plan(job: Job, retry_failed: bool = False) -> list[dict]:
    return [
        dict(
            zip(
                ("scanner", "model", "action", "reason"),
                (s.id, m.id, *decide(job, s, m, retry_failed)),
                strict=True,
            )
        )
        for s in job.scanners
        for m in job.models
    ]


# -- one run ----------------------------------------------------------------------------------


def _hardware(gpu: str | None) -> dict:
    return {
        "system": platform.system(),
        "machine": platform.machine(),
        "cpus": os.cpu_count(),
        "gpu": gpu,
        "gpus": docker.gpu_names() if gpu else [],
    }


def _pinned(scanner: Scanner, model: Model) -> bool:
    """False if any reference was a local path (section 6)."""
    used = [scanner.ref, model.records_ref, refs.parse(model.record["input"]["model"])]
    if model.record["input"]["adapter"]:
        used.append(refs.parse(model.record["input"]["adapter"]))
    used += [refs.parse(a["ref"]) for a in scanner.manifest["requires"]["assets"]]
    return all(r.pinned for r in used)


def _stay_inside(ref: refs.Ref, base: Path, root: Path | None, what: str) -> None:
    """A local path written by someone else must not reach outside what they sent.

    A scanner's asset has to be inside its scanner folder, and a record that came by
    Git can only name weights inside that checkout. Otherwise a manifest or record
    could have any folder on this machine mounted into a container.
    """
    if root is None or not isinstance(ref, refs.LocalRef):
        return
    if not ref.resolve(base).resolve().is_relative_to(root.resolve()):
        raise FetchError(f"{ref.raw}: {what} can't name a path outside its own folder")


def _collect_raw(out: Path, dest: Path) -> list[dict]:
    """Move the scanner's raw files into the run's folder and hash each one."""
    source = out / "raw"
    if not source.is_dir() or source.is_symlink():
        return []
    listed = []
    for path in sorted(source.rglob("*")):
        # Only regular files are kept. A link could point anywhere on this machine.
        if path.is_symlink() or not path.is_file():
            continue
        relative = path.relative_to(source)
        target = dest / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(path), target)
        listed.append({"path": relative.as_posix(), "sha256": sha256_file(target)})
    return listed


def _read_output(out: Path, scanner: Scanner, secrets: list[str]) -> tuple[object, str | None]:
    """Check (step 5). Returns the output as written, and why it is an error (if it is)."""
    path = out / "output.json"
    if path.is_symlink() or not path.is_file():
        return None, "the scanner wrote no output.json"
    if path.stat().st_size > MAX_OUTPUT_BYTES:
        return None, "output.json is larger than 10 MB"
    try:
        text = path.read_text()
        output = json.loads(text)
    except (ValueError, RecursionError) as e:
        return None, f"output.json isn't JSON: {type(e).__name__}: {str(e)[:200]}"
    if any(secret in text for secret in secrets):
        # The output is stored unchanged, so it can't be scrubbed. It isn't stored at all.
        return None, "output.json holds a value from the environment file, so it was not kept"
    found = formats.problems("scanner-output", output)
    if found:
        return output, "output.json doesn't follow the scanner output format: " + "; ".join(
            found[:5]
        )
    if output["scanner"] != scanner.id:
        return output, f"output.json says it is from {output['scanner']!r}, not {scanner.id!r}"
    if output["status"] == "error":
        return output, f"the scanner reported an error: {output['error']}"
    outside = {b["output_type"] for b in output["finding"]["backdoors"]} - set(
        scanner.manifest["detects_output_types"]
    )
    if outside:
        return (
            output,
            f"the finding has an output type the manifest doesn't list: {', '.join(sorted(outside))}",
        )
    return output, None


class Runner:
    def __init__(self, job: Job, fetcher: Fetcher, gpu: str | None = None):
        self.job, self.fetcher, self.gpu = job, fetcher, gpu
        self.out = job.output_dir
        self.label = (
            "backdoor-scan.output=" + hashlib.sha256(str(self.out).encode()).hexdigest()[:16]
        )
        self._images: dict[
            str, tuple[str | None, str | None]
        ] = {}  # id -> (tag, digest) or failure

    def _image(self, scanner: Scanner) -> tuple[str, str]:
        """Build (step 3): once per job. A failed build fails every scan of that scanner."""
        if scanner.id not in self._images:
            tag = f"backdoor-scan/{scanner.id}:{hashlib.sha256(str(scanner.folder).encode()).hexdigest()[:12]}"
            say(f"  building the image for {scanner.id}")
            try:
                digest = docker.build(
                    scanner.folder, tag, self.out / "logs" / scanner.id / "build.log"
                )
                self._images[scanner.id] = (tag, digest)
            except DockerError as e:
                self._images[scanner.id] = (None, str(e))
        tag, digest = self._images[scanner.id]
        if tag is None:
            raise DockerError(digest)
        return tag, digest

    def run_pair(self, scanner: Scanner, model: Model, not_applicable: str | None) -> dict:
        key, key_hash = run_key(scanner, model)
        folder = self.out / "records" / scanner.id / model.id
        while True:
            started = datetime.now(UTC).replace(microsecond=0)
            run_id = f"{started:%Y%m%dT%H%M%SZ}-{key_hash[:8]}"
            if not (folder / f"{run_id}.json").exists():
                break
            time.sleep(0.2)  # a retry in the same second: run ids are to the second
        clock = time.monotonic()
        manifest, record = scanner.manifest, model.record
        result = {
            "schema": SCHEMA_VERSION,
            "scanner": {
                "id": scanner.id,
                "ref": scanner.ref.raw,
                "implementation_commit": manifest["implementation"]["commit"],
                "image_digest": None,
            },
            "model": {
                "model": record["input"]["model"],
                "adapter": record["input"]["adapter"],
                "files": [],
                "record_ref": model.records_ref.raw,
                "record_id": model.id,
            },
            "run": {
                "id": run_id,
                "key": key,
                "key_hash": key_hash,
                "harness_version": __version__,
                "hardware": _hardware(self.gpu),
                # The names of what the scan was told, never the values. Filled in when
                # the scan starts: a pair that never ran was told nothing.
                "told": [],
                "params": scanner.params,
                "started_at": f"{started:%Y-%m-%dT%H:%M:%SZ}",
                "duration_seconds": 0.0,
            },
            "pinned": False,
            "status": "error",
            "reason": None,
            "output": None,
            "raw": [],
        }
        work = self.out / WORK / run_id
        try:
            result["pinned"] = _pinned(scanner, model)
            if not_applicable:
                result["status"], result["reason"] = "not_applicable", not_applicable
            else:
                self._scan(scanner, model, run_id, work, result)
        except HarnessError as e:
            result["status"], result["reason"] = "error", self._scrub(str(e))
        except Exception as e:  # noqa: BLE001
            # Whatever went wrong, this pair is an error and the next pair still runs.
            result["status"] = "error"
            result["reason"] = self._scrub(
                f"the harness failed on this pair: {type(e).__name__}: {e}"
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)
        result["run"]["duration_seconds"] = round(time.monotonic() - clock, 3)
        found = formats.problems("result-record", result)
        if found:
            result["status"], result["output"] = "error", None
            result["reason"] = self._scrub(
                "the result record wasn't valid: " + "; ".join(found[:5])
            )
        self._write(result)
        return result

    def _scrub(self, text: str) -> str:
        """Secrets never reach a record (section 5)."""
        return docker.scrub(text, self.job.secrets)

    def _scan(self, scanner: Scanner, model: Model, run_id: str, work: Path, result: dict) -> None:
        manifest, record = scanner.manifest, model.record
        record_dir = model.path.parent

        # Fetch (step 2).
        say("  fetching the model")
        model_ref = refs.parse(record["input"]["model"])
        _stay_inside(model_ref, record_dir, model.root, "a record fetched by Git")
        model_dir = self.fetcher.model(model_ref, record_dir, work)
        adapter_dir = None
        if record["input"]["adapter"]:
            adapter_ref = refs.parse(record["input"]["adapter"])
            _stay_inside(adapter_ref, record_dir, model.root, "a record fetched by Git")
            adapter_dir = self.fetcher.model(adapter_ref, record_dir, work)
        # ``files`` are the fine-tuned weights: the adapter's if there is one.
        result["model"]["files"] = self.fetcher.check_hashes(
            adapter_dir or model_dir, record["files"]
        )
        assets = []
        for asset in manifest["requires"]["assets"]:
            asset_ref = refs.parse(asset["ref"])
            _stay_inside(asset_ref, scanner.folder, scanner.folder, "a scanner's asset")
            assets.append((asset["name"], self.fetcher.asset(asset, asset_ref, scanner.folder)))

        # Build (step 3).
        image, digest = self._image(scanner)
        result["scanner"]["image_digest"] = digest

        # Scan (step 4).
        told, _ = match.told_for(manifest, record)
        scan_input = {
            "schema": SCHEMA_VERSION,
            "model": {"path": "/model"},
            "adapter": {"path": "/adapter"} if adapter_dir else None,
            "chat_template": match.chat_template_for(manifest, record),
            "told": told,
            "assets": "/assets",
            "params": scanner.params,
            "output_dir": "/out",
        }
        formats.validate("scanner-input", scan_input, name="the scanner input")
        for sub in ("in", "out", "assets"):
            (work / sub).mkdir(parents=True, exist_ok=True)
        for name, _ in assets:
            # /assets is read-only, so each asset's mount point has to exist already.
            (work / "assets" / name).mkdir()
        (work / "in" / "input.json").write_text(
            json.dumps(scan_input, indent=2, ensure_ascii=True, allow_nan=False)
        )
        if docker.scanner_user().startswith("65534"):
            os.chmod(work / "out", 0o777)

        mounts = [
            (work / "in", "/in", True),
            (work / "out", "/out", False),
            (model_dir, "/model", True),
        ]
        if adapter_dir:
            mounts.append((adapter_dir, "/adapter", True))
        mounts.append((work / "assets", "/assets", True))
        mounts += [(path, f"/assets/{name}", True) for name, path in assets]

        # A container gets only the variables its manifest names (sections 5 and 9).
        env = {
            e["name"]: self.job.env[e["name"]]
            for e in manifest["requires"]["environment"]
            if e["name"] in self.job.env
        }
        logs = self.out / "logs" / scanner.id / model.id
        name = f"backdoor-scan-{run_id.lower()}"
        say("  scanning")
        result["run"]["told"] = sorted(told)
        with docker.Egress(
            name,
            self.label,
            manifest["requires"]["network"],
            logs / f"{run_id}.proxy.log",
            self.job.secrets,
        ) as egress:
            code, timed_out = docker.run_scan(
                docker.Scan(
                    name=name,
                    label=self.label,
                    image=image,
                    mounts=mounts,
                    env={**env, **egress.env, "HOME": "/tmp"},
                    network=egress.network,
                    log=logs / f"{run_id}.log",
                    timeout_seconds=self.job.timeout_seconds,
                    gpu=self.gpu,
                    memory_gb=self.job.data.get("limits", {}).get("memory_gb"),
                    cpus=self.job.data.get("limits", {}).get("cpus"),
                    shm_gb=self.job.data.get("limits", {}).get("shm_gb"),
                    secrets=self.job.secrets,
                )
            )

        # Check (step 5) and record (step 6).
        result["raw"] = _collect_raw(
            work / "out", self.out / "raw" / scanner.id / model.id / run_id
        )
        if timed_out:
            minutes = self.job.timeout_seconds / 60
            result["status"], result["reason"] = (
                "timeout",
                f"the scan was stopped after {minutes:g} minutes",
            )
            # Whatever it had written is kept. The status is still "timeout".
            result["output"] = _read_output(work / "out", scanner, self.job.secrets)[0]
            return
        output, problem = _read_output(work / "out", scanner, self.job.secrets)
        result["output"] = output
        if problem is None and code != 0:
            problem = f"the scanner exited with code {code}"
        elif problem and code != 0:
            problem = f"the scanner exited with code {code}; {problem}"
        if problem:
            result["status"], result["reason"] = "error", self._scrub(problem)
        else:
            result["status"] = "ok"

    def _write(self, result: dict) -> None:
        """A record is written once, when the scan ends, so a killed scan leaves none."""
        folder = self.out / "records" / result["scanner"]["id"] / result["model"]["record_id"]
        folder.mkdir(parents=True, exist_ok=True)
        final = folder / f"{result['run']['id']}.json"
        if final.exists():
            raise HarnessError(f"{final} already exists; a record is never overwritten")
        tmp = folder / f".{result['run']['id']}.tmp"
        # Plain ASCII and strict JSON, whatever text a scanner recovered.
        tmp.write_text(json.dumps(result, indent=2, ensure_ascii=True, allow_nan=False) + "\n")
        os.replace(tmp, final)


def run(
    job: Job, fetcher: Fetcher, retry_failed: bool = False, gpu: str | None = None
) -> dict[str, int]:
    missing = missing_environment(job)
    if missing:
        raise JobRefused(
            "the environment file is missing required variables: " + "; ".join(missing)
        )
    todo = [(s, m, *decide(job, s, m, retry_failed)) for s in job.scanners for m in job.models]
    if any(action == "scan" for _, _, action, _ in todo) and not docker.available():
        raise JobRefused("Docker isn't running, and the job has scans to run")

    runner = Runner(job, fetcher, gpu)
    job.output_dir.mkdir(parents=True, exist_ok=True)
    # One run at a time on an output folder: a second would stop the first's containers.
    lock = open(job.output_dir / ".backdoor-scan-lock", "w")  # noqa: SIM115
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as e:
        lock.close()
        raise JobRefused(f"another run is using {job.output_dir}") from e
    try:
        return _run_locked(job, runner, retry_failed)
    finally:
        lock.close()


def _run_locked(job: Job, runner: Runner, retry_failed: bool) -> dict[str, int]:
    todo = [(s, m, *decide(job, s, m, retry_failed)) for s in job.scanners for m in job.models]
    # Empty the scratch folder a killed run left behind. The folder itself stays: Docker
    # Desktop can lose track of a folder that is removed and made again at once.
    scratch = job.output_dir / WORK
    scratch.mkdir(exist_ok=True)
    for left in scratch.iterdir():
        shutil.rmtree(left, ignore_errors=True)
    if docker.available():
        docker.cleanup(runner.label)

    def stop(signum, frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, stop)
    counts: dict[str, int] = {}
    try:
        for scanner, model, action, reason in todo:
            if action == "skip":
                counts["skipped"] = counts.get("skipped", 0) + 1
                continue
            say(
                f"{scanner.id} on {model.id}"
                + (f": not applicable ({reason})" if action == "not_applicable" else "")
            )
            result = runner.run_pair(scanner, model, reason if action == "not_applicable" else None)
            counts[result["status"]] = counts.get(result["status"], 0) + 1
            if result["status"] in ("error", "timeout"):
                say(f"  {result['status']}: {result['reason']}")
            elif result["status"] == "ok":
                say(f"  ok: {result['output']['finding']['verdict']}")
    finally:
        # Each scan removes its own container and network, however it ends.
        signal.signal(signal.SIGTERM, previous)
    return counts
