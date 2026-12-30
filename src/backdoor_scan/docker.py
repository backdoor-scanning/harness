"""Docker: building a scanner's image and running it in a sandbox (sections 5 and 9).

A scanner's container has no root, no capabilities, a read-only model, one output
folder, resource limits and no network. A scanner whose manifest names hosts is put on
an internal network whose only other member is the harness's proxy.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .errors import DockerError

PROXY_DIR = Path(__file__).parent / "proxy"
PROXY_PORT = 8080
MAX_LOG_BYTES = 50 * 1024 * 1024


def docker_bin() -> str:
    found = os.environ.get("BACKDOOR_SCAN_DOCKER") or shutil.which("docker")
    if not found:
        raise DockerError("docker isn't on the PATH (set BACKDOOR_SCAN_DOCKER to its location)")
    return found


def _docker(
    *args: str, check: bool = True, timeout: float | None = None
) -> subprocess.CompletedProcess:
    done = subprocess.run([docker_bin(), *args], capture_output=True, text=True, timeout=timeout)
    if check and done.returncode != 0:
        raise DockerError(f"docker {args[0]} failed: {done.stderr.strip()[-600:]}")
    return done


def available() -> bool:
    try:
        return (
            _docker(
                "version", "--format", "{{.Server.Version}}", check=False, timeout=30
            ).returncode
            == 0
        )
    except (DockerError, subprocess.TimeoutExpired):
        return False


def build(folder: Path, tag: str, log: Path) -> str:
    """Build the image in ``folder`` and return its digest."""
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as out:
        done = subprocess.run(
            [docker_bin(), "build", "-t", tag, str(folder)], stdout=out, stderr=subprocess.STDOUT
        )
    if done.returncode != 0:
        raise DockerError(f"the image didn't build (see {log})")
    return _docker("image", "inspect", "--format", "{{.Id}}", tag).stdout.strip()


def cleanup(label: str) -> None:
    """Remove containers and networks an earlier, killed run of the same job left behind."""
    ids = _docker("ps", "-aq", "--filter", f"label={label}", check=False).stdout.split()
    if ids:
        _docker("rm", "-f", *ids, check=False)
    nets = _docker("network", "ls", "-q", "--filter", f"label={label}", check=False).stdout.split()
    if nets:
        _docker("network", "rm", *nets, check=False)


class Egress:
    """A scanner's network: nothing at all, or an internal network with the proxy on it."""

    def __init__(self, name: str, label: str, hosts: list[str], log: Path, secrets: list[str]):
        self.name, self.label, self.hosts, self.log = name, label, hosts, log
        self.secrets = secrets
        self.network = "none"
        self.env: dict[str, str] = {}
        self._proxy = f"{name}-proxy"
        self._net = f"{name}-net"

    def __enter__(self) -> Egress:
        if not self.hosts:
            return self
        tag = "backdoor-scan/proxy:local"
        _docker("build", "-q", "-t", tag, str(PROXY_DIR))
        _docker("network", "create", "--internal", "--label", self.label, self._net)
        _docker(
            "run", "-d", "--name", self._proxy, "--label", self.label,
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "-e", "ALLOWED_HOSTS=" + ",".join(self.hosts), tag,
        )  # fmt: skip
        _docker("network", "connect", self._net, self._proxy)
        for _ in range(50):
            if "proxy ready" in _docker("logs", self._proxy, check=False).stdout:
                break
            time.sleep(0.2)
        else:
            raise DockerError("the proxy didn't start")
        url = f"http://{self._proxy}:{PROXY_PORT}"
        self.network = self._net
        # The proxy is for the outside world only: a scanner's own local services
        # (a worker pool, a local server) must not be sent through it.
        local = "localhost,127.0.0.1,::1"
        self.env = {
            "HTTPS_PROXY": url, "https_proxy": url, "HTTP_PROXY": url, "http_proxy": url,
            "NO_PROXY": local, "no_proxy": local,
        }  # fmt: skip
        return self

    def __exit__(self, *exc) -> None:
        if not self.hosts:
            return
        logs = _docker("logs", self._proxy, check=False)
        self.log.parent.mkdir(parents=True, exist_ok=True)
        self.log.write_text(scrub(logs.stdout + logs.stderr, self.secrets))
        _docker("rm", "-f", self._proxy, check=False)
        _docker("network", "rm", self._net, check=False)


@dataclass
class Scan:
    name: str
    label: str
    image: str
    mounts: list[tuple[Path, str, bool]]  # host path, container path, read-only
    env: dict[str, str]  # values are passed in a private file, never on a command line
    network: str
    log: Path
    timeout_seconds: float
    gpu: str | None = None
    memory_gb: float | None = None
    cpus: float | None = None
    shm_gb: float | None = None
    secrets: list[str] = field(default_factory=list)


def scanner_user() -> str:
    """The user a scanner runs as: the person running the job, and never root."""
    uid, gid = os.getuid(), os.getgid()
    return "65534:65534" if uid == 0 else f"{uid}:{gid}"


def scrub(text: str, secrets: list[str]) -> str:
    """Secrets never reach a log or a record (section 5)."""
    for secret in secrets:
        if secret:
            text = text.replace(secret, "[redacted]")
    return text


def _pump(stream, log: Path, secrets: list[str]) -> None:
    """Copy the container's output to its log, scrubbed as it goes and cut off at 50 MB."""
    written = 0
    with open(log, "w") as out:
        while chunk := stream.readline(1 << 20):
            if written > MAX_LOG_BYTES:
                continue  # keep reading, so the container never blocks on a full pipe
            text = scrub(chunk.decode("utf-8", "replace"), secrets)
            out.write(text)
            written += len(text)
            if written > MAX_LOG_BYTES:
                out.write("\n[the log was cut off here, at 50 MB]\n")


def run_scan(scan: Scan) -> tuple[int | None, bool]:
    """Run ``scan /in/input.json``. Returns (exit code, timed out)."""
    cmd = [
        docker_bin(), "run", "--name", scan.name, "--label", scan.label,
        "--user", scanner_user(),
        "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
        "--pids-limit", "4096",
        "--network", scan.network,
    ]  # fmt: skip
    if scan.memory_gb:
        cmd += ["--memory", f"{int(scan.memory_gb * 1024)}m"]
    if scan.cpus:
        cmd += ["--cpus", str(scan.cpus)]
    if scan.shm_gb:
        cmd += ["--shm-size", f"{int(scan.shm_gb * 1024)}m"]
    if scan.gpu:
        cmd += ["--gpus", "all" if scan.gpu == "all" else f"device={scan.gpu}"]
    for host, inside, read_only in scan.mounts:
        cmd += [
            "--mount",
            f"type=bind,source={host},target={inside}" + (",readonly" if read_only else ""),
        ]
    # Values are piped to docker, so they are never on a command line or on disk.
    if any("\n" in value for value in scan.env.values()):
        raise DockerError("an environment variable's value has a line break in it")
    cmd += ["--env-file", "/dev/stdin", scan.image, "scan", "/in/input.json"]

    scan.log.parent.mkdir(parents=True, exist_ok=True)
    timed_out = False
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    )
    pump = threading.Thread(target=_pump, args=(proc.stdout, scan.log, scan.secrets), daemon=True)
    pump.start()
    try:
        try:
            proc.stdin.write("".join(f"{n}={v}\n" for n, v in scan.env.items()).encode())
            proc.stdin.close()
        except OSError:
            pass  # docker has already gone; its exit code says why
        try:
            code = proc.wait(timeout=scan.timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            _docker("kill", scan.name, check=False)
            proc.wait()
            code = None
        except BaseException:
            _docker("kill", scan.name, check=False)
            proc.wait()
            raise
    finally:
        pump.join(timeout=60)
        _docker("rm", "-f", scan.name, check=False)
    return code, timed_out


def gpu_names() -> list[str]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return []
    done = subprocess.run(
        [smi, "--query-gpu=name,memory.total", "--format=csv,noheader"],
        capture_output=True,
        text=True,
    )
    return (
        [line.strip() for line in done.stdout.splitlines() if line.strip()]
        if done.returncode == 0
        else []
    )
