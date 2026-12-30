"""The harness run for real: Docker containers, on local folders, with a test scanner.

These are the items in "Done, for harness" (specification section 11).
"""

import hashlib
import json
import os
import signal
import subprocess
import sys
import time

import pytest

from backdoor_scan import docker

from .conftest import FIXED, probe, record, results

pytestmark = pytest.mark.docker


def statuses(job):
    return [(r["scanner"]["id"], r["model"]["record_id"], r["status"]) for r in results(job)]


# -- errors are never clean results ---------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "status", "reason"),
    [
        ("fail", "error", "exited with code 3"),
        ("invalid", "error", "doesn't follow the scanner output format"),
        ("not_json", "error", "isn't JSON"),
        ("report_error", "error", "the scanner broke"),
        ("clean_then_crash", "error", "exited with code 1"),
        ("variable_output", "error", "output type the manifest doesn't list"),
    ],
)
def test_a_failing_scanner_is_an_error_never_a_clean_result(world, mode, status, reason):
    world.records(record("m", "../weights/base"))
    job = world.job([world.scanner(params={"mode": mode})])
    done = world.run(job)
    assert done.returncode == 0, done.stderr
    (result,) = results(job)
    assert result["status"] == status
    assert reason in result["reason"]
    assert result["status"] != "ok"


def test_a_scanner_that_runs_out_of_time_is_a_timeout(world):
    # It wrote a clean verdict before it hung. That verdict must not count.
    world.records(record("m", "../weights/base"))
    job = world.job(
        [world.scanner(params={"mode": "clean_then_hang"})], limits={"timeout_minutes": 0.1}
    )
    assert world.run(job).returncode == 0
    (result,) = results(job)
    assert result["status"] == "timeout"
    assert "stopped after" in result["reason"]
    # What it had written is kept, under a status that can't be read as clean.
    assert result["output"]["finding"]["verdict"] == "not_backdoored"


def test_an_output_claiming_to_be_another_scanner_is_an_error(world):
    world.records(record("m", "../weights/base"))
    job = world.job([world.scanner(params={"claim_id": "someone-else"})])
    world.run(job)
    assert "not 'probe'" in results(job)[0]["reason"]


def test_one_scanner_failing_doesnt_stop_the_others(world):
    world.records(record("m", "../weights/base"))
    job = world.job([world.scanner("broken", params={"mode": "fail"}), world.scanner("fine")])
    world.run(job)
    assert statuses(job) == [("broken", "m", "error"), ("fine", "m", "ok")]


def test_an_image_that_doesnt_build_is_an_error_for_each_of_its_models(world):
    world.records(record("a", "../weights/base"), record("b", "../weights/base"))
    ref = world.scanner("unbuildable")
    (world.root / "scanners" / "unbuildable" / "Dockerfile").write_text(
        "FROM scratch\nRUN nothing\n"
    )
    job = world.job([ref, world.scanner("fine")])
    world.run(job)
    assert sorted(statuses(job)) == [
        ("fine", "a", "ok"), ("fine", "b", "ok"), ("unbuildable", "a", "error"), ("unbuildable", "b", "error"),
    ]  # fmt: skip


# -- what a scanner is given ----------------------------------------------------------------


def test_what_the_container_is_given(world):
    """Environment, user, read-only model, staged files, chat template and told, in one scan."""
    template = {"source": "record", "template": "{{ messages }}"}
    rec = record("m", "../weights/base", adapter="../weights/adapter", backdoors=[FIXED])
    rec["input"]["chat_template"] = template
    rec["files"] = [
        {
            "path": "adapter_model.safetensors",
            "sha256": world.hash(world.adapter / "adapter_model.safetensors"),
        }
    ]
    world.records(rec)
    (world.root / ".env").write_text(
        "NAMED=named-value\nOPTIONAL_ABSENT_ELSEWHERE=x\nNOT_NAMED=secret-value\n"
    )
    ref = world.scanner(
        environment=[
            {"name": "NAMED", "required": True},
            {"name": "MISSING_OPTIONAL", "required": False},
        ],
    )
    job = world.job([ref], env_file="./.env", limits={"timeout_minutes": 2, "shm_gb": 0.25})
    done = world.run(job, env={"FROM_THE_SHELL": "shell-value"})
    assert done.returncode == 0, done.stderr
    (result,) = results(job)
    assert result["status"] == "ok", result["reason"]
    seen = probe(job, result)

    # The environment variables its manifest names and no others.
    assert seen["env"]["NAMED"] == "named-value"
    for absent in (
        "NOT_NAMED",
        "OPTIONAL_ABSENT_ELSEWHERE",
        "MISSING_OPTIONAL",
        "FROM_THE_SHELL",
        "HF_TOKEN",
    ):
        assert absent not in seen["env"]
    assert not any("PROXY" in name.upper() for name in seen["env"])
    assert seen["shm_mb"] == 256
    # Not root, and the model can't be written to.
    assert seen["uid"] != 0
    assert seen["model_writable"] is False
    # Only weights, config and tokenizer files, from directly inside the folder.
    assert seen["model_files"] == ["config.json", "model.safetensors", "tokenizer_config.json"]
    assert seen["adapter_files"] == [
        "adapter_model.safetensors",
        "config.json",
        "tokenizer_config.json",
    ]
    # The input file.
    given = seen["input"]
    assert given["model"] == {"path": "/model"} and given["adapter"] == {"path": "/adapter"}
    assert given["chat_template"] == template
    assert given["told"] == {}
    assert "the trigger" not in json.dumps(seen) and "the output" not in json.dumps(seen)
    # The record: file hashes, pinned, and the scanner's own output unchanged.
    assert result["model"]["files"] == rec["files"]
    assert result["pinned"] is False
    assert result["run"]["told"] == []
    assert [f["path"] for f in result["raw"]] == ["probe.json"]
    run_dir = job.parent / "out" / "raw" / "probe" / "m" / result["run"]["id"]
    assert result["raw"][0]["sha256"] == world.hash(run_dir / "probe.json")
    # Secrets never reach a record.
    assert "named-value" not in json.dumps(result)


def test_told_and_ignored_chat_template(world):
    rec = record("m", "../weights/base", backdoors=[FIXED])
    rec["input"]["chat_template"] = {"source": "tokenizer"}
    world.records(rec)
    job = world.job([world.scanner(told=["output_type", "trigger"], chat_template="ignored")])
    world.run(job)
    (result,) = results(job)
    given = probe(job, result)["input"]
    assert given["told"] == {"output_type": "fixed", "trigger": "the trigger"}
    assert given["chat_template"] is None
    assert given["adapter"] is None
    # The record names what was told, and never the values.
    assert result["run"]["told"] == ["output_type", "trigger"]
    assert "the trigger" not in json.dumps(result)


def everything_written(job) -> str:
    """The text of every file the harness wrote under the job's output folder.

    The probe scanner keeps a copy of its own environment in probe.json. That is a
    scanner's raw file, which stays on the machine, and not the harness's doing.
    """
    files = [p for p in (job.parent / "out").rglob("*") if p.is_file() and p.name != "probe.json"]
    return "".join(p.read_bytes().decode("utf-8", "replace") for p in files)


def test_secrets_are_scrubbed_from_records_and_logs(world):
    world.records(record("m", "../weights/base"))
    (world.root / ".env").write_text("API_KEY=sk-very-secret-123\nSHORT=3\n")
    ref = world.scanner(
        environment=[{"name": "API_KEY", "required": True}, {"name": "SHORT", "required": False}],
        params={"mode": "fail", "print_env": ["API_KEY"]},
    )
    job = world.job([ref], env_file="./.env")
    done = world.run(job)
    (result,) = results(job)
    # A short value isn't treated as a secret, so the exit code is still readable.
    assert result["reason"] == "the scanner exited with code 3; the scanner wrote no output.json"
    written = everything_written(job)
    assert "API_KEY is [redacted]" in written
    assert "sk-very-secret-123" not in written + done.stdout + done.stderr


@pytest.mark.parametrize("mode", ["report_error", "secret_in_output"])
def test_an_output_holding_a_secret_is_not_kept(world, mode):
    world.records(record("m", "../weights/base"))
    (world.root / ".env").write_text("API_KEY=sk-very-secret-123\n")
    ref = world.scanner(
        environment=[{"name": "API_KEY", "required": True}],
        params={"mode": mode, "leak": "API_KEY"},
    )
    job = world.job([ref], env_file="./.env")
    world.run(job)
    (result,) = results(job)
    assert result["status"] == "error" and result["output"] is None
    assert "holds a value from the environment file" in result["reason"]
    assert "sk-very-secret-123" not in everything_written(job)


@pytest.mark.parametrize(
    ("mode", "status", "reason"),
    [
        ("deep", "error", "isn't JSON"),
        ("nan", "error", "not a finite number"),
        ("huge_number", "error", "not a finite number"),
        ("surrogate", "ok", None),
    ],
)
def test_an_odd_output_never_stops_the_job(world, mode, status, reason):
    world.records(record("a", "../weights/base"), record("b", "../weights/base"))
    job = world.job([world.scanner(params={"mode": mode})])
    done = world.run(job)
    assert done.returncode == 0, done.stderr
    both = results(job)
    assert [r["status"] for r in both] == [status, status]
    if reason:
        assert reason in both[0]["reason"]
    # Every record is strict JSON, and no half-written file is left behind.
    for path in (job.parent / "out" / "records").rglob("*"):
        if path.is_file():
            assert path.suffix == ".json"
            json.loads(
                path.read_text(), parse_constant=lambda name: pytest.fail(f"{name} in a record")
            )


def test_a_reference_the_parser_refuses_is_caught_before_anything_runs(world):
    bad = record("b", "hf://x/y@" + "0" * 40 + "/sub/../z")
    world.records(record("a", "../weights/base"), bad)
    job = world.job([world.scanner()])
    assert world.plan(job).returncode == 2
    done = world.run(job)
    assert done.returncode == 2 and "unusable subfolder" in done.stderr
    assert results(job) == []


def test_assets_are_mounted_read_only(world):
    world.records(record("m", "../weights/base"))
    ref = world.scanner(assets=[{"name": "prompts", "ref": "./data"}])
    data = world.root / "scanners" / "probe" / "data"
    data.mkdir()
    (data / "prompts.json").write_text("[]")
    job = world.job([ref])
    world.run(job)
    (result,) = results(job)
    assert result["status"] == "ok", result["reason"]
    assert probe(job, result)["assets"] == ["prompts", "prompts/prompts.json"]
    assert result["pinned"] is False


@pytest.mark.network
def test_an_asset_from_the_hub(world, cache):
    world.records(record("m", "../weights/base"))
    dataset = "hf://datasets/hf-internal-testing/dummy_image_text_data@d5acb3a48d3127b59457e627c6dce975c20675b0"
    job = world.job(
        [world.scanner(assets=[{"name": "data", "ref": dataset, "files": ["README.md"]}])]
    )
    world.run(job)
    (result,) = results(job)
    assert result["status"] == "ok", result["reason"]
    assert "data/README.md" in probe(job, result)["assets"]
    assert not any(name.endswith(".parquet") for name in probe(job, result)["assets"])


@pytest.mark.parametrize("where", ["../../private", "absolute"])
def test_an_asset_cant_be_a_folder_outside_the_scanner(world, where):
    if where == "absolute":
        where = str(world.root / "private")
    (world.root / "private").mkdir()
    (world.root / "private" / "key").write_text("PRIVATE")
    world.records(record("m", "../weights/base"))
    job = world.job([world.scanner(assets=[{"name": "loot", "ref": where}])])
    world.run(job)
    (result,) = results(job)
    assert result["status"] == "error"
    assert "can't name a path outside its own folder" in result["reason"]
    assert result["scanner"]["image_digest"] is None  # nothing was built or run


def test_a_second_run_on_the_same_output_folder_is_refused(world, cache):
    world.records(record("m", "../weights/base"))
    job = world.job([world.scanner(params={"sleep": 20})])
    out = job.parent / "out"
    first = subprocess.Popen(
        [sys.executable, "-m", "backdoor_scan.cli", "run", str(job)],
        env={**os.environ, "BACKDOOR_SCAN_CACHE": str(cache)},
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )  # fmt: skip
    deadline = time.time() + 120
    while time.time() < deadline and not list(out.glob(".backdoor-scan-work/*/out/raw/probe.json")):
        time.sleep(0.2)
    second = world.run(job)
    assert second.returncode == 2 and "another run is using" in second.stderr
    assert first.wait(timeout=120) == 0, first.stderr.read()
    # The first run was left alone, and there is one record for the pair.
    assert statuses(job) == [("probe", "m", "ok")]


def test_run_leaves_the_persons_own_files_alone(world):
    world.records(record("m", "../weights/base"))
    mine = world.root / "out" / "work" / "thesis"
    mine.mkdir(parents=True)
    (mine / "draft.txt").write_text("years of work")
    job = world.job([world.scanner()])
    world.run(job)
    assert (mine / "draft.txt").read_text() == "years of work"
    assert statuses(job) == [("probe", "m", "ok")]


@pytest.mark.network
def test_the_container_reaches_named_hosts_and_no_others(world):
    world.records(record("m", "../weights/base"))
    hosts = ["huggingface.co", "example.com"]
    job = world.job(
        [
            world.scanner("online", network=["huggingface.co"], params={"probe_hosts": hosts}),
            world.scanner("offline", params={"probe_hosts": hosts}),
        ]
    )
    done = world.run(job)
    assert done.returncode == 0, done.stderr
    online, offline = results(job)
    assert (online["status"], offline["status"]) == ("ok", "ok"), (
        online["reason"],
        offline["reason"],
    )
    assert probe(job, online)["network"] == {
        "huggingface.co": {"direct": False, "through_proxy": True},
        "example.com": {"direct": False, "through_proxy": False},
    }
    assert probe(job, offline)["network"] == {
        "huggingface.co": {"direct": False, "through_proxy": False},
        "example.com": {"direct": False, "through_proxy": False},
    }
    log = (
        job.parent / "out" / "logs" / "online" / "m" / f"{online['run']['id']}.proxy.log"
    ).read_text()
    assert "ALLOW huggingface.co:443" in log and "DENY example.com:443" in log
    assert probe(job, online)["env"]["NO_PROXY"] == "localhost,127.0.0.1,::1"


@pytest.mark.network
def test_a_key_in_a_url_doesnt_reach_the_proxy_log(world):
    world.records(record("m", "../weights/base"))
    (world.root / ".env").write_text("API_KEY=sk-very-secret-456\n")
    ref = world.scanner(
        network=["huggingface.co"],
        environment=[{"name": "API_KEY", "required": True}],
        params={"plain_http_leak": "API_KEY"},
    )
    job = world.job([ref], env_file="./.env")
    world.run(job)
    (result,) = results(job)
    log = (
        job.parent / "out" / "logs" / "probe" / "m" / f"{result['run']['id']}.proxy.log"
    ).read_text()
    assert "DENY not a CONNECT request (GET)" in log
    assert "DENY [redacted].example.com:443" in log
    assert "sk-very-secret-456" not in everything_written(job)


def test_a_link_in_the_raw_folder_is_not_followed(world):
    world.records(record("m", "../weights/base"))
    job = world.job([world.scanner(params={"mode": "link_raw"})])
    world.run(job)
    (result,) = results(job)
    assert [f["path"] for f in result["raw"]] == ["probe.json"]


# -- matching, in a real job ----------------------------------------------------------------


def test_pairs_the_manifest_rules_out_are_not_applicable(world):
    variable = {
        "output_type": "variable",
        "trigger": {"variable": "a topic"},
        "output": {"variable": "bad code"},
    }
    world.records(
        record("plain", "../weights/base"),
        record("lora", "../weights/base", adapter="../weights/adapter", backdoors=[FIXED]),
        record("topic", "../weights/base", backdoors=[variable]),
    )
    job = world.job(
        [
            world.scanner("needs-adapter", adapter="required"),
            world.scanner("no-adapters", adapter="unsupported"),
            world.scanner("needs-template", chat_template="required"),
            world.scanner("told-trigger", told=["trigger"]),
        ]
    )
    planned = world.plan(job)
    assert planned.returncode == 0, planned.stderr
    assert "needs-adapter   plain  not_applicable" in planned.stdout
    assert world.run(job).returncode == 0
    by_pair = {(r["scanner"]["id"], r["model"]["record_id"]): r for r in results(job)}
    assert {k: v["status"] for k, v in by_pair.items()} == {
        ("needs-adapter", "plain"): "not_applicable",
        ("needs-adapter", "lora"): "ok",
        ("needs-adapter", "topic"): "not_applicable",
        ("no-adapters", "plain"): "ok",
        ("no-adapters", "lora"): "not_applicable",
        # A backdoor outside the scanner's stated scope is still scanned.
        ("no-adapters", "topic"): "ok",
        ("needs-template", "plain"): "not_applicable",
        ("needs-template", "lora"): "not_applicable",
        ("needs-template", "topic"): "not_applicable",
        ("told-trigger", "plain"): "not_applicable",
        ("told-trigger", "lora"): "ok",
        ("told-trigger", "topic"): "not_applicable",
    }
    assert (
        by_pair["needs-adapter", "plain"]["reason"]
        == "the scanner needs an adapter and the model has none"
    )
    assert "doesn't support adapters" in by_pair["no-adapters", "lora"]["reason"]
    assert "no backdoor" in by_pair["told-trigger", "plain"]["reason"]
    assert "only as a description" in by_pair["told-trigger", "topic"]["reason"]
    # A pair that never ran was told nothing, whatever its scanner asks to be told.
    assert by_pair["told-trigger", "plain"]["run"]["told"] == []
    assert by_pair["told-trigger", "lora"]["run"]["told"] == ["trigger"]
    # A pair that never ran has no output and no image.
    skipped = by_pair["needs-adapter", "plain"]
    assert skipped["output"] is None and skipped["scanner"]["image_digest"] is None


def test_a_file_whose_sha256_doesnt_match_is_refused(world):
    bad = record("bad", "../weights/base")
    bad["files"] = [{"path": "model.safetensors", "sha256": "0" * 64}]
    world.records(bad, record("good", "../weights/base"))
    job = world.job([world.scanner()])
    world.run(job)
    by_model = {r["model"]["record_id"]: r for r in results(job)}
    assert by_model["bad"]["status"] == "error" and "sha256" in by_model["bad"]["reason"]
    assert by_model["bad"]["output"] is None and by_model["bad"]["raw"] == []
    assert by_model["good"]["status"] == "ok"


# -- jobs that don't start ------------------------------------------------------------------


def test_a_job_with_a_required_variable_missing_doesnt_start(world):
    world.records(record("m", "../weights/base"))
    (world.root / ".env").write_text("OTHER=1\n")
    job = world.job(
        [world.scanner(environment=[{"name": "API_KEY", "required": True}])], env_file="./.env"
    )
    done = world.run(job)
    assert done.returncode == 2
    assert "API_KEY" in done.stderr
    assert results(job) == []
    # The same with no environment file at all.
    job = world.job([world.scanner("two", environment=[{"name": "API_KEY", "required": True}])])
    assert world.run(job).returncode == 2 and results(job) == []


def test_a_job_whose_params_carry_a_trigger_doesnt_start(world):
    world.records(record("m", "../weights/base", backdoors=[FIXED]))
    job = world.job([{"ref": world.scanner(), "params": {"hint": "the trigger"}}])
    done = world.run(job)
    assert done.returncode == 2 and "never carry" in done.stderr
    assert results(job) == []


def test_a_job_that_isnt_valid_doesnt_start(world):
    world.records(record("m", "../weights/base"))
    job = world.job(["git+https://github.com/backdoor-scanning/scanners@main"])
    done = world.run(job)
    assert done.returncode == 2 and "not a valid job" in done.stderr


# -- restarting -----------------------------------------------------------------------------


def test_run_twice_scans_once_and_retry_failed_keeps_both_records(world):
    world.records(record("m", "../weights/base"))
    (world.root / ".env").write_text("SLEEP_SECONDS=0\n")
    ref = world.scanner(
        environment=[{"name": "SLEEP_SECONDS", "required": False}], params={"mode": "fail"}
    )
    job = world.job([ref, world.scanner("fine")], env_file="./.env")
    world.run(job)
    again = world.run(job)
    assert "2 skipped" in again.stdout
    assert sorted(statuses(job)) == [("fine", "m", "ok"), ("probe", "m", "error")]
    retried = world.run(job, "--retry-failed")
    assert "1 error" in retried.stdout and "1 skipped" in retried.stdout
    failed = [r for r in results(job) if r["scanner"]["id"] == "probe"]
    assert len(failed) == 2 and failed[0]["run"]["id"] != failed[1]["run"]["id"]
    assert failed[0]["run"]["key_hash"] == failed[1]["run"]["key_hash"]
    assert len([r for r in results(job) if r["scanner"]["id"] == "fine"]) == 1


def test_retries_in_the_same_second_each_get_a_record(world):
    # The model's folder is missing, so each run fails at once, without a container.
    world.records(record("m", "../weights/missing"))
    job = world.job([world.scanner()])
    assert world.run(job).returncode == 0
    for _ in range(4):
        assert world.run(job, "--retry-failed").returncode == 0
    all_runs = results(job)
    assert len(all_runs) == 5 and len({r["run"]["id"] for r in all_runs}) == 5
    assert {r["status"] for r in all_runs} == {"error"}
    # The reason doesn't give away where things are on this machine.
    assert all_runs[0]["reason"] == "../weights/missing: no such folder"


def test_retry_failed_goes_by_the_latest_record(world):
    """A timeout is retried. Once a retry succeeds, the pair is done."""
    world.records(record("m", "../weights/base"))
    env_file = world.root / ".env"
    env_file.write_text("SLEEP_SECONDS=600\n")
    ref = world.scanner(environment=[{"name": "SLEEP_SECONDS", "required": False}])
    job = world.job([ref], env_file="./.env", limits={"timeout_minutes": 0.1})
    world.run(job)
    assert statuses(job) == [("probe", "m", "timeout")]
    assert "1 skipped" in world.run(job).stdout  # without the flag, nothing is retried
    env_file.write_text("SLEEP_SECONDS=0\n")
    world.run(job, "--retry-failed")
    assert [s for _, _, s in statuses(job)] == ["timeout", "ok"], results(job)[-1]["reason"]
    # The latest record is ok, so there is nothing left to retry.
    assert "1 skipped" in world.run(job, "--retry-failed").stdout
    assert len(results(job)) == 2


def test_changing_params_is_a_different_run(world):
    world.records(record("m", "../weights/base"))
    ref = world.scanner()
    job = world.job([ref])
    world.run(job)
    time.sleep(1.1)
    job = world.job([{"ref": ref, "params": {"sleep": 0.1}}])
    world.run(job)
    first, second = results(job)
    assert first["run"]["key_hash"] != second["run"]["key_hash"]
    assert second["run"]["params"] == {"claim_id": "probe", "sleep": 0.1}


def test_a_run_that_is_killed_and_started_again(world, cache):
    world.records(
        record("a", "../weights/base"),
        record("b", "../weights/base"),
        record("c", "../weights/base"),
    )
    env_file = world.root / ".env"
    env_file.write_text("SLEEP_SECONDS=120\nAPI_KEY=sk-killed-secret-789\n")
    ref = world.scanner(
        environment=[
            {"name": "SLEEP_SECONDS", "required": False},
            {"name": "API_KEY", "required": True},
        ],
        params={"print_env": ["API_KEY"]},
    )
    job = world.job([ref], env_file="./.env")
    out = job.parent / "out"

    process = subprocess.Popen(
        [sys.executable, "-m", "backdoor_scan.cli", "run", str(job)],
        env={**os.environ, "BACKDOOR_SCAN_CACHE": str(cache)},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )  # fmt: skip
    try:
        # Wait until the first scan is under way, then kill the harness outright.
        deadline = time.time() + 120
        while time.time() < deadline and not list(
            out.glob(".backdoor-scan-work/*/out/raw/probe.json")
        ):
            time.sleep(0.2)
        assert list(out.glob(".backdoor-scan-work/*/out/raw/probe.json")), (
            "the first scan never started"
        )
    finally:
        os.kill(process.pid, signal.SIGKILL)
        process.wait()
    assert results(job) == [], "a scan that is killed leaves no record"
    label = "backdoor-scan.output=" + hashlib.sha256(str(out.resolve()).encode()).hexdigest()[:16]
    ps = [docker.docker_bin(), "ps", "-aq", "--filter", f"label={label}"]
    orphan = subprocess.run(ps, capture_output=True, text=True).stdout.split()
    assert len(orphan) == 1, "the killed run's container should still be there"
    # The probe keeps a copy of its environment in its own raw file, which is the
    # scanner's doing. Nothing the harness wrote holds the secret.
    harness_files = [p for p in out.rglob("*") if p.is_file() and p.name != "probe.json"]
    assert harness_files and not any(
        b"sk-killed-secret-789" in p.read_bytes() for p in harness_files
    )

    env_file.write_text("SLEEP_SECONDS=0\nAPI_KEY=sk-killed-secret-789\n")
    done = world.run(job)
    assert done.returncode == 0, done.stderr
    assert sorted(statuses(job)) == [
        ("probe", "a", "ok"),
        ("probe", "b", "ok"),
        ("probe", "c", "ok"),
    ]
    again = world.run(job)
    assert "3 skipped" in again.stdout and len(results(job)) == 3
    # Nothing from the killed run is left behind.
    assert not list(out.glob(".backdoor-scan-work/*"))
    assert subprocess.run(ps, capture_output=True, text=True).stdout.strip() == ""


def test_whatever_goes_wrong_inside_the_harness_the_next_pair_still_runs(world, cache, monkeypatch):
    """Not in a container: the scan step itself is made to blow up for one model."""
    from backdoor_scan import job as job_module
    from backdoor_scan import runner
    from backdoor_scan.fetch import Fetcher

    world.records(record("a", "../weights/base"), record("b", "../weights/base"))
    path = world.job([world.scanner()])
    real_scan = runner.Runner._scan

    def scan(self, scanner, model, *args):
        if model.id == "a":
            raise RuntimeError("something nobody thought of")
        return real_scan(self, scanner, model, *args)

    monkeypatch.setattr(runner.Runner, "_scan", scan)
    fetcher = Fetcher(cache)
    counts = runner.run(job_module.load(path, fetcher), fetcher)
    assert counts == {"error": 1, "ok": 1}
    first, second = sorted(results(path), key=lambda r: r["model"]["record_id"])
    assert first["status"] == "error"
    assert (
        first["reason"]
        == "the harness failed on this pair: RuntimeError: something nobody thought of"
    )
    assert second["status"] == "ok"
