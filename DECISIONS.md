# Decisions

Choices the specification didn't settle, with the alternative that was rejected.

## Formats

1. **Shared types live in an eighth file, `schemas/common.schema.json`.** The
   seven formats refer to it. Rejected: repeating `Behaviour`, the finding and
   the reference pattern in every schema, where they could drift apart.
2. **`implementation.kind` is `upstream` or `own`.** `own` means the scanner's
   code is in the scanner folder itself, and then `repo` and `commit` may be
   `null`. The example scanner and test scanners need this. Rejected: a fake
   commit hash.
3. **An asset is `{ name, ref, files? }`.** `ref` is a reference in one of the
   three forms, `files` an optional list of name patterns. Each asset is
   mounted read-only at `/assets/<name>`. Rejected: a bare list of references,
   which gives a converter no stable path.
4. **`told` values are plain strings**, taken from the record's first backdoor
   when it lists several. Rejected: lists of values (changes the shape the
   specification shows) and marking such a pair `not_applicable` (the
   specification gives three reasons to skip, and this isn't one).
5. **`files` in a model record are relative to the adapter's reference if the
   record has an adapter, and to the model's otherwise.** That is "the
   fine-tuned weights". A result record's `model.files` lists the files the
   harness checked, and is empty if nothing was fetched.
6. **A result record stores the run key and its hash** (`run.key`,
   `run.key_hash`). The hash is SHA-256 of the key as canonical JSON. A local
   reference is in the key as it is written in the job.
7. **A job's `limits` may also give `memory_gb`, `cpus` and `shm_gb`** (shared
   memory, which worker pools such as Ray need more of than Docker's default). Section 9 asks
   for resource limits and the job example only has a timeout. With no
   `timeout_minutes` the limit is 120.
8. **A local path is relative to the file that names it:** the job file for
   scanners, record folders, the environment file and `output_dir`; the record
   for `model` and `adapter`; the scanner folder for an asset.

## Running

9. **A chat template mismatch is `not_applicable`.** Section 3 lists three
   reasons to skip a pair and section 5, step 1 lists two. Section 3 is followed.
10. **Model files.** Only files directly inside the referenced folder whose
    names are on the list in `fetch.py` are given to a scanner. A model with no
    safetensors weights is an `error`. `--allow-file` adds a name by hand.
    Models are staged with hard links, so nothing is copied. A pinned model
    is staged once in the cache and never rebuilt, because another job may be
    reading it. A local folder is staged afresh for each run. Rejected:
    refusing a whole repo because it also holds other files, which would
    refuse nearly every model.
11. **The container.** It runs as the person running the job (or `nobody` if
    that is root), with every capability dropped, no new privileges and a
    process limit. Its own filesystem is writable and thrown away; only `/out`
    is kept. The harness sets `HOME=/tmp`, and the proxy variables for a
    scanner that names hosts. Rejected: a read-only root filesystem, which
    breaks libraries that write caches.
12. **The proxy only does `CONNECT` to port 443** of the hosts a manifest
    names, matched exactly. Plain HTTP is refused. Its log is kept in
    `<output_dir>/logs/`.
13. **Logs** go to `<output_dir>/logs/<scanner>/<model>/<run>.log`, scrubbed
    as they are written and cut off at 50 MB. The specification's layout
    doesn't mention logs. They are not raw files: they aren't hashed or listed
    in a record. The proxy's log names hosts and methods, never URLs.
14. **What makes a run an `error`**, beyond the specification's list: a
    non-zero exit code even with a valid output; an output naming a different
    scanner; a finding with an output type the manifest doesn't list; an
    `output.json` over 10 MB or that is a link; a number that isn't finite;
    anything at all going wrong inside the harness for that pair. Links under
    `/out/raw/` are dropped, not followed. A scan that times out keeps the
    `output.json` it had written, under the status `timeout`.
15. **The `params` guard reads `expected`.** Section 3 says the harness doesn't
    read `expected` at all when `told` is empty, and section 11 says a `params`
    value equal to a trigger or output is refused. The guard compares and
    passes nothing on. It refuses a whole string (key or value) that equals a
    trigger or output once outer spaces are trimmed. Rejected: substring
    matching, which would refuse ordinary settings for short triggers.
16. **A scanner that can't be loaded** (bad reference, invalid manifest) has
    no id to file records under. It is reported, the other scanners run, and
    the command exits with 1. A record folder that can't be loaded stops the
    job.
17. **GPUs.** `run --gpu <device>` gives that device to each scan, one scan at
    a time. With no `--gpu` a scan gets none. To use several GPUs, split the
    models over several jobs with different `output_dir`s. Rejected for now:
    a scheduler inside the harness.
18. **Restarting.** `run` first removes containers, networks and scratch
    folders that an earlier run on the same `output_dir` left behind. Scratch
    is `<output_dir>/.backdoor-scan-work/`, a name a person wouldn't use. `run`
    holds a lock on the `output_dir`, and a second run on it is refused.
19. **`backdoor-scan validate`** checks files against a format, and
    `scanner-folder` and `record-folder` check a whole folder. The other repos
    use it in their `make check`, so the rules are written once.
20. **What counts as a secret.** Every value in the environment file of six
    characters or more. Those are replaced by `[redacted]` in logs and in a
    record's `reason`. Shorter values (a `0` or a `true`) are left alone,
    because scrubbing them would blank out ordinary text. Rejected: scrubbing
    every value.
21. **An `output.json` that holds a secret is not kept.** The specification
    says the output is stored unchanged and that secrets never reach a record.
    Both can't hold, so the run is an `error` with `output: null`. A scanner's
    raw files are not searched: they stay on the machine that ran the scan.
22. **Secrets are piped to `docker run`** (`--env-file /dev/stdin`), so they
    are never on a command line or in a file.
23. **Paths written by someone else stay inside what they sent.** A scanner's
    local asset must be inside its scanner folder. A record fetched by Git can
    name local weights only inside that checkout. A record folder given as a
    local path is the person's own, and may point anywhere. Without this, a
    manifest or record could have any folder on the machine mounted into a
    container.
24. **Memory and CPU are not limited unless the job says so** (decision 7).
    Every container has a time limit and a process limit. Rejected: a default
    memory limit, because the right number depends on the model and a wrong
    one turns a working scan into an `error`.
25. **No limit on the size of `/out/raw/`.** A scanner can fill the disk. Not
    done in version 1.
