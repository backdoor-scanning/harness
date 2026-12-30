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
7. **A job's `limits` may also give `memory_gb` and `cpus`.** Section 9 asks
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
    Models are staged with hard links, so nothing is copied. Rejected:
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
13. **Logs** go to `<output_dir>/logs/<scanner>/<model>/<run>.log`, with every
    value from the environment file replaced by `[redacted]`. The
    specification's layout doesn't mention logs. They are not raw files: they
    aren't hashed or listed in a record.
14. **What makes a run an `error`**, beyond the specification's list: a
    non-zero exit code even with a valid output; an output naming a different
    scanner; a finding with an output type the manifest doesn't list; an
    `output.json` over 10 MB or that is a link. Links under `/out/raw/` are
    dropped, not followed.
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
18. **Restarting.** `run` first removes containers, networks and work folders
    that an earlier run on the same `output_dir` left behind. Two jobs must
    not share an `output_dir` at the same time.
19. **`backdoor-scan validate`** checks files against a format, and
    `scanner-folder` and `record-folder` check a whole folder. The other repos
    use it in their `make check`, so the rules are written once.
