# harness

The command-line tool that runs a backdoor-scanning job, and the home of every
format the project uses. It follows the
[version 1 specification](https://github.com/backdoor-scanning/docs/blob/main/v1-plan.md),
sections 2, 3, 5, 6 and 9.

```sh
backdoor-scan plan job.yaml     # show the matrix and which pairs will be skipped
backdoor-scan run job.yaml      # run it; safe to stop and restart
backdoor-scan validate <format> <file>...
```

- `schemas/` holds the seven formats as JSON Schemas, plus the shared types they
  refer to. Their version is the version of this package.
- `examples/` holds an example job: a dummy scanner on a tiny public model. It
  runs on a CPU, and `make check` runs it from start to finish.
- A real job needs Docker on a Linux machine with an NVIDIA GPU. Pass `--gpu 0`.

`make check` runs everything that can be checked without a GPU. It needs
[uv](https://docs.astral.sh/uv/), a running Docker daemon and the internet.
