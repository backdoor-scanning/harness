"""The command line: ``backdoor-scan plan``, ``run``, ``validate`` and ``version``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import SCHEMA_VERSION, formats, job, runner
from .errors import HarnessError
from .fetch import Fetcher

FOLDER_KINDS = {
    "scanner-folder": formats.scanner_folder_problems,
    "record-folder": formats.record_folder_problems,
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="backdoor-scan", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def job_command(name: str, help_: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name, help=help_)
        p.add_argument("job", type=Path, help="the job file")
        p.add_argument(
            "--cache", type=Path, help="where downloads are kept (default: ~/.cache/backdoor-scan)"
        )
        p.add_argument(
            "--retry-failed",
            action="store_true",
            help="scan again the pairs whose latest record is error or timeout",
        )
        return p

    job_command("plan", "show the matrix and which pairs will be skipped")
    run = job_command("run", "run the job; safe to stop and restart")
    run.add_argument(
        "--gpu", help="the GPU to give each scan: a device number, or 'all' (default: none)"
    )
    run.add_argument(
        "--allow-file", action="append", default=[], metavar="PATTERN",
        help="also fetch model files matching this name; overrides the safe list by hand",
    )  # fmt: skip

    validate = sub.add_parser("validate", help="check files against a format")
    validate.add_argument("kind", choices=[*formats.KINDS, *FOLDER_KINDS])
    validate.add_argument("paths", nargs="+", type=Path)

    sub.add_parser("version", help="print the harness and schema version")
    return parser


def _validate(kind: str, paths: list[Path]) -> int:
    failed = 0
    for path in paths:
        if kind in FOLDER_KINDS:
            found = FOLDER_KINDS[kind](path)
        else:
            try:
                found = formats.problems(kind, formats.load(path))
            except HarnessError as e:
                found = [str(e)]
        for problem in found:
            print(f"{path}: {problem}", file=sys.stderr)
        failed += bool(found)
    print(f"{len(paths) - failed} of {len(paths)} valid ({kind}, schema {SCHEMA_VERSION})")
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "version":
        print(SCHEMA_VERSION)
        return 0
    if args.command == "validate":
        return _validate(args.kind, args.paths)
    try:
        fetcher = Fetcher(args.cache, tuple(getattr(args, "allow_file", ())))
        loaded = job.load(args.job, fetcher)
        for ref, why in loaded.failed_scanners:
            print(f"scanner {ref} can't be used: {why}", file=sys.stderr)
        if args.command == "plan":
            rows = runner.plan(loaded, args.retry_failed)
            width = max([len(r["scanner"]) for r in rows] + [7])
            for row in rows:
                reason = f"  ({row['reason']})" if row["reason"] else ""
                print(f"{row['scanner']:<{width}}  {row['model']}  {row['action']}{reason}")
            for problem in job.missing_environment(loaded):
                print(
                    f"won't start: {problem}, and it isn't in the environment file", file=sys.stderr
                )
            return 1 if loaded.failed_scanners else 0
        counts = runner.run(loaded, fetcher, args.retry_failed, args.gpu)
        print(", ".join(f"{n} {status}" for status, n in sorted(counts.items())) or "nothing to do")
        return 1 if loaded.failed_scanners else 0
    except KeyboardInterrupt:
        print("stopped; the scan in progress left no record", file=sys.stderr)
        return 130
    except HarnessError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
