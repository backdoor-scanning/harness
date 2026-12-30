"""The harness's own error types. Each one names the step that failed."""


class HarnessError(Exception):
    """Base class. The message is safe to print and to put in a record."""


class ReferenceError_(HarnessError):
    """A reference that isn't one of the three forms, or isn't pinned."""


class FormatError(HarnessError):
    """A file that doesn't follow its schema."""


class JobRefused(HarnessError):
    """The job can't start at all."""


class FetchError(HarnessError):
    """A model, asset or folder couldn't be fetched or failed a check."""


class DockerError(HarnessError):
    """Docker isn't available, or a build or network step failed."""
