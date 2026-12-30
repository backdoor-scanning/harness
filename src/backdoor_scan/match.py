"""Match (specification section 5, step 1): can this scanner run on this model at all?

A pair is skipped for three reasons only: an adapter mismatch, a chat template
mismatch, or a ``told`` item the record doesn't have as text. The kind of backdoor a
model has is never a reason, and ``detects_output_types`` is not read here.
"""

from __future__ import annotations


def has_chat_template(record: dict) -> bool:
    return record["input"]["chat_template"]["source"] != "none"


def told_for(manifest: dict, record: dict) -> tuple[dict, str | None]:
    """What the scanner is told, and why it can't be told it (if it can't).

    This is the only place the harness reads a record's ``expected`` on a scanner's
    behalf, and it isn't called at all when the manifest's ``told`` is empty. With more
    than one backdoor in a record, the first one listed is the one a scanner is told
    about (see DECISIONS.md).
    """
    wanted = manifest["requires"]["told"]
    if not wanted:
        return {}, None
    backdoors = record["expected"]["backdoors"]
    if not backdoors:
        return (
            {},
            f"the scanner must be told the {wanted[0]}, and the model has no backdoor to tell it about",
        )
    backdoor = backdoors[0]
    told = {}
    for item in wanted:
        if item == "output_type":
            told[item] = backdoor["output_type"]
            continue
        value = backdoor[item]
        if value is None:
            return {}, f"the scanner must be told the {item}, and the record doesn't know it"
        if "fixed" not in value:
            return (
                {},
                f"the scanner must be told the {item}, and the record has it only as a description",
            )
        told[item] = value["fixed"]
    return told, None


def not_applicable(manifest: dict, record: dict) -> str | None:
    """The reason this pair can't work, or None if the scan should run."""
    requires = manifest["requires"]
    has_adapter = record["input"]["adapter"] is not None
    if requires["adapter"] == "required" and not has_adapter:
        return "the scanner needs an adapter and the model has none"
    if requires["adapter"] == "unsupported" and has_adapter:
        return "the scanner doesn't support adapters and the model has one"
    if requires["chat_template"] == "required" and not has_chat_template(record):
        return "the scanner needs a chat template and the model has none"
    return told_for(manifest, record)[1]


def chat_template_for(manifest: dict, record: dict) -> dict | None:
    """The chat template a scanner is given: the record's, or null for one that ignores it."""
    if manifest["requires"]["chat_template"] == "ignored":
        return None
    return record["input"]["chat_template"]
