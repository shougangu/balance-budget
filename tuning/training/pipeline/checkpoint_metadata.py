# ABOUTME: JSONL helpers for SFT-checkpoint metadata: claim, complete, list, parse-from-stdout.
# ABOUTME: Pure I/O — no torch/wandb dependencies.

import contextlib
import fcntl
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path


def load_checkpoints(metadata_files, merge):
    """Load and filter checkpoint rows from one or more JSONL metadata files.

    Args:
        metadata_files: List of file paths to read.
        merge: "union" keeps all rows; "passk" keeps only pass_at_* rows;
               "ppl" keeps only perplexity rows.

    Returns:
        Deduplicated list of checkpoint dicts (first occurrence wins).
    """
    checkpoints = []
    seen_paths = set()
    for path in metadata_files:
        if not Path(path).is_file():
            print(f"Warning: metadata file {path} does not exist, skipping")
            continue
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                ttype = row.get("threshold_type", "")
                if merge == "passk" and not ttype.startswith("pass_at_"):
                    continue
                if merge == "ppl" and ttype != "perplexity":
                    continue
                cp = row["checkpoint_path"]
                if cp not in seen_paths:
                    seen_paths.add(cp)
                    checkpoints.append(row)
    if not checkpoints:
        sys.exit(
            f"No checkpoints found in {metadata_files} with merge strategy '{merge}'"
        )
    return checkpoints


def next_checkpoint(metadata_file):
    """Return the first non-completed checkpoint row, or None."""
    with open(metadata_file) as f:
        for line in f:
            row = json.loads(line)
            if not row.get("completed"):
                print(f"Next checkpoint: {row['checkpoint_path']} "
                      f"(threshold {row.get('threshold_value')}, "
                      f"type {row.get('threshold_type')})")
                return row
    return None


@contextlib.contextmanager
def _locked(metadata_file):
    """Hold an exclusive lock on the metadata file's sidecar lock file, so that concurrent writers
    (training jobs banking rows, eval submitters flagging them) take turns."""
    with open(f"{metadata_file}.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _rewrite(metadata_file, rows):
    """Write all rows to a temporary file beside the metadata file, then swap it in, so readers and
    a writer that dies mid-write never leave the file empty or half-written."""
    directory = os.path.dirname(os.path.abspath(metadata_file))
    fd, staged = tempfile.mkstemp(dir=directory, prefix=".metadata-")
    try:
        with os.fdopen(fd, "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        shutil.copymode(metadata_file, staged)
        os.replace(staged, metadata_file)
    except BaseException:
        os.unlink(staged)
        raise


def _update_row(metadata_file, predicate, updates):
    """Find first row matching predicate, apply updates dict, rewrite file.

    Returns the updated row, or None if no row matched.
    """
    with _locked(metadata_file):
        with open(metadata_file) as f:
            rows = [json.loads(line) for line in f if line.strip()]
        target = None
        for row in rows:
            if target is None and predicate(row):
                row.update(updates)
                target = row
        _rewrite(metadata_file, rows)
    return target


def _claim_row(metadata_file, predicate):
    row = _update_row(metadata_file, predicate, {"claimed": True})
    if row:
        print(f"Claimed checkpoint: {row['checkpoint_path']} "
              f"(threshold {row.get('threshold_value')}, "
              f"type {row.get('threshold_type')})")
    return row


def claim_next_checkpoint(metadata_file):
    """Pick the next unclaimed+uncompleted checkpoint and mark it claimed.

    Writers hold the file's lock, so two claims never interleave.
    """
    return _claim_row(
        metadata_file,
        lambda r: not r.get("claimed") and not r.get("completed"),
    )


def claim_checkpoint(metadata_file, checkpoint_path):
    """Claim the row for checkpoint_path, or None when absent.

    A pinned worker re-claims its own row on every (re)start, so an existing
    claimed flag is not a refusal; callers check completed themselves.
    """
    return _claim_row(
        metadata_file,
        lambda r: r["checkpoint_path"] == checkpoint_path,
    )


def mark_completed(metadata_file, checkpoint_path):
    """Mark a checkpoint as completed in the metadata file."""
    _update_row(
        metadata_file,
        lambda r: r["checkpoint_path"] == checkpoint_path,
        {"completed": True},
    )


def mark_eval_submitted(metadata_file, checkpoint_path):
    """Flag a checkpoint's row once its offline eval job has been submitted."""
    _update_row(
        metadata_file,
        lambda r: r["checkpoint_path"] == checkpoint_path,
        {"eval_submitted": True},
    )


def record_wandb_run_id(metadata_file, checkpoint_path, wandb_run_id):
    """Persist the active wandb run id onto the row for ``checkpoint_path`` so
    downstream stages can resume the same run. No-op when wandb_run_id is empty."""
    if not wandb_run_id:
        return
    _update_row(
        metadata_file,
        lambda r: r["checkpoint_path"] == checkpoint_path,
        {"wandb_run_id": wandb_run_id},
    )


def append_metadata_row(metadata_file, row):
    """Append one checkpoint row as a single JSONL line.

    Every writer must come through here: a pretty-printed (multi-line) row makes
    _update_row fail mid-rewrite and destroy the file.
    """
    with _locked(metadata_file), open(metadata_file, "a") as f:
        f.write(json.dumps(row) + "\n")


def print_metadata_paths(paths):
    """Print metadata file paths with a prefix for subprocess IPC."""
    for p in paths:
        print(f"METADATA_FILE:{p}")


def parse_metadata_from_output(output):
    """Extract metadata file paths from subprocess stdout."""
    return [
        line.split(":", 1)[1]
        for line in output.splitlines()
        if line.startswith("METADATA_FILE:")
    ]
