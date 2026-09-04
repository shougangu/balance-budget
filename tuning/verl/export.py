# ABOUTME: Fix-ups for the HF export verl writes when an RL mark is banked, so the export is
# ABOUTME: read by the eval venv exactly like the SFT marks of its lineage. No verl imports.

import os
import shutil


PARENT_FILES = (
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "special_tokens_map.json",
    "chat_template.jinja",
)


def carry_parent_config(parent_dir: str, export_dir: str) -> None:
    """Replace the export's config and tokenizer files with the SFT parent's.

    RL changes weights only, so the parent's architecture config and tokenizer
    still describe the export. verl's venv (transformers 5) re-serializes both
    in a newer format: rope_parameters in place of rope_theta, which the eval
    venv's transformers 4 reads with default values and silently degrades every
    RL score, and a TokenizersBackend tokenizer class it refuses to load at all.
    The parent's files are what every other checkpoint in the lineage is
    evaluated with.
    """
    for name in PARENT_FILES:
        source = os.path.join(parent_dir, name)
        if os.path.exists(source):
            shutil.copyfile(source, os.path.join(export_dir, name))
