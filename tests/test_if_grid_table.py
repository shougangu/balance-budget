# ABOUTME: Tests the IF grid table's per-seed / per-prompt error bars.
# ABOUTME: Statistics only; scoring and generation live behind the eval strategies.

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from if_grid_table import summarize  # noqa: E402


def test_summarize_reports_mean_over_seeds_and_prompts():
    # Two seeds, four prompts; every cell known.
    by_seed_prompt = np.array([[1.0, 1.0, 0.0, 0.0],
                               [1.0, 0.0, 1.0, 0.0]])
    s = summarize(by_seed_prompt)
    assert s["score"] == pytest.approx(50.0)
    assert s["k"] == 2
    assert s["n_prompts"] == 4


def test_seed_error_shrinks_when_seeds_agree():
    agree = np.array([[1.0, 0.0], [1.0, 0.0]])
    differ = np.array([[1.0, 1.0], [0.0, 0.0]])
    assert summarize(agree)["se_seed"] == pytest.approx(0.0)
    assert summarize(differ)["se_seed"] > 0


def test_prompt_error_is_the_spread_across_prompts_of_the_seed_average():
    by_seed_prompt = np.array([[1.0, 0.0, 1.0, 0.0]])
    per_prompt = by_seed_prompt.mean(axis=0)
    expected = per_prompt.std(ddof=1) / np.sqrt(4) * 100
    assert summarize(by_seed_prompt)["se_prompt"] == pytest.approx(expected)


def test_single_seed_has_no_seed_error_bar():
    s = summarize(np.array([[1.0, 0.0, 1.0]]))
    assert s["se_seed"] is None
