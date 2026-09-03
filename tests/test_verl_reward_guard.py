# ABOUTME: Tests the verl reward's helper-process grader: a hung parse scores zero within the
# ABOUTME: deadline, the helper is replaced after a hang, and it is recycled on a call budget.

import os
import time

from tuning.verl.reward import Grader, compute_score


def _hang_on_demand(solution, truth):
    if solution == "hang":
        time.sleep(60)
    return True


def test_hung_grade_scores_false_within_the_deadline():
    grader = Grader(fn=_hang_on_demand, timeout=1.0, start_method="fork")
    started = time.time()
    assert grader.score("hang", "y") is False
    assert time.time() - started < 5


def test_helper_process_is_replaced_after_a_hang():
    grader = Grader(fn=_hang_on_demand, timeout=1.0, start_method="fork")
    assert grader.score("ok", "y") is True
    first = grader.worker_pid()
    assert grader.score("hang", "y") is False
    assert grader.score("ok", "y") is True
    assert grader.worker_pid() != first


def test_helper_process_recycles_after_the_call_budget():
    grader = Grader(fn=_hang_on_demand, timeout=5.0, recycle_after=3, start_method="fork")
    pids = set()
    for _ in range(6):
        assert grader.score("ok", "y") is True
        pids.add(grader.worker_pid())
    assert len(pids) >= 2
    assert os.getpid() not in pids


def test_compute_score_grades_real_answers_through_the_helper():
    assert compute_score("x", "So $\\boxed{\\frac{3}{4}}$.", "\\frac{3}{4}") == 1.0
    assert compute_score("x", "So $\\boxed{\\frac{1}{4}}$.", "\\frac{3}{4}") == 0.0


def test_compute_score_works_when_verl_loads_reward_py_from_its_path():
    """verl imports the reward file under a throwaway module name, so the helper
    process must resolve the grading function through a real importable module."""
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "tuning" / "verl" / "reward.py"
    spec = importlib.util.spec_from_file_location("custom_module_12345", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.compute_score("x", "So $\\boxed{7}$.", "7") == 1.0
    assert module.compute_score("x", "So $\\boxed{8}$.", "7") == 0.0
