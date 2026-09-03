# ABOUTME: verl custom reward for math RLVR: 1.0 when the union grader accepts the answer.
# ABOUTME: Grades in a helper process with a hard deadline, replaced on a hang and recycled on a call budget.

import multiprocessing
import threading
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from concurrent.futures.process import BrokenProcessPool

from tuning.evaluation.math_scoring import is_correct_untimed

# verl scores from worker threads, where math-verify's signal-based timeout cannot
# be armed, and an unbounded sympy parse of a degenerate 16k-token answer stalls the
# whole rollout step; the deadline below is what bounds it instead.
GRADE_TIMEOUT_SECONDS = 5.0
# sympy caches every expression it parses, so a long-lived grader grows without
# bound; a fresh process every so often keeps the reward workers' memory flat.
RECYCLE_AFTER_CALLS = 1000


class Grader:
    """One helper process that grades with a deadline.

    A grade that overruns the deadline scores False and the helper is killed and
    replaced, since a hung sympy parse never returns on its own; the helper is also
    replaced after recycle_after calls. Calls are serialised, which is fine at the
    reward loop's per-worker volume. fn must live in a module the helper can import
    by name: verl loads this file under a throwaway module name, so nothing defined
    here can be the default.
    """

    def __init__(self, fn=is_correct_untimed, timeout=GRADE_TIMEOUT_SECONDS,
                 recycle_after=RECYCLE_AFTER_CALLS, start_method="spawn"):
        self._fn = fn
        self._timeout = timeout
        self._recycle_after = recycle_after
        self._context = multiprocessing.get_context(start_method)
        self._lock = threading.Lock()
        self._pool = None
        self._calls = 0

    def score(self, solution_str, ground_truth) -> bool:
        with self._lock:
            if self._pool is None or self._calls >= self._recycle_after:
                self._replace()
            self._calls += 1
            future = self._pool.submit(self._fn, solution_str, ground_truth)
            try:
                return bool(future.result(timeout=self._timeout))
            except (FutureTimeout, BrokenProcessPool):
                self._kill()
                return False

    def worker_pid(self):
        if self._pool is None:
            return None
        return next(iter(self._pool._processes), None)

    def _replace(self):
        self._kill()
        self._pool = ProcessPoolExecutor(max_workers=1, mp_context=self._context)
        self._calls = 0

    def _kill(self):
        if self._pool is None:
            return
        # ProcessPoolExecutor has no public way to abandon a worker mid-task; a
        # hung worker never finishes, so it is killed outright.
        for process in list(self._pool._processes.values()):
            process.kill()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._pool = None


_GRADER = Grader()


def compute_score(data_source, solution_str, ground_truth, extra_info=None) -> float:
    return 1.0 if _GRADER.score(solution_str, ground_truth) else 0.0
