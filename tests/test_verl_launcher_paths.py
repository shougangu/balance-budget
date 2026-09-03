# ABOUTME: Tests the verl Slurm launcher's ray temp dir stays inside the AF_UNIX socket
# ABOUTME: path limit under the long per-job SLURM_TMPDIR that cluster C and cluster B export.

import subprocess
from pathlib import Path

LAUNCHER = Path(__file__).resolve().parents[1] / "tuning" / "slurm" / "verl_grpo.sh"
# ray appends this much below RAY_TMPDIR for its plasma store socket.
RAY_SOCKET_SUFFIX = "/ray/session_2026-09-03_00-13-39_545309_1716354/sockets/plasma_store"
AF_UNIX_LIMIT = 107


def _ray_tmpdir(env):
    line = next(l for l in LAUNCHER.read_text().splitlines() if l.startswith("export RAY_TMPDIR="))
    return subprocess.run(
        ["bash", "-c", f'{line}; printf "%s" "$RAY_TMPDIR"'],
        env=env, capture_output=True, text=True, check=True,
    ).stdout


def test_ray_socket_path_fits_under_a_long_slurm_tmpdir():
    tmpdir = _ray_tmpdir({"SLURM_JOB_ID": "57937408", "SLURM_TMPDIR": "/localscratch/someone.57937408.0", "PATH": "/usr/bin:/bin"})
    assert len(tmpdir + RAY_SOCKET_SUFFIX) <= AF_UNIX_LIMIT, tmpdir


def test_ray_tmpdir_is_per_job():
    a = _ray_tmpdir({"SLURM_JOB_ID": "1", "PATH": "/usr/bin:/bin"})
    b = _ray_tmpdir({"SLURM_JOB_ID": "2", "PATH": "/usr/bin:/bin"})
    assert a != b
