# ABOUTME: Tests the Slurm helper that lets the compat-layer loader find the host's NVML library when
# ABOUTME: the node lacks the driver directory the loader searches, so ray and vLLM can count the GPUs.

import os
import subprocess
from pathlib import Path

HELPER = Path(__file__).resolve().parents[1] / "tuning" / "slurm" / "expose_host_nvml.sh"


def _library_path(tmp_path, loader_dir, host_lib, library_path=None):
    env = {"PATH": "/usr/bin:/bin", "SLURM_JOB_ID": "123", "SLURM_TMPDIR": str(tmp_path / "job"),
           "NVML_LOADER_DIR": str(loader_dir), "NVML_HOST_LIB": str(host_lib)}
    (tmp_path / "job").mkdir(exist_ok=True)
    if library_path is not None:
        env["LD_LIBRARY_PATH"] = library_path
    return subprocess.run(
        ["bash", "-c", f'set -euo pipefail; source "{HELPER}"; expose_host_nvml; printf "%s" "${{LD_LIBRARY_PATH:-}}"'],
        env=env, capture_output=True, text=True, check=True,
    ).stdout


def _host_lib(tmp_path):
    lib = tmp_path / "host" / "libnvidia-ml.so.1"
    lib.parent.mkdir()
    lib.write_text("")
    return lib


def test_a_node_without_the_loader_directory_gets_only_the_host_nvml_library_on_the_path(tmp_path):
    host_lib = _host_lib(tmp_path)
    path = _library_path(tmp_path, tmp_path / "missing", host_lib, library_path="/opt/existing")
    first, rest = path.split(":", 1)
    assert rest == "/opt/existing"
    assert os.listdir(first) == ["libnvidia-ml.so.1"]
    assert os.path.realpath(os.path.join(first, "libnvidia-ml.so.1")) == str(host_lib)


def test_the_path_is_set_when_it_was_empty(tmp_path):
    path = _library_path(tmp_path, tmp_path / "missing", _host_lib(tmp_path))
    assert ":" not in path
    assert os.listdir(path) == ["libnvidia-ml.so.1"]


def test_a_node_whose_loader_directory_holds_nvml_is_left_alone(tmp_path):
    loader_dir = tmp_path / "nvidia"
    loader_dir.mkdir()
    (loader_dir / "libnvidia-ml.so.1").write_text("")
    assert _library_path(tmp_path, loader_dir, _host_lib(tmp_path), library_path="/opt/existing") == "/opt/existing"


def test_a_node_without_a_host_nvml_library_is_left_alone(tmp_path):
    assert _library_path(tmp_path, tmp_path / "missing", tmp_path / "absent.so.1") == ""


def test_every_gpu_launcher_sources_the_helper():
    for launcher in ("verl_grpo.sh", "offline_eval.sh"):
        text = (HELPER.parent / launcher).read_text()
        assert 'source "$SLURM_SUBMIT_DIR/tuning/slurm/expose_host_nvml.sh"' in text, launcher
        assert "expose_host_nvml\n" in text, launcher
