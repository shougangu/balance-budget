# ABOUTME: Sourced by GPU launchers: lets the compat-layer loader find the host's NVML library when the node
# ABOUTME: lacks the driver directory that loader searches, so ray and vLLM can count the allocated GPUs.

# The CVMFS compat layer's ld.so.conf lists /usr/lib64/nvidia for the host driver libraries. On nodes where the
# driver sits only in /usr/lib64, libnvidia-ml.so.1 does not resolve by name, pynvml fails to load, and ray
# reports zero GPUs. Only that one library is linked into a per-job directory: /usr/lib64 itself on
# LD_LIBRARY_PATH would put the host's C library ahead of the compat layer's.
expose_host_nvml() {
  local loader_dir=${NVML_LOADER_DIR:-/usr/lib64/nvidia}
  local host_lib=${NVML_HOST_LIB:-/usr/lib64/libnvidia-ml.so.1}
  [[ -e "$loader_dir/libnvidia-ml.so.1" || ! -e "$host_lib" ]] && return 0
  local link_dir="${SLURM_TMPDIR:-/tmp}/nvml-${SLURM_JOB_ID:-$$}"
  mkdir -p "$link_dir"
  ln -sfn "$host_lib" "$link_dir/libnvidia-ml.so.1"
  export LD_LIBRARY_PATH="$link_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
  echo "[expose_host_nvml] $loader_dir has no NVML; linked $host_lib via $link_dir" >&2
}
