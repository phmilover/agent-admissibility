# The SSH daemon drops Docker ENV defaults. Preserve the official image's settings
# when starting the process from an SSH session rather than directly as Docker CMD.
export PATH="/root/.cargo/bin:/usr/local/nvidia/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:/usr/local/nvidia/bin"
export LD_LIBRARY_PATH="/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64"
export CUDA_HOME=/usr/local/cuda
export FLASHINFER_VERSION=0.6.18.dev20260807
export FLASHINFER_DISABLE_VERSION_CHECK=1
export SGLANG_FLASHINFER_PR4266_SOURCE=/opt/flashinfer-src
