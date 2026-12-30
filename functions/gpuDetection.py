import platform
from dataclasses import dataclass

from llama_cpp import llama_supports_gpu_offload


@dataclass(frozen=True)
class GpuStatus:
    """Whether the GPU can be used and, if not, the reason to show the user."""
    available: bool
    reason: str = ""


def detectGpu() -> GpuStatus:
    # llama.cpp's Metal backend produces garbled text on Intel Macs' AMD GPUs
    # (concurrent dispatch). GGML_METAL_CONCURRENCY_DISABLE=1 corrects it, but
    # was several times slower than the CPU, so these GPUs are not offered.
    if platform.system() == "Darwin" and platform.machine() != "arm64":
        return GpuStatus(
            False, "Metal requires Apple silicon and arm64 Python; using CPU."
        )

    # False when the build is CPU-only or no GPU device is found.
    if not llama_supports_gpu_offload():
        return GpuStatus(False, "No GPU usable by llama-cpp-python; using CPU.")

    return GpuStatus(True)
