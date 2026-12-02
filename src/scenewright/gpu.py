"""One GPU for a container: through the NVIDIA container toolkit when Docker has it, else by hand.

Without the toolkit (it needs root to install), a container gets the same as the toolkit would give
it: the GPU's device node plus the control nodes, and the host driver's user-space libraries,
bind-mounted read-only where Ubuntu looks for them, so they always match the host's driver. The
libraries cover compute, NVML, OptiX and EGL: EEVEE renders through EGL, and the blender image's
glvnd file names libEGL_nvidia.so.0. Only that GPU's node is in the container, so EGL (which ignores
CUDA_VISIBLE_DEVICES) cannot land on another one.

    run_args(gpu)   for `docker run`
    compose(gpu)    for the blender service in a compose override
"""

from __future__ import annotations

import functools
import json
import subprocess
from pathlib import Path

HOST_LIB = Path("/lib/x86_64-linux-gnu")
CONTAINER_LIB = "/usr/lib/x86_64-linux-gnu"
# driver libraries, as file-name prefixes: CUDA, NVML and the rest of libnvidia-*, OptiX, NVDEC, EGL/GL
LIBS = ("libcuda.so.", "libcudadebugger.so.", "libnvidia-", "libnvoptix.so.", "libnvcuvid.so.",
        "libEGL_nvidia.so.", "libGLX_nvidia.so.", "libGLESv1_CM_nvidia.so.", "libGLESv2_nvidia.so.")
BINARIES = ("/usr/bin/nvidia-smi", "/usr/share/nvidia/nvoptix.bin")  # nvoptix.bin: Cycles' OptiX denoiser
CONTROL = ("/dev/nvidiactl", "/dev/nvidia-uvm", "/dev/nvidia-uvm-tools", "/dev/nvidia-modeset")


@functools.cache
def toolkit() -> bool:
    out = subprocess.run(["docker", "info", "--format", "{{json .Runtimes}}"], capture_output=True, text=True, check=True)
    return "nvidia" in json.loads(out.stdout)


@functools.cache
def minor(gpu: str) -> int:
    """The device minor (/dev/nvidia<minor>) of the GPU nvidia-smi calls index gpu."""
    out = subprocess.run(["nvidia-smi", "-i", gpu, "--query-gpu=pci.bus_id", "--format=csv,noheader"],
                         capture_output=True, text=True, check=True).stdout.strip()  # fmt: skip
    bus = out.lower()[-12:]  # 00000000:1A:00.0 -> 0000:1a:00.0
    info = Path("/proc/driver/nvidia/gpus", bus, "information").read_text()
    return int(next(line.split(":")[1] for line in info.splitlines() if line.startswith("Device Minor")))


def devices(gpu: str) -> list[str]:
    return [f"/dev/nvidia{minor(gpu)}", *(d for d in CONTROL if Path(d).exists())]


@functools.cache
def mounts() -> list[str]:
    """host:container:ro for every driver library (sonames and versioned files; Docker resolves
    symlinked sources, so each lands as a real file) and the driver's binaries."""
    libs = sorted(p for p in HOST_LIB.iterdir() if p.name.startswith(LIBS) and ".so." in p.name)
    out = [f"{p}:{CONTAINER_LIB}/{p.name}:ro" for p in libs]
    return out + [f"{b}:{b}:ro" for b in BINARIES if Path(b).exists()]


# Mount nvoptix.bin alongside the NVIDIA runtime when present so Cycles OptiX works inside containers.
OPTIX_BIN = "/usr/share/nvidia/nvoptix.bin"


def toolkit_extras() -> list[str]:
    return [f"{OPTIX_BIN}:{OPTIX_BIN}:ro"] if Path(OPTIX_BIN).exists() else []


def run_args(gpu: str) -> list[str]:
    if toolkit():
        return ["--gpus", f"device={gpu}"] + [a for m in toolkit_extras() for a in ("-v", m)]
    return [a for d in devices(gpu) for a in ("--device", d)] + [a for m in mounts() for a in ("-v", m)]


def compose(gpu: str) -> dict:
    if toolkit():
        return {"deploy": {"resources": {"reservations": {"devices": [
            {"driver": "nvidia", "device_ids": [gpu], "capabilities": ["gpu"]}]}}},
                "volumes": toolkit_extras()}  # fmt: skip
    return {"devices": devices(gpu), "volumes": mounts()}
