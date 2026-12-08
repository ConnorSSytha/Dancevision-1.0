"""Run UNMODIFIED upstream GVHMR code without CUDA (Apple Silicon: MPS / CPU).

Upstream hard-codes CUDA (``.cuda()`` on tensors, modules and Lightning modules, YOLO
``device="cuda"``, the pytorch3d renderer on "cuda", ``torch.cuda`` sync/timing calls, ``torch.load``
of checkpoints without ``map_location``). Importing this module redirects those calls; no upstream
file is edited. On a machine where CUDA is available it does nothing, so the same code runs unchanged
on a Linux/NVIDIA worker.

* ``.cuda()``                         -> ``current device`` (``set_device``; default ``GVHMR_DEVICE`` or mps)
* YOLO tracking ``device="cuda"``     -> the current device
* pytorch3d rendering                 -> CPU (pytorch3d has no MPS rasterizer)
* ``torch.cuda.synchronize/Event/get_device_*`` -> MPS equivalents / labels
* ``torch.load``                      -> ``map_location="cpu"`` unless given

Measured on an M1 (torch 2.3.0): the ViT stages run on MPS; the GVHMR transformer hits an MPS
assertion (``MPSNDArrayDescriptor sliceDimension``) and must run on the CPU (0.2 s for 4 s of video).

Run an upstream script (from the GVHMR checkout):
    <engine python> mac_shim.py tools/demo/demo.py --video=inputs/demo/clip.mp4
"""

from __future__ import annotations

import os
import runpy
import sys
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # unsupported MPS ops fall back to the CPU

import torch  # noqa: E402

ACTIVE = not torch.cuda.is_available()
_device = torch.device(os.environ.get("GVHMR_DEVICE", "mps" if torch.backends.mps.is_available() else "cpu"))


def set_device(name: str) -> None:
    """Where redirected ``.cuda()`` calls go from now on (e.g. "mps" for the ViTs, "cpu" for GVHMR)."""
    global _device
    _device = torch.device(name)


def current_device() -> torch.device:
    return _device if ACTIVE else torch.device("cuda")


def _sync(*_a, **_k) -> None:
    if _device.type == "mps":
        torch.mps.synchronize()


def _to_dev(self, *_a, **_k):  # noqa: ANN001,ANN202
    return self.to(_device)


def _tensor_cuda(self, device=None, non_blocking=False, memory_format=torch.preserve_format):  # noqa: ANN001,ANN202,ARG001
    return self.to(_device, non_blocking=non_blocking)


class _Event:
    """torch.cuda.Event replacement for upstream's timing helpers."""

    def __init__(self, *_a, **_k) -> None:
        self.t = 0.0

    def record(self, *_a, **_k) -> None:
        _sync()
        self.t = time.perf_counter()

    def elapsed_time(self, other: _Event) -> float:
        return (other.t - self.t) * 1000.0


def _cpu(x):  # noqa: ANN001,ANN202
    return x.cpu() if torch.is_tensor(x) else x


def _install() -> None:
    import torch._dynamo  # noqa: F401  (registers its CUDA device interface with the real Event first)

    torch.Tensor.cuda = _tensor_cuda  # type: ignore[assignment]
    torch.nn.Module.cuda = _to_dev  # type: ignore[assignment]
    for mod in ("lightning_fabric.utilities.device_dtype_mixin", "lightning.fabric.utilities.device_dtype_mixin"):
        try:
            m = __import__(mod, fromlist=["_DeviceDtypeModuleMixin"])
        except ImportError:
            continue
        for cls_name in ("_DeviceDtypeModuleMixin", "DeviceDtypeModuleMixin"):  # Lightning modules override .cuda()
            if hasattr(m, cls_name):
                getattr(m, cls_name).cuda = _to_dev
    torch.cuda.synchronize = _sync  # type: ignore[assignment]
    torch.cuda.Event = _Event  # type: ignore[assignment,misc]
    torch.cuda.get_device_name = lambda *_a, **_k: f"{_device.type} (CUDA calls redirected by mac_shim)"  # type: ignore[assignment]
    torch.cuda.get_device_properties = lambda *_a, **_k: f"{_device.type} (no CUDA on this machine)"  # type: ignore[assignment]
    torch.cuda.memory_allocated = lambda *_a, **_k: 0  # type: ignore[assignment]
    torch.cuda.max_memory_allocated = lambda *_a, **_k: 0  # type: ignore[assignment]

    load = torch.load

    def load_cpu(f, map_location=None, *a, **k):  # noqa: ANN001,ANN002,ANN003,ANN202
        return load(f, map_location if map_location is not None else "cpu", *a, **k)

    torch.load = load_cpu  # type: ignore[assignment]

    try:
        from ultralytics import YOLO

        track = YOLO.track

        def track_dev(self, *a, **k):  # noqa: ANN001,ANN002,ANN003,ANN202
            if k.get("device") == "cuda":
                k["device"] = _device.type
            return track(self, *a, **k)

        YOLO.track = track_dev  # type: ignore[method-assign]
    except ImportError:
        pass

    try:
        import hmr4d.utils.vis.renderer as r
    except ImportError:
        return
    init = r.Renderer.__init__

    def init_cpu(self, *a, **k):  # noqa: ANN001,ANN002,ANN003,ANN202
        k["device"] = "cpu"
        init(self, *[_cpu(x) for x in a], **{n: _cpu(v) for n, v in k.items()})

    def cpu_method(fn):  # noqa: ANN001,ANN202
        def wrapped(self, *a, **k):  # noqa: ANN001,ANN002,ANN003,ANN202
            return fn(self, *[_cpu(x) for x in a], **{n: _cpu(v) for n, v in k.items()})

        return wrapped

    def cpu_function(fn):  # noqa: ANN001,ANN202
        def wrapped(*a, **k):  # noqa: ANN002,ANN003,ANN202
            k["device"] = "cpu"
            return fn(*[_cpu(x) for x in a], **{n: _cpu(v) for n, v in k.items()})

        return wrapped

    r.Renderer.__init__ = init_cpu  # type: ignore[method-assign]
    for name in ("render_mesh", "render_with_ground", "create_camera"):
        setattr(r.Renderer, name, cpu_method(getattr(r.Renderer, name)))
    for name in ("get_global_cameras", "get_global_cameras_static"):
        setattr(r, name, cpu_function(getattr(r, name)))


if ACTIVE:
    _install()

if __name__ == "__main__":
    script = sys.argv[1]
    sys.argv = [script, *sys.argv[2:]]
    print(f"[mac_shim] running {script} with CUDA calls redirected to {_device} (rendering on cpu)", flush=True)
    runpy.run_path(script, run_name="__main__")
