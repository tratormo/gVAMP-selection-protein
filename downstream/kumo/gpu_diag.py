#!/usr/bin/env python3
"""GPU diagnosis for the current (SLURM) job: raw CUDA driver init, then torch. Called by check_gpu.sh."""
import ctypes
import os
import re
import sys

ERR = {0: "CUDA_SUCCESS", 2: "OUT_OF_MEMORY", 3: "NOT_INITIALIZED", 35: "INSUFFICIENT_DRIVER", 100: "NO_DEVICE",
       101: "INVALID_DEVICE", 304: "OPERATING_SYSTEM", 803: "SYSTEM_DRIVER_MISMATCH",
       804: "COMPAT_NOT_SUPPORTED_ON_DEVICE", 999: "UNKNOWN"}


def driver_check():
    """cuInit straight on libcuda.so.1 (no torch involved) -> (rc, driver CUDA version, text)."""
    try:
        lib = ctypes.CDLL("libcuda.so.1")
    except OSError as e:
        return None, None, f"libcuda.so.1 cannot be loaded ({e})"
    path = next((l.split()[-1] for l in open("/proc/self/maps") if "libcuda.so" in l), "?")
    ver = ctypes.c_int(0)
    lib.cuDriverGetVersion(ctypes.byref(ver))
    rc = lib.cuInit(0)
    n = ctypes.c_int(0)
    if rc == 0:
        lib.cuDeviceGetCount(ctypes.byref(n))
    v = ver.value
    return rc, (v // 1000, (v % 1000) // 10), (f"libcuda: {path} | driver supports CUDA {v // 1000}.{(v % 1000) // 10} | "
                                                f"cuInit -> {rc} ({ERR.get(rc, '?')}) | devices: {n.value}")


rc, drv, text = driver_check()
print("driver check :", text)

import torch  # noqa: E402

ok = torch.cuda.is_available()
built = tuple(int(x) for x in re.findall(r"\d+", torch.version.cuda or "0.0")[:2])
print(f"torch check  : torch {torch.__version__}, built for CUDA {torch.version.cuda}, GPU visible: {ok}")
if ok:
    x = torch.randn(2048, 2048, device="cuda", dtype=torch.float16)
    p = torch.cuda.get_device_properties(0)
    print(f"GPU          : {p.name}, {p.total_memory / 2**30:.0f} GB, fp16 matmul OK: {bool(torch.isfinite(x @ x).all())}")
    if p.total_memory < 40 * 2**30:
        print("NOTE: < 40 GB GPU. 100 columns x ~39k context rows needs ~20 GB per estimator; request an A100/H100/L40S/A40 "
              "(SLURM_GRES in config.sh) or the run may go out of memory.")
    print("GPU CHECK PASSED")
    sys.exit(0)

print("GPU CHECK FAILED. Most likely reason:")
uvm = os.path.exists("/dev/nvidia-uvm")
if rc is None:
    print("  the NVIDIA driver library is not visible inside the job -> node problem; try another node / tell the admins.")
elif rc == 0:
    if drv and built > drv:
        print(f"  torch needs CUDA {built[0]}.{built[1]} but the driver supports only {drv[0]}.{drv[1]} -> set TORCH_INDEX_URL "
              "in the Kumo config (a PyTorch wheel index for that CUDA version) and rerun setup_env.sh.")
    else:
        print("  the driver initialises fine but torch does not -> broken torch install; rerun setup_env.sh.")
elif rc == 35:
    print("  driver too old for this torch build -> set TORCH_INDEX_URL in the Kumo config (a PyTorch wheel index for "
          "an older CUDA version) and rerun setup_env.sh.")
elif rc == 2:
    print("  CUDA cannot reserve its address space: the job has a virtual-memory limit (see 'ulimit -v' above). "
          "Ask the admins, or try `ulimit -v unlimited` at the start of the job.")
elif rc == 803:
    print("  a different libcuda is loaded than the kernel driver (see the libcuda path and LD_LIBRARY_PATH above) -> "
          "remove CUDA 'compat' paths from LD_LIBRARY_PATH / do not load a cuda module.")
elif not uvm:
    print("  /dev/nvidia-uvm does not exist on this node, so no CUDA program can start here (nvidia-smi still works). "
          "Node problem: exclude it (SLURM_EXTRA=\"--exclude=<node>\") or request another GPU type, and tell the admins.")
else:
    print(f"  CUDA driver init fails on this node ({ERR.get(rc, rc)}) -> not a torch problem. Try another node or GPU type "
          "(bash check_gpu.sh --exclude=<node>  or  --gres=gpu:<type>:1); if all fail, send this output to the admins.")
sys.exit(1)
