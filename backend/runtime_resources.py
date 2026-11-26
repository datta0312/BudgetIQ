"""Small, dependency-free memory diagnostics and process-wide model locking."""
import functools
import logging
import os
import threading
from pathlib import Path

MODEL_LOCK = threading.RLock()
logger = logging.getLogger("budgetiq.memory")


def memory_snapshot():
    """RSS/peak RSS in MiB; Linux cgroup usage includes more than process RSS."""
    result = {}
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in (
                    "PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                    "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage",
                    "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        if psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
            result.update(rss_mib=counters.WorkingSetSize / 1048576,
                          peak_rss_mib=counters.PeakWorkingSetSize / 1048576)
    else:
        try:
            fields = dict(line.split(":", 1) for line in Path("/proc/self/status").read_text().splitlines() if ":" in line)
            result.update(rss_mib=int(fields["VmRSS"].split()[0]) / 1024,
                          peak_rss_mib=int(fields["VmHWM"].split()[0]) / 1024)
        except (OSError, KeyError, ValueError):
            pass
        for key, paths in {
            "cgroup_used_mib": ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
            "cgroup_limit_mib": ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"),
            "cgroup_peak_mib": ("/sys/fs/cgroup/memory.peak", "/sys/fs/cgroup/memory/memory.max_usage_in_bytes"),
        }.items():
            for path in paths:
                try:
                    result[key] = int(Path(path).read_text().strip()) / 1048576
                    break
                except (OSError, ValueError):
                    continue
    return {key: round(value, 2) for key, value in result.items()}


def log_memory(stage):
    logger.info("Memory stage=%s pid=%s measurements=%s", stage, os.getpid(), memory_snapshot())


def serialized_model_work(fn):
    """Prevent duplicate lazy loads and overlapping CPU model working sets."""
    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        with MODEL_LOCK:
            try:
                return fn(*args, **kwargs)
            except MemoryError:
                logger.exception("Memory allocation failed in %s; increase instance RAM. %s", fn.__qualname__, memory_snapshot())
                raise RuntimeError("Insufficient RAM for local model work; increase the backend instance memory.") from None
    return wrapped
