"""Windows GPU memory counters for this process: dedicated (VRAM) and shared (spill)."""
import ctypes
import os
from ctypes import wintypes

_pdh = ctypes.WinDLL("pdh")
_FMT_LARGE, _MORE_DATA = 0x400, 0x800007D2


class _Value(ctypes.Structure):
    _fields_ = [("status", wintypes.DWORD), ("large", ctypes.c_longlong)]


class _Item(ctypes.Structure):
    _fields_ = [("name", wintypes.LPWSTR), ("value", _Value)]


def process_gpu_bytes(pid=None):
    """{'dedicated': bytes, 'shared': bytes} summed over adapters."""
    pid = pid or os.getpid()
    out = {}
    for key, counter in (("dedicated", "Dedicated Usage"), ("shared", "Shared Usage")):
        query, handle = wintypes.HANDLE(), wintypes.HANDLE()
        if _pdh.PdhOpenQueryW(None, None, ctypes.byref(query)):
            raise OSError("PdhOpenQuery failed")
        try:
            path = f"\\GPU Process Memory(pid_{pid}_*)\\{counter}"
            rc = _pdh.PdhAddEnglishCounterW(query, path, None, ctypes.byref(handle))
            rc = rc or _pdh.PdhCollectQueryData(query)
            if rc:
                raise OSError(f"cannot read {path}: 0x{rc & 0xFFFFFFFF:x}")
            size, count = wintypes.DWORD(0), wintypes.DWORD(0)
            args = (handle, _FMT_LARGE, ctypes.byref(size), ctypes.byref(count))
            rc = _pdh.PdhGetFormattedCounterArrayW(*args, None) & 0xFFFFFFFF
            if rc != _MORE_DATA:
                raise OSError(f"no data for {path}: 0x{rc:x}")
            buf = ctypes.create_string_buffer(size.value)
            if _pdh.PdhGetFormattedCounterArrayW(*args, buf):
                raise OSError(f"cannot format {path}")
            items = ctypes.cast(buf, ctypes.POINTER(_Item))
            out[key] = sum(items[i].value.large for i in range(count.value))
        finally:
            _pdh.PdhCloseQuery(query)
    return out
