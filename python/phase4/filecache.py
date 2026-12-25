"""The Windows file cache: warming a file and dropping it, without administrator rights.

`evict` opens the file with FILE_FLAG_NO_BUFFERING and closes it again. When no other handle or
mapping holds the file, Windows then drops the pages it has cached for it (measured here on the
.rrq files; see the Phase 4 notes). It reads and writes nothing.
"""
import ctypes
from ctypes import wintypes

GENERIC_READ = 0x80000000
SHARE_ALL = 0x1 | 0x2 | 0x4
OPEN_EXISTING = 3
FILE_FLAG_NO_BUFFERING = 0x20000000


def evict(path):
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                wintypes.DWORD, wintypes.HANDLE]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    handle = k32.CreateFileW(str(path), GENERIC_READ, SHARE_ALL, None, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING, None)
    if handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    k32.CloseHandle(handle)


def warm(path):
    """Reads the whole file through the cache."""
    buf = bytearray(8 << 20)
    with open(path, "rb", buffering=0) as f:
        while f.readinto(buf):
            pass
