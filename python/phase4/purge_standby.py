"""Empties the Windows standby list, so that no file is left in the file cache. Needs administrator
rights; start it yourself from an administrator terminal. Nothing here asks for elevation.

    python -I python\\phase4\\purge_standby.py            purge once
    python -I python\\phase4\\purge_standby.py --watch    purge whenever `bench.py --purge-helper` asks

In watch mode it answers requests left in data/phase4/purge until it is stopped with Ctrl+C. The only
thing a request can make it do is purge. Standard library only, and no imports from this project.
"""
import argparse
import ctypes
import json
import os
import pathlib
import time
from ctypes import wintypes

FOLDER = pathlib.Path(__file__).resolve().parents[2] / "data/phase4/purge"
SYSTEM_MEMORY_LIST_INFORMATION = 80
MEMORY_PURGE_STANDBY_LIST = 4


def _enable_privilege(name):
    advapi = ctypes.WinDLL("advapi32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)

    class Privileges(ctypes.Structure):
        _fields_ = [("count", wintypes.DWORD), ("low", wintypes.DWORD), ("high", wintypes.LONG),
                    ("attributes", wintypes.DWORD)]

    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    advapi.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    advapi.LookupPrivilegeValueW.argtypes = [wintypes.LPCWSTR, wintypes.LPCWSTR, ctypes.c_void_p]
    advapi.AdjustTokenPrivileges.argtypes = [wintypes.HANDLE, wintypes.BOOL, ctypes.c_void_p, wintypes.DWORD,
                                             ctypes.c_void_p, ctypes.c_void_p]
    token = wintypes.HANDLE()
    if not advapi.OpenProcessToken(kernel.GetCurrentProcess(), 0x20 | 0x8, ctypes.byref(token)):
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        p = Privileges(1, 0, 0, 0x2)     # enabled
        if not advapi.LookupPrivilegeValueW(None, name, ctypes.byref(p, Privileges.low.offset)):
            raise ctypes.WinError(ctypes.get_last_error())
        ok = advapi.AdjustTokenPrivileges(token, False, ctypes.byref(p), 0, None, None)
        if not ok or ctypes.get_last_error() == 1300:     # ERROR_NOT_ALL_ASSIGNED
            raise PermissionError(f"{name} is not available: run this from an administrator terminal")
    finally:
        kernel.CloseHandle(token)


def purge():
    _enable_privilege("SeProfileSingleProcessPrivilege")
    ntdll = ctypes.WinDLL("ntdll")
    ntdll.NtSetSystemInformation.argtypes = [ctypes.c_int, ctypes.c_void_p, wintypes.ULONG]
    ntdll.NtSetSystemInformation.restype = ctypes.c_long
    command = ctypes.c_int(MEMORY_PURGE_STANDBY_LIST)
    status = ntdll.NtSetSystemInformation(SYSTEM_MEMORY_LIST_INFORMATION, ctypes.byref(command),
                                          ctypes.sizeof(command))
    if status:
        raise OSError(f"NtSetSystemInformation failed with status 0x{status & 0xffffffff:08X}")


def _write(path, value):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value), encoding="utf-8")
    os.replace(tmp, path)


def request(folder=FOLDER, timeout=60):
    """Asks a watching helper to purge. Raises if it does not, or does not answer."""
    folder.mkdir(parents=True, exist_ok=True)
    nonce = f"{os.getpid()}-{time.time_ns()}"
    _write(folder / "request.json", {"nonce": nonce})
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        try:
            done = json.loads((folder / "done.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            done = {}
        if done.get("nonce") == nonce:
            if done.get("error"):
                raise RuntimeError(f"the purge helper could not purge: {done['error']}")
            return
        time.sleep(0.1)
    raise RuntimeError("the purge helper did not answer: is `purge_standby.py --watch` running?")


def watch(folder=FOLDER):
    folder.mkdir(parents=True, exist_ok=True)
    print(f"waiting for requests in {folder}; Ctrl+C to stop", flush=True)
    last = None
    while True:
        try:
            nonce = json.loads((folder / "request.json").read_text(encoding="utf-8"))["nonce"]
        except (OSError, ValueError, KeyError):
            nonce = last
        if nonce != last:
            try:
                purge()
                error = None
            except OSError as e:
                error = str(e)
            _write(folder / "done.json", {"nonce": nonce, "error": error})
            print("purged" if error is None else error, flush=True)
            last = nonce
        time.sleep(0.1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--watch", action="store_true")
    if ap.parse_args().watch:
        watch()
    else:
        purge()
        print("standby list purged")
