"""Decide whether this machine is free to work."""

import re
import subprocess
import sys


def _run(*cmd) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def idle_seconds() -> float | None:
    """Seconds since the last keyboard or mouse input. None if it cannot be measured."""
    if sys.platform == "darwin":
        m = re.search(r'"HIDIdleTime" = (\d+)', _run("ioreg", "-c", "IOHIDSystem", "-d", "4"))
        return int(m[1]) / 1e9 if m else None
    if sys.platform == "win32":
        import ctypes

        class Info(ctypes.Structure):
            _fields_ = [("size", ctypes.c_uint), ("time", ctypes.c_uint)]

        info = Info(ctypes.sizeof(Info), 0)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
            return None
        return ((ctypes.windll.kernel32.GetTickCount() - info.time) & 0xFFFFFFFF) / 1000
    out = _run("xprintidle").strip()
    return int(out) / 1000 if out.isdigit() else None


def on_battery() -> bool:
    if sys.platform == "darwin":
        return "Battery Power" in _run("pmset", "-g", "batt")
    return False


def may_work(idle_after: float) -> tuple[bool, str]:
    """idle_after 0 means always work."""
    if idle_after <= 0:
        return True, "always on"
    if on_battery():
        return False, "running on battery"
    idle = idle_seconds()
    if idle is None:
        return False, "cannot measure idle time here; use --idle-after 0 to work anyway"
    return idle >= idle_after, f"idle for {idle:.0f}s"
