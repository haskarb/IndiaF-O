"""macOS launchd LaunchAgent manager for automated 09:25 & 15:10 IST market-hours alerts."""

from __future__ import annotations

import os
import plistlib
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

LAUNCHD_LABEL = "com.indiafno.alerts"


def default_plist_path() -> Path:
    """Return the standard per-user macOS LaunchAgents plist path."""
    return Path.home() / "Library" / "LaunchAgents" / f"{LAUNCHD_LABEL}.plist"


def resolve_uv_binary() -> str:
    """Locate the `uv` binary cleanly across Homebrew and local installs."""
    found = shutil.which("uv")
    if found:
        return found
    for candidate in (
        Path.home() / ".local" / "bin" / "uv",
        Path("/opt/homebrew/bin/uv"),
        Path("/usr/local/bin/uv"),
    ):
        if candidate.exists():
            return str(candidate)
    return "uv"


def build_launchd_plist(
    project_root: Path,
    uv_path: str | None = None,
    interval_seconds: int = 120,
) -> bytes:
    """Generate a macOS launchd plist polling IST market hours every `interval_seconds`."""
    root = project_root.resolve()
    uv_bin = uv_path or resolve_uv_binary()
    uv_dir = str(Path(uv_bin).parent) if "/" in uv_bin else ""
    path_parts = [p for p in [uv_dir, "/opt/homebrew/bin", "/usr/local/bin", "/usr/bin", "/bin"] if p]
    unique_path = ":".join(dict.fromkeys(path_parts))
    data_dir = root / "data"

    payload: dict[str, Any] = {
        "Label": LAUNCHD_LABEL,
        "ProgramArguments": [
            uv_bin,
            "run",
            "python",
            "-m",
            "fno_advisor.alerts.runner",
            "--scheduled",
        ],
        "WorkingDirectory": str(root),
        "StartInterval": int(interval_seconds),
        "RunAtLoad": False,
        "EnvironmentVariables": {
            "PATH": unique_path,
            "PYTHONUNBUFFERED": "1",
        },
        "StandardOutPath": str(data_dir / "launchd_alerts.out.log"),
        "StandardErrorPath": str(data_dir / "launchd_alerts.err.log"),
    }
    return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=True)


def _default_run(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
    msg = (proc.stdout or proc.stderr or "").strip()
    return proc.returncode, msg


def get_launchd_status(
    plist_path: Path | None = None,
    run_fn: Callable[[list[str]], tuple[int, str]] | None = None,
) -> dict[str, Any]:
    """Safely report LaunchAgent installation and launchctl registration state."""
    target = plist_path or default_plist_path()
    try:
        installed = target.exists()
    except OSError:
        installed = False
    if sys.platform != "darwin":
        return {
            "supported": False,
            "installed": installed,
            "loaded": False,
            "plist_path": str(target),
            "detail": "launchd background schedule is available on macOS only.",
        }

    runner = run_fn or _default_run
    uid = os.getuid()
    loaded = False
    detail = "Not installed"
    try:
        rc, _ = runner(["/bin/launchctl", "print", f"gui/{uid}/{LAUNCHD_LABEL}"])
        if rc == 0:
            loaded = True
            detail = (
                "Active in launchd (2-min Hold/Exit watch 09:15–15:30 IST + "
                "full scans at 09:25 & 15:10 IST Mon–Fri)"
            )
        else:
            rc2, _ = runner(["/bin/launchctl", "list", LAUNCHD_LABEL])
            loaded = rc2 == 0
            if loaded:
                detail = "Active in launchd"
            elif installed:
                detail = "Plist written on disk, not currently loaded in launchctl"
    except (OSError, subprocess.SubprocessError) as exc:
        detail = f"Plist {'present' if installed else 'absent'} (launchctl check skipped: {exc})"

    return {
        "supported": True,
        "installed": installed,
        "loaded": loaded,
        "plist_path": str(target),
        "detail": detail,
    }


def install_launchd_agent(
    project_root: Path,
    plist_path: Path | None = None,
    uv_path: str | None = None,
    run_fn: Callable[[list[str]], tuple[int, str]] | None = None,
) -> tuple[bool, str]:
    """Write the LaunchAgent plist and load it into the current user's GUI domain."""
    if sys.platform != "darwin":
        return False, "launchd installation is supported on macOS only."

    target = plist_path or default_plist_path()
    root = project_root.resolve()
    (root / "data").mkdir(parents=True, exist_ok=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(build_launchd_plist(root, uv_path=uv_path))

    runner = run_fn or _default_run
    uid = os.getuid()
    try:
        runner(["/bin/launchctl", "bootout", f"gui/{uid}/{LAUNCHD_LABEL}"])
        rc, msg = runner(["/bin/launchctl", "bootstrap", f"gui/{uid}", str(target)])
        if rc != 0:
            rc, msg = runner(["/bin/launchctl", "load", "-w", str(target)])
        if rc == 0:
            return True, f"Installed and loaded {LAUNCHD_LABEL} at {target}"
        return False, f"Wrote {target}, but launchctl failed: {msg}"
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"Wrote {target}, but launchctl failed: {exc}"


def uninstall_launchd_agent(
    plist_path: Path | None = None,
    run_fn: Callable[[list[str]], tuple[int, str]] | None = None,
) -> tuple[bool, str]:
    """Unload the LaunchAgent and remove its plist file."""
    target = plist_path or default_plist_path()
    runner = run_fn or _default_run
    if sys.platform == "darwin":
        uid = os.getuid()
        try:
            runner(["/bin/launchctl", "bootout", f"gui/{uid}/{LAUNCHD_LABEL}"])
            if target.exists():
                runner(["/bin/launchctl", "unload", "-w", str(target)])
        except (OSError, subprocess.SubprocessError):
            pass

    if target.exists():
        target.unlink()
        return True, f"Uninstalled {LAUNCHD_LABEL} and removed {target}"
    return True, f"{LAUNCHD_LABEL} was not installed."
