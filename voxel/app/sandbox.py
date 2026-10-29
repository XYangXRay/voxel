"""OS-level sandbox for Python run from the chat box.

Code runs in a separate interpreter (this pixi env) confined by the OS:

* macOS: ``sandbox-exec`` with a deny-by-default profile.
* Linux: ``bwrap`` (bubblewrap) with no network and only bind-mounted paths.

Inside the sandbox the code can read the Python runtime and the ``voxel``
package, read/write a private scratch directory (its cwd/HOME/TMPDIR), and
nothing else: no network, no other processes, and no other files unless the
user grants a path (read-only or read-write). If no sandbox tool is available,
execution is refused (fail closed).
"""

from __future__ import annotations

import asyncio
import os
import re
import shutil
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

_PKG_DIR = Path(__file__).resolve().parents[1]  # .../voxel (package source)
_REPO_ROOT = _PKG_DIR.parent


class SandboxError(RuntimeError):
    pass


@dataclass(frozen=True)
class Grant:
    path: str  # resolved absolute path
    write: bool = False

    def label(self) -> str:
        return f"{'read-write' if self.write else 'read-only'}: {self.path}"


def backend() -> Optional[str]:
    if sys.platform == "darwin" and shutil.which("sandbox-exec"):
        return "sandbox-exec"
    if sys.platform.startswith("linux") and shutil.which("bwrap"):
        return "bwrap"
    return None


def resolve_grant(path: str, write: bool = False) -> Grant:
    """Validate a user/model-supplied path and turn it into a Grant."""
    raw = (path or "").strip()
    if not raw:
        raise SandboxError("empty path")
    p = Path(os.path.expanduser(raw))
    if not p.is_absolute():
        raise SandboxError(f"path must be absolute: {raw}")
    p = Path(os.path.realpath(p))
    target = p if p.exists() else p.parent
    if not target.exists():
        raise SandboxError(f"path does not exist: {p}")
    if p == Path(p.anchor) or p == Path.home().resolve():
        raise SandboxError(f"refusing to grant the whole {'filesystem' if p == Path(p.anchor) else 'home directory'}")
    return Grant(str(p), bool(write))


def _sb_str(path: str) -> str:
    return '"' + path.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _runtime_paths() -> list[str]:
    paths = {os.path.realpath(sys.prefix), os.path.realpath(sys.base_prefix)}
    return sorted(paths)


def _macos_profile(scratch: str, grants: Iterable[Grant]) -> str:
    exe = os.path.realpath(sys.executable)
    reads = [*_runtime_paths(), str(_PKG_DIR)]
    rules = [
        "(version 1)",
        "(deny default)",
        "(allow process-fork)",
        f"(allow process-exec (literal {_sb_str(exe)}))",
        "(allow signal (target self))",
        "(allow sysctl-read)",
        # stat() anywhere (path resolution needs it); file *contents* stay denied.
        "(allow file-read-metadata)",
        "(allow file-read* (subpath \"/System\") (subpath \"/usr/lib\") (subpath \"/usr/share\")"
        " (subpath \"/private/var/db/timezone\") (subpath \"/private/var/db/dyld\") (subpath \"/dev\")"
        " (literal \"/\") (literal \"/private/etc/localtime\"))",
        # dyld must map shared libraries executable (separate from file-read*).
        "(allow file-map-executable (subpath \"/System\") (subpath \"/usr/lib\")"
        + "".join(f" (subpath {_sb_str(p)})" for p in _runtime_paths())
        + ")",
        "(allow file-write-data (literal \"/dev/null\"))",
        "(allow mach-lookup (global-name \"com.apple.system.opendirectoryd.libinfo\")"
        " (global-name \"com.apple.system.notification_center\") (global-name \"com.apple.logd\"))",
        "(allow ipc-posix-shm)",
        # Directory listing of the repo root only (to import ``voxel``), not its files.
        f"(allow file-read-data (literal {_sb_str(str(_REPO_ROOT))}))",
        "(allow file-read* " + " ".join(f"(subpath {_sb_str(p)})" for p in reads) + ")",
        f"(allow file-read* file-write* (subpath {_sb_str(scratch)}))",
    ]
    for g in grants:
        ops = "file-read* file-write*" if g.write else "file-read*"
        rules.append(f"(allow {ops} (subpath {_sb_str(g.path)}))")
    return "\n".join(rules)


def _bwrap_args(scratch: str, grants: Iterable[Grant]) -> list[str]:
    args = [
        "bwrap", "--die-with-parent", "--new-session", "--unshare-all",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
    ]
    for sys_path in ("/usr", "/lib", "/lib64", "/bin", "/etc/ld.so.cache", "/etc/localtime", "/etc/alternatives"):
        args += ["--ro-bind-try", sys_path, sys_path]
    for p in [*_runtime_paths(), str(_PKG_DIR)]:
        args += ["--ro-bind", p, p]
    args += ["--bind", scratch, scratch]
    for g in grants:
        args += ["--bind" if g.write else "--ro-bind", g.path, g.path]
    return args + ["--chdir", scratch]


def _limits(cpu_seconds: int):
    def apply():
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (cpu_seconds, cpu_seconds))
        two_gb = 2 * 1024**3
        resource.setrlimit(resource.RLIMIT_FSIZE, (two_gb, two_gb))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

    return apply


class Sandbox:
    """One scratch directory per chat session; each run is a fresh process."""

    def __init__(self):
        self.backend = backend()
        self.scratch = os.path.realpath(tempfile.mkdtemp(prefix="voxel-sandbox-"))

    async def run(self, code: str, grants: Iterable[Grant], timeout: float, max_output: int) -> dict:
        if self.backend is None:
            raise SandboxError(
                "No OS sandbox available (needs sandbox-exec on macOS or bwrap on Linux); "
                "Python execution is disabled."
            )
        grants = list(grants)
        main = Path(self.scratch) / "_voxel_main.py"
        # -I ignores PYTHONPATH, so the repo root is added explicitly for ``import voxel``.
        main.write_text(f"import sys\nsys.path.insert(0, {str(_REPO_ROOT)!r})\n" + code)

        python = [os.path.realpath(sys.executable), "-I", "-B", str(main)]
        if self.backend == "sandbox-exec":
            cmd = ["sandbox-exec", "-p", _macos_profile(self.scratch, grants), *python]
        else:
            cmd = [*_bwrap_args(self.scratch, grants), *python]

        env = {
            "PATH": f"{os.path.dirname(os.path.realpath(sys.executable))}:/usr/bin:/bin",
            "HOME": self.scratch,
            "TMPDIR": self.scratch,
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": self.scratch,
            "LANG": os.environ.get("LANG", "en_US.UTF-8"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4"),
        }
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=self.scratch,
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
            preexec_fn=_limits(int(timeout) + 5),
        )
        timed_out = False
        try:
            out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
            proc.kill()
            out, _ = await proc.communicate()
            if isinstance(exc, asyncio.CancelledError):
                raise
            timed_out = True
        text = out.decode(errors="replace")
        if len(text) > max_output:
            text = text[: max_output // 2] + "\n… (truncated) …\n" + text[-max_output // 2 :]
        result = {"exit_code": proc.returncode, "output": text, "scratch_dir": self.scratch}
        if timed_out:
            result["error"] = f"timed out after {timeout:g}s"
        blocked = sorted(set(re.findall(r"Operation not permitted: '(/[^']+)'", text)))
        if blocked:
            result["blocked_paths"] = blocked
            result["hint"] = "Sandbox blocked access to these paths; the user must grant them."
        elif "Operation not permitted" in text:
            result["hint"] = "Blocked by the sandbox (network and subprocesses are not allowed)."
        return result
