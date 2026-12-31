"""Run external CLI tools via `os.posix_spawn` instead of `fork()`.

On macOS under Python 3.12 (`_USE_POSIX_SPAWN = True`, no `_HAVE_POSIX_SPAWN_CLOSEFROM`),
`subprocess.run(["gdalbuildvrt", ...])` defaults to `close_fds=True` with a bare executable name,
which bypasses `os.posix_spawn` and falls back to `fork()`.  If `rasterio`, `geopandas`, `pyogrio`,
or `libproj` has been used in a multi-threaded process, `libproj`'s `pthread_atfork` child handler
calls non-async-signal-safe `sqlite3_log` / `_os_log` routines inside the forked child and crashes
with `SIGSEGV`.

Resolving the executable to a path with a directory component and passing `close_fds=False`
satisfies Python 3.12's `_execute_child` fast path (`os.posix_spawn`) with zero `fork()`.
(Python 3.13+ adds `_HAVE_POSIX_SPAWN_CLOSEFROM`, where `close_fds=True` also uses `posix_spawn`.)
Because `close_fds=False` is required on Python 3.12, callers must not leave non-`O_CLOEXEC` file
descriptors (such as open `rasterio` datasets) open in sibling threads while calling `run_tool`.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence

# Kwargs that force Python 3.12's subprocess._execute_child back to _fork_exec.
_FORK_ONLY_KWARGS = (
    "cwd",
    "preexec_fn",
    "pass_fds",
    "start_new_session",
    "process_group",
    "gid",
    "gids",
    "uid",
    "umask",
)


def resolve_executable(cmd0: str, env: Mapping[str, str] | None = None) -> str:
    """Resolve `cmd0` to a path containing a directory separator, or raise `FileNotFoundError`.

    Never falls back to a bare tool name, which would force `fork_exec` just to report `ENOENT`."""
    if os.path.dirname(cmd0):
        return cmd0
    search_path = env.get("PATH") if env is not None else None
    exe = shutil.which(cmd0, path=search_path)
    if exe is None:
        raise FileNotFoundError(2, "No such file or directory", cmd0)
    return exe


def run_tool(cmd: Sequence[str], **kwargs) -> subprocess.CompletedProcess:
    """Run external command `cmd` via `os.posix_spawn` (resolved `executable` + `close_fds=False`)."""
    args = [os.fspath(a) for a in cmd]
    if not args:
        raise ValueError("cmd must not be empty")
    if kwargs.pop("close_fds", False):
        raise ValueError("run_tool requires close_fds=False on Python 3.12 to stay on os.posix_spawn")
    if kwargs.get("shell"):
        raise ValueError("run_tool does not support shell=True")
    for k in _FORK_ONLY_KWARGS:
        val = kwargs.get(k)
        if val is not None and val is not False and val != () and val != -1:
            raise ValueError(f"run_tool does not allow {k!r} (forces fork_exec on Python 3.12)")
    exe = resolve_executable(args[0], env=kwargs.get("env"))
    return subprocess.run(args, executable=exe, close_fds=False, **kwargs)
