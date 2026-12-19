"""Local subprocess sandbox (defence in depth for cooperative workloads; use Docker/gVisor as the boundary).

Layers: fresh temp workspace, isolated interpreter (`-I -B`), minimal environment, rlimits applied by the
harness (memory, CPU, file size, open files, processes), stdout/stderr written to files so RLIMIT_FSIZE caps
them, a wall-clock timeout that kills the whole process group, and a fresh network namespace (no network)
when unprivileged user namespaces are available.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import sys
import tempfile
import time
from importlib import resources
from pathlib import Path

from conductor.sandbox.base import ExecResult, Sandbox

MAX_CAPTURE = 64_000


def _unshare_works() -> bool:
    exe = shutil.which("unshare")
    if exe is None or not sys.platform.startswith("linux"):
        return False
    import subprocess

    try:
        r = subprocess.run([exe, "-rn", "true"], capture_output=True, timeout=5, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return r.returncode == 0


class ProcessSandbox(Sandbox):
    name = "process"

    def __init__(
        self,
        *,
        timeout: float = 20.0,
        memory_mb: int = 512,
        cpu_s: int | None = None,
        fsize_mb: int = 16,
        nproc: int = 64,
        isolate_network: bool = True,
        python: str | None = None,
    ) -> None:
        self.timeout = timeout
        self.memory_mb = memory_mb
        self.cpu_s = cpu_s or int(timeout) + 1
        self.fsize_mb = fsize_mb
        self.nproc = nproc
        self.python = python or sys.executable
        self._netns: bool | None = None if isolate_network else False

    async def run_python(
        self, code: str, *, files: dict[str, str] | None = None, timeout: float | None = None
    ) -> ExecResult:
        if self._netns is None:
            self._netns = await asyncio.to_thread(_unshare_works)
        limit = timeout or self.timeout
        work = Path(tempfile.mkdtemp(prefix="conductor-sbx-"))
        try:
            for name, content in (files or {}).items():
                target = (work / name).resolve()
                if not target.is_relative_to(work):
                    raise ValueError(f"file name escapes the sandbox: {name!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content)
            (work / "main.py").write_text(code)
            harness = work / "_harness.py"
            harness.write_text(resources.files("conductor.sandbox").joinpath("harness.py").read_text())
            (work / "_limits.json").write_text(
                json.dumps(
                    {
                        "memory_mb": self.memory_mb,
                        "cpu_s": self.cpu_s,
                        "fsize_mb": self.fsize_mb,
                        "nproc": self.nproc,
                        "entry": str(work / "main.py"),
                    }
                )
            )
            cmd = [self.python, "-I", "-B", str(harness), str(work / "_limits.json")]
            if self._netns:
                cmd = ["unshare", "-rn", *cmd]
            env = {
                "PATH": "/usr/bin:/bin",
                "HOME": str(work),
                "TMPDIR": str(work),
                "LANG": "C.UTF-8",
                "OMP_NUM_THREADS": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "MKL_NUM_THREADS": "1",
            }
            out_path, err_path = work / "_stdout", work / "_stderr"
            started = time.perf_counter()
            with out_path.open("wb") as out, err_path.open("wb") as err:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    cwd=work,
                    env=env,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=out,
                    stderr=err,
                    start_new_session=True,
                )
                timed_out = False
                try:
                    await asyncio.wait_for(proc.wait(), timeout=limit)
                except TimeoutError:
                    timed_out = True
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(proc.pid, signal.SIGKILL)
                    await proc.wait()
            stdout = out_path.read_bytes()
            stderr = err_path.read_bytes()
            truncated = len(stdout) > MAX_CAPTURE or len(stderr) > MAX_CAPTURE
            produced: dict[str, str] = {}
            out_dir = work / "out"
            if out_dir.is_dir():
                for f in sorted(out_dir.rglob("*"))[:20]:
                    if f.is_file() and f.stat().st_size <= 100_000:
                        produced[str(f.relative_to(out_dir))] = f.read_text(errors="replace")
            return ExecResult(
                stdout=stdout[:MAX_CAPTURE].decode(errors="replace"),
                stderr=stderr[-MAX_CAPTURE:].decode(errors="replace"),
                exit_code=None if timed_out else proc.returncode,
                timed_out=timed_out,
                duration_ms=round((time.perf_counter() - started) * 1000, 1),
                files=produced,
                truncated=truncated,
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)
