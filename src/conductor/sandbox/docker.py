"""Container sandbox: the isolation boundary for production (`CONDUCTOR_SANDBOX_BACKEND=docker`).

Each call runs in a throw-away container with no network, a read-only root, all capabilities dropped,
no-new-privileges, pids/memory/CPU limits and a non-root user. Set the Docker runtime to gVisor
(`runsc`) for syscall-level isolation.
"""

from __future__ import annotations

import asyncio
import contextlib
import shutil
import tempfile
import time
import uuid
from pathlib import Path

from conductor.sandbox.base import ExecResult, Sandbox

MAX_CAPTURE = 64_000


class DockerSandbox(Sandbox):
    name = "docker"

    def __init__(
        self,
        *,
        image: str = "python:3.12.16-slim-bookworm",
        timeout: float = 20.0,
        memory_mb: int = 512,
        cpus: float = 1.0,
        runtime: str | None = None,
        docker: str = "docker",
    ) -> None:
        self.image = image
        self.timeout = timeout
        self.memory_mb = memory_mb
        self.cpus = cpus
        self.runtime = runtime
        self.docker = docker

    async def run_python(
        self, code: str, *, files: dict[str, str] | None = None, timeout: float | None = None
    ) -> ExecResult:
        if shutil.which(self.docker) is None:
            raise RuntimeError("docker sandbox selected but the docker CLI is not installed")
        limit = timeout or self.timeout
        work = Path(tempfile.mkdtemp(prefix="conductor-dsbx-"))
        name = f"conductor-sbx-{uuid.uuid4().hex[:12]}"
        try:
            for fname, content in (files or {}).items():
                target = (work / fname).resolve()
                if not target.is_relative_to(work):
                    raise ValueError(f"file name escapes the sandbox: {fname!r}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(content)
            (work / "main.py").write_text(code)
            (work / "out").mkdir()
            work.chmod(0o777)
            (work / "out").chmod(0o777)
            cmd = [
                self.docker,
                "run",
                "--rm",
                "--name",
                name,
                "--network",
                "none",
                "--read-only",
                "--cap-drop",
                "ALL",
                "--security-opt",
                "no-new-privileges",
                "--pids-limit",
                "64",
                "--memory",
                f"{self.memory_mb}m",
                "--memory-swap",
                f"{self.memory_mb}m",
                "--cpus",
                str(self.cpus),
                "--user",
                "65534:65534",
                "--tmpfs",
                "/tmp:rw,size=64m",
                "-e",
                "HOME=/tmp",
                "-v",
                f"{work}:/work:rw",
                "-w",
                "/work",
            ]
            if self.runtime:
                cmd += ["--runtime", self.runtime]
            cmd += [self.image, "python", "-I", "-B", "main.py"]
            started = time.perf_counter()
            proc = await asyncio.create_subprocess_exec(
                *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE, stdin=asyncio.subprocess.DEVNULL
            )
            timed_out = False
            try:
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=limit + 5)
            except TimeoutError:
                timed_out = True
                kill = await asyncio.create_subprocess_exec(
                    self.docker, "kill", name, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL
                )
                await kill.wait()
                with contextlib.suppress(Exception):
                    stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=5)
                stdout, stderr = b"", b""
            produced = {}
            for f in sorted((work / "out").rglob("*"))[:20]:
                if f.is_file() and f.stat().st_size <= 100_000:
                    produced[str(f.relative_to(work / "out"))] = f.read_text(errors="replace")
            return ExecResult(
                stdout=stdout[:MAX_CAPTURE].decode(errors="replace"),
                stderr=stderr[-MAX_CAPTURE:].decode(errors="replace"),
                exit_code=None if timed_out else proc.returncode,
                timed_out=timed_out,
                duration_ms=round((time.perf_counter() - started) * 1000, 1),
                files=produced,
                truncated=len(stdout) > MAX_CAPTURE,
            )
        finally:
            shutil.rmtree(work, ignore_errors=True)
