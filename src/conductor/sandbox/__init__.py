from __future__ import annotations

from typing import TYPE_CHECKING

from conductor.sandbox.base import ExecResult, Sandbox

if TYPE_CHECKING:
    from conductor.settings import Settings

__all__ = ["ExecResult", "Sandbox", "make_sandbox"]


def make_sandbox(settings: Settings) -> Sandbox:
    if settings.sandbox_backend == "docker":
        from conductor.sandbox.docker import DockerSandbox

        return DockerSandbox(
            image=settings.sandbox_image, timeout=settings.sandbox_timeout, memory_mb=settings.sandbox_memory_mb
        )
    from conductor.sandbox.process import ProcessSandbox

    return ProcessSandbox(timeout=settings.sandbox_timeout, memory_mb=settings.sandbox_memory_mb)
