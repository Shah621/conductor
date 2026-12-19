# Runs *inside* the sandboxed interpreter (`python -I -B harness.py limits.json code.py`).
# Applies resource limits to itself before executing untrusted code, so no preexec_fn is needed
# (preexec_fn is unsafe in multi-threaded parents such as an asyncio server).
import contextlib
import json
import os
import resource
import runpy
import sys


def main() -> None:
    with open(sys.argv[1]) as f:
        limits = json.loads(f.read())
    mem = int(limits["memory_mb"]) * 1024 * 1024
    for res, value in (
        (resource.RLIMIT_AS, mem),
        (resource.RLIMIT_DATA, mem),
        (resource.RLIMIT_CPU, int(limits["cpu_s"])),
        (resource.RLIMIT_FSIZE, int(limits["fsize_mb"]) * 1024 * 1024),
        (resource.RLIMIT_NOFILE, 64),
        (resource.RLIMIT_CORE, 0),
    ):
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(res, (value, value))
    if hasattr(resource, "RLIMIT_NPROC"):
        with contextlib.suppress(ValueError, OSError):
            resource.setrlimit(resource.RLIMIT_NPROC, (int(limits["nproc"]), int(limits["nproc"])))
    os.makedirs("out", exist_ok=True)
    sys.argv = ["main.py"]
    runpy.run_path(limits["entry"], run_name="__main__")


if __name__ == "__main__":
    main()
