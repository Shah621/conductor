"""Worker process: claims runnable runs from the store and executes activations concurrently.

Scale horizontally by running more workers: the store hands each run to exactly one worker at a time
(leases + fencing), and a crashed worker's runs are picked up once its lease expires.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal

from conductor.durable.engine import Engine

log = logging.getLogger("conductor.worker")


class Worker:
    def __init__(
        self,
        engine: Engine,
        *,
        concurrency: int = 8,
        poll_interval: float = 1.0,
        workflow_keys: list[str] | None = None,
        name: str | None = None,
    ) -> None:
        self.engine = engine
        self.concurrency = concurrency
        self.poll_interval = poll_interval
        self.workflow_keys = workflow_keys if workflow_keys is not None else engine.registry.keys()
        self.name = name or engine.owner
        self._stop = asyncio.Event()
        self._active: set[asyncio.Task[None]] = set()

    def stop(self) -> None:
        self._stop.set()

    async def run(self) -> None:
        sem = asyncio.Semaphore(self.concurrency)
        log.info("worker %s started (concurrency=%d, workflows=%s)", self.name, self.concurrency, self.workflow_keys)
        stats_task = asyncio.create_task(self._sample_stats())
        try:
            while not self._stop.is_set():
                await sem.acquire()
                if self._stop.is_set():
                    sem.release()
                    break
                try:
                    lease = await self.engine.store.claim(self.name, self.engine.settings.lease_ttl, self.workflow_keys)
                except Exception as exc:
                    sem.release()
                    log.warning("claim failed: %s", exc)
                    await self._idle()
                    continue
                if lease is None:
                    sem.release()
                    await self._idle()
                    continue
                self.engine.metrics.claimed()
                task = asyncio.create_task(self._activate(lease, sem), name=f"activation:{lease.run_id}")
                self._active.add(task)
                task.add_done_callback(self._active.discard)
        finally:
            stats_task.cancel()
            await self._drain()

    async def _activate(self, lease: object, sem: asyncio.Semaphore) -> None:
        self.engine.metrics.active.inc()
        try:
            status = await self.engine.execute(lease)  # type: ignore[arg-type]
            log.info("run %s -> %s", lease.run_id, status)  # type: ignore[attr-defined]
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("activation of %s crashed", getattr(lease, "run_id", "?"))
        finally:
            self.engine.metrics.active.dec()
            sem.release()

    async def _idle(self) -> None:
        stop = asyncio.create_task(self._stop.wait())
        work = asyncio.create_task(self.engine.store.wait_for_work(self.poll_interval))
        await asyncio.wait({stop, work}, return_when=asyncio.FIRST_COMPLETED)
        for t in (stop, work):
            t.cancel()

    async def _drain(self, timeout: float = 20.0) -> None:
        """Graceful shutdown: let activations finish briefly, then cancel (they release their leases)."""
        if not self._active:
            return
        _done, pending = await asyncio.wait(set(self._active), timeout=timeout)
        for t in pending:
            t.cancel()
        with contextlib.suppress(Exception):
            await asyncio.gather(*pending, return_exceptions=True)

    async def _sample_stats(self) -> None:
        while True:
            with contextlib.suppress(Exception):
                self.engine.metrics.set_queue(await self.engine.store.queue_stats())
            await asyncio.sleep(15)

    def install_signal_handlers(self) -> None:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, self.stop)
