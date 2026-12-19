from __future__ import annotations

import importlib
from collections.abc import Iterable

from conductor.errors import WorkflowNotFoundError
from conductor.graph.workflow import Workflow


class WorkflowRegistry:
    """Workflows by name and version. Runs are pinned to the version they started on."""

    def __init__(self, workflows: Iterable[Workflow] = ()) -> None:
        self._by_key: dict[str, Workflow] = {}
        self._latest: dict[str, Workflow] = {}
        for wf in workflows:
            self.register(wf)

    def register(self, wf: Workflow) -> Workflow:
        self._by_key[wf.key] = wf
        self._latest[wf.name] = wf
        return wf

    def get(self, name: str, version: str | None = None) -> Workflow:
        wf = self._by_key.get(f"{name}@{version}") if version else self._latest.get(name)
        if wf is None:
            raise WorkflowNotFoundError(f"workflow {name!r}" + (f" version {version!r}" if version else ""))
        return wf

    def has(self, name: str, version: str) -> bool:
        return f"{name}@{version}" in self._by_key

    def keys(self) -> list[str]:
        return sorted(self._by_key)

    def latest(self) -> list[Workflow]:
        return [self._latest[n] for n in sorted(self._latest)]

    def load_modules(self, modules: Iterable[str]) -> WorkflowRegistry:
        """Import modules that define `workflows() -> list[Workflow]` and register their workflows."""
        for name in modules:
            name = name.strip()
            if not name:
                continue
            mod = importlib.import_module(name)
            factory = getattr(mod, "workflows", None)
            if factory is None:
                raise WorkflowNotFoundError(f"module {name!r} has no workflows() function")
            for wf in factory():
                self.register(wf)
        return self
