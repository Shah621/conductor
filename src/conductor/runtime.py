"""Dependency container handed to workflows through `ctx.services` (not persisted, rebuilt per process)."""

from __future__ import annotations

import importlib
import logging
from typing import TYPE_CHECKING, Any

from conductor.llm.pricing import PriceTable
from conductor.llm.types import ModelProvider

if TYPE_CHECKING:
    from conductor.mcp.client import MCPManager
    from conductor.sandbox.base import Sandbox
    from conductor.settings import Settings

log = logging.getLogger(__name__)


class Services:
    def __init__(
        self,
        *,
        provider: ModelProvider | None = None,
        providers: dict[str, ModelProvider] | None = None,
        pricing: PriceTable | None = None,
        sandbox: Sandbox | None = None,
        mcp: MCPManager | None = None,
        resources: dict[str, Any] | None = None,
        default_model: str = "claude-opus-5-5",
    ) -> None:
        self.pricing = pricing or PriceTable()
        if provider is None:
            from conductor.llm.scripted import ScriptedProvider

            provider = ScriptedProvider(pricing=self.pricing)
        self.provider = provider
        self.providers = dict(providers or {})
        self.sandbox = sandbox
        self.mcp = mcp
        self.resources: dict[str, Any] = dict(resources or {})
        self.default_model = default_model

    def model_provider(self, model: str) -> ModelProvider:
        return self.providers.get(model, self.provider)

    def get(self, name: str) -> Any:
        if name not in self.resources:
            raise KeyError(f"service resource {name!r} is not configured")
        return self.resources[name]

    async def aclose(self) -> None:
        if self.mcp is not None:
            await self.mcp.aclose()
        for resource in self.resources.values():
            closer = getattr(resource, "aclose", None)
            if closer is not None:
                await closer()

    @classmethod
    def from_settings(cls, settings: Settings) -> Services:
        pricing = PriceTable.load(settings.pricing_file)
        kind = settings.resolved_provider()
        provider: ModelProvider
        if kind == "anthropic":
            from conductor.llm.anthropic_provider import AnthropicProvider

            provider = AnthropicProvider(
                pricing=pricing, base_url=settings.anthropic_base_url, fallbacks_enabled=settings.refusal_fallback
            )
        elif kind == "mock":
            from conductor.llm.anthropic_provider import AnthropicProvider

            provider = AnthropicProvider(
                pricing=pricing,
                base_url=settings.anthropic_base_url or "http://127.0.0.1:9000",
                api_key="mock-key",
                fallbacks_enabled=settings.refusal_fallback,
                agent_header=True,
            )
        else:
            from conductor.llm.scripted import ScriptedProvider

            scripted = ScriptedProvider(pricing=pricing)
            for policy_name, policy in collect_scripted_policies(settings.workflow_module_list).items():
                scripted.register(policy_name, policy)
            provider = scripted
            log.warning("no Claude credentials found: using the offline scripted model (CONDUCTOR_LLM_PROVIDER)")

        from conductor.sandbox import make_sandbox

        sandbox = make_sandbox(settings)
        mcp = None
        if settings.mcp_config:
            from conductor.mcp.client import MCPManager

            mcp = MCPManager.from_file(settings.mcp_config)
        return cls(provider=provider, pricing=pricing, sandbox=sandbox, mcp=mcp, default_model=settings.default_model)


def collect_scripted_policies(modules: list[str]) -> dict[str, Any]:
    """Each workflow module may define `scripted_policies()` for offline runs of its agents."""
    from conductor.evals.graders import offline_judge

    out: dict[str, Any] = {"eval_judge": offline_judge}
    for name in modules:
        mod = importlib.import_module(name)
        fn = getattr(mod, "scripted_policies", None)
        if fn is not None:
            out.update(fn())
    return out
