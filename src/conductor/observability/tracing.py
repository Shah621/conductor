"""OpenTelemetry tracing with GenAI semantic-convention attributes.

Without `CONDUCTOR_OTEL_ENDPOINT` the global no-op tracer is used, so spans cost almost nothing.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator
from typing import Any

from opentelemetry import trace

log = logging.getLogger(__name__)
_tracer = trace.get_tracer("conductor")


def setup_tracing(service_name: str, endpoint: str | None) -> None:
    if not endpoint:
        return
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    provider = TracerProvider(resource=Resource.create({"service.name": service_name}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=endpoint.rstrip("/") + "/v1/traces")))
    trace.set_tracer_provider(provider)
    global _tracer
    _tracer = trace.get_tracer("conductor")
    log.info("tracing to %s", endpoint)


@contextlib.contextmanager
def span(name: str, attributes: dict[str, Any] | None = None) -> Iterator[trace.Span]:
    attrs = {k: v for k, v in (attributes or {}).items() if v is not None}
    with _tracer.start_as_current_span(name, attributes=attrs) as s:
        yield s
