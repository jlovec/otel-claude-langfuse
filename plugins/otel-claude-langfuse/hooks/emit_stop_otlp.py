#!/usr/bin/env python3
"""Emit a Langfuse-compatible OTLP span from Claude Code Stop hook input.

The hook is intentionally fail-open: telemetry failures must never block Claude Code.
It reads Claude's transcript JSONL, extracts the latest real user prompt, latest
assistant text, aggregate assistant token usage, and sends one root GENERATION span
to the local OpenTelemetry Collector.
"""

from __future__ import annotations

import json
import os
import pathlib
import sys
import time
import traceback
from typing import Any

DEFAULT_ENDPOINT = "http://127.0.0.1:4318/v1/traces"
DEFAULT_ENVIRONMENT = "local-langfuse-test"
DEFAULT_TRACE_NAME = "claude.plugin.transcript"
DEFAULT_SERVICE_NAME = "claude-code-plugin"
DEFAULT_TOOL_NAME = "claude-code-plugin"
DEFAULT_LOG_PATH = "/tmp/otel-claude-langfuse-hook.log"
DEFAULT_TRANSCRIPT_WAIT_SECONDS = 4


def log_failure(message: str, exc: BaseException | None = None) -> None:
    """Best-effort file logging; never raises."""
    log_path = os.environ.get("LANGFUSE_OTEL_HOOK_LOG", DEFAULT_LOG_PATH)
    try:
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {message}\n")
            if exc is not None:
                fh.write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    except Exception:
        pass


def read_hook_input() -> dict[str, Any]:
    try:
        raw = sys.stdin.read()
        return json.loads(raw) if raw.strip() else {}
    except Exception as exc:
        log_failure("failed to parse hook stdin", exc)
        return {}


def stringify_content(content: Any, *, text_only: bool) -> str:
    """Convert Claude transcript message content into concise text."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                item_type = item.get("type")
                if item_type == "text" and isinstance(item.get("text"), str):
                    parts.append(item["text"])
                elif not text_only:
                    # Preserve useful structure without dumping very large tool payloads.
                    compact = {
                        key: value
                        for key, value in item.items()
                        if key in {"type", "name", "id", "tool_use_id"}
                    }
                    if compact:
                        parts.append(json.dumps(compact, ensure_ascii=False))
            elif not text_only:
                parts.append(str(item))
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        if text_only and isinstance(content.get("text"), str):
            return content["text"]
        return json.dumps(content, ensure_ascii=False)
    return str(content)


def numeric(value: Any) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    try:
        return int(value)
    except Exception:
        return 0


def extract_transcript(transcript_path: str | None) -> dict[str, Any]:
    def parse_once(path: pathlib.Path) -> dict[str, Any]:
        result: dict[str, Any] = {
            "latest_user": "",
            "latest_assistant": "",
            "model": "",
            "version": "",
            "cwd": "",
            "message_counts": {},
            "usage": {},
        }
        counts: dict[str, int] = {}
        usage_sum: dict[str, int] = {}
        seen_assistant_usage_ids: set[str] = set()

        try:
            with path.open("r", encoding="utf-8", errors="replace") as fh:
                for line_number, line in enumerate(fh, 1):
                    if not line.strip():
                        continue
                    try:
                        entry = json.loads(line)
                    except Exception:
                        continue

                    entry_type = str(entry.get("type") or "")
                    counts[entry_type] = counts.get(entry_type, 0) + 1
                    if not result["version"] and entry.get("version"):
                        result["version"] = str(entry.get("version"))
                    if not result["cwd"] and entry.get("cwd"):
                        result["cwd"] = str(entry.get("cwd"))

                    message = entry.get("message")
                    if not isinstance(message, dict):
                        continue

                    role = message.get("role")
                    content = message.get("content")

                    # Tool results are also represented as user-side transcript entries.
                    # Keep input focused on real submitted prompts.
                    is_tool_result = "toolUseResult" in entry or "sourceToolAssistantUUID" in entry
                    if entry_type == "user" and role == "user" and not is_tool_result:
                        text = stringify_content(content, text_only=True).strip()
                        if text:
                            result["latest_user"] = text

                    if entry_type == "assistant" and role == "assistant":
                        text = stringify_content(content, text_only=True).strip()
                        if text:
                            result["latest_assistant"] = text
                        if message.get("model"):
                            result["model"] = str(message.get("model"))

                        # Claude can append the same assistant response twice: first with
                        # usage/model metadata and empty text, then again with final text.
                        # Count usage once per assistant message id while still allowing the
                        # later duplicate to provide latest_assistant output text.
                        usage_identity = str(message.get("id") or entry.get("uuid") or f"line:{line_number}")
                        if usage_identity in seen_assistant_usage_ids:
                            continue
                        seen_assistant_usage_ids.add(usage_identity)

                        usage = message.get("usage")
                        if isinstance(usage, dict):
                            for key, value in usage.items():
                                if isinstance(value, (int, float)) and not isinstance(value, bool):
                                    usage_sum[key] = usage_sum.get(key, 0) + numeric(value)
                            cache_creation = usage.get("cache_creation")
                            if isinstance(cache_creation, dict):
                                for key, value in cache_creation.items():
                                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                                        usage_sum[f"cache_creation.{key}"] = (
                                            usage_sum.get(f"cache_creation.{key}", 0) + numeric(value)
                                        )
        except Exception as exc:
            log_failure(f"failed to read transcript {transcript_path}", exc)

        input_tokens = usage_sum.get("input_tokens", 0)
        output_tokens = usage_sum.get("output_tokens", 0)
        cache_creation_tokens = usage_sum.get("cache_creation_input_tokens", 0)
        cache_read_tokens = usage_sum.get("cache_read_input_tokens", 0)

        langfuse_usage: dict[str, int] = {}
        if input_tokens:
            langfuse_usage["input"] = input_tokens
        if output_tokens:
            langfuse_usage["output"] = output_tokens
        if input_tokens or output_tokens:
            langfuse_usage["total"] = input_tokens + output_tokens
        if cache_creation_tokens:
            langfuse_usage["input_cache_creation"] = cache_creation_tokens
        if cache_read_tokens:
            langfuse_usage["input_cached_tokens"] = cache_read_tokens
        if usage_sum.get("cache_creation.ephemeral_5m_input_tokens"):
            langfuse_usage["input_cache_creation_5m"] = usage_sum[
                "cache_creation.ephemeral_5m_input_tokens"
            ]
        if usage_sum.get("cache_creation.ephemeral_1h_input_tokens"):
            langfuse_usage["input_cache_creation_1h"] = usage_sum[
                "cache_creation.ephemeral_1h_input_tokens"
            ]

        result["message_counts"] = counts
        result["usage"] = langfuse_usage
        return result

    empty_result: dict[str, Any] = {
        "latest_user": "",
        "latest_assistant": "",
        "model": "",
        "version": "",
        "cwd": "",
        "message_counts": {},
        "usage": {},
    }
    if not transcript_path:
        return empty_result

    path = pathlib.Path(transcript_path)
    if not path.is_file():
        return empty_result

    wait_seconds = numeric(
        os.environ.get(
            "LANGFUSE_OTEL_TRANSCRIPT_WAIT_SECONDS",
            str(DEFAULT_TRANSCRIPT_WAIT_SECONDS),
        )
    )
    deadline = time.time() + max(wait_seconds, 0)
    while True:
        result = parse_once(path)
        if result.get("latest_assistant") or time.time() >= deadline:
            return result
        time.sleep(0.25)


def truncate(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    return value[: max_chars - 80] + f"\n...[truncated {len(value) - max_chars + 80} chars]"


def emit_otlp_span(hook_input: dict[str, Any], transcript: dict[str, Any]) -> None:
    from opentelemetry import trace
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.trace import SpanKind

    endpoint = os.environ.get("LANGFUSE_OTEL_COLLECTOR_ENDPOINT", DEFAULT_ENDPOINT)
    environment = os.environ.get("LANGFUSE_ENVIRONMENT", DEFAULT_ENVIRONMENT)
    trace_name = os.environ.get("LANGFUSE_OTEL_TRACE_NAME", DEFAULT_TRACE_NAME)
    service_name = os.environ.get("LANGFUSE_OTEL_SERVICE_NAME", DEFAULT_SERVICE_NAME)
    tool_name = os.environ.get("LANGFUSE_OTEL_TOOL", DEFAULT_TOOL_NAME)
    max_chars = numeric(os.environ.get("LANGFUSE_OTEL_MAX_CHARS", "20000")) or 20000

    raw_session_id = str(hook_input.get("session_id") or "unknown")
    langfuse_session_id = os.environ.get(
        "LANGFUSE_OTEL_SESSION_ID",
        f"claude-plugin-{raw_session_id}",
    )
    run_id = os.environ.get(
        "LANGFUSE_OTEL_RUN_ID",
        f"lf-otel-claude-plugin-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}",
    )
    service_version = os.environ.get("LANGFUSE_OTEL_SERVICE_VERSION") or str(
        transcript.get("version") or ""
    )

    input_text = truncate(str(transcript.get("latest_user") or ""), max_chars)
    output_text = truncate(str(transcript.get("latest_assistant") or ""), max_chars)
    usage = transcript.get("usage") if isinstance(transcript.get("usage"), dict) else {}
    model = str(transcript.get("model") or os.environ.get("ANTHROPIC_MODEL") or "")
    transcript_path = str(hook_input.get("transcript_path") or "")

    resource_attrs: dict[str, Any] = {
        "service.name": service_name,
        "telemetry.sdk.language": "python",
        "deployment.environment": environment,
        "langfuse.session.id": langfuse_session_id,
        "langfuse.trace.name": trace_name,
        "test.run_id": run_id,
        "test.tool": tool_name,
    }
    if service_version:
        resource_attrs["service.version"] = service_version

    provider = TracerProvider(resource=Resource.create(resource_attrs))
    exporter = OTLPSpanExporter(endpoint=endpoint, timeout=5)
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    tracer = trace.get_tracer("otel-claude-langfuse-plugin")

    span_attrs: dict[str, Any] = {
        "langfuse.trace.name": trace_name,
        "langfuse.session.id": langfuse_session_id,
        "session.id": langfuse_session_id,
        "langfuse.environment": environment,
        "langfuse.trace.input": input_text,
        "langfuse.trace.output": output_text,
        "langfuse.trace.metadata.run_id": run_id,
        "langfuse.trace.metadata.tool": tool_name,
        "langfuse.trace.metadata.service_name": service_name,
        "langfuse.trace.metadata.service_version": service_version,
        "langfuse.trace.metadata.otel_source": "claude-plugin-stop-hook",
        "langfuse.trace.metadata.claude_session_id": raw_session_id,
        "langfuse.trace.metadata.transcript_file": pathlib.Path(transcript_path).name,
        "langfuse.trace.metadata.cwd": str(transcript.get("cwd") or ""),
        "langfuse.trace.metadata.message_counts": json.dumps(
            transcript.get("message_counts") or {}, ensure_ascii=False
        ),
        "langfuse.observation.type": "generation",
        "langfuse.observation.input": input_text,
        "langfuse.observation.output": output_text,
        "langfuse.observation.usage_details": json.dumps(usage, ensure_ascii=False),
        "langfuse.observation.metadata.source": "claude_code_stop_hook_transcript",
        "input.value": input_text,
        "output.value": output_text,
        "gen_ai.operation.name": "chat",
    }
    if model:
        span_attrs["langfuse.observation.model.name"] = model
        span_attrs["gen_ai.request.model"] = model
        span_attrs["gen_ai.response.model"] = model
    if usage.get("input") is not None:
        span_attrs["gen_ai.usage.input_tokens"] = usage["input"]
    if usage.get("output") is not None:
        span_attrs["gen_ai.usage.output_tokens"] = usage["output"]
    if usage.get("total") is not None:
        span_attrs["gen_ai.usage.total_tokens"] = usage["total"]

    with tracer.start_as_current_span(
        "claude.plugin.transcript",
        kind=SpanKind.INTERNAL,
        attributes=span_attrs,
    ):
        pass

    provider.shutdown()


def main() -> int:
    hook_input = read_hook_input()
    try:
        transcript = extract_transcript(hook_input.get("transcript_path"))
        emit_otlp_span(hook_input, transcript)
    except Exception as exc:
        log_failure("failed to emit OTLP span", exc)

    # Claude Code hooks expect JSON on stdout. Empty object means allow/continue.
    print("{}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
