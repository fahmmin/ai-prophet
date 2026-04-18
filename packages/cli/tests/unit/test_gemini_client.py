"""Unit tests for GeminiClient — focused on security and API contract fixes."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from ai_prophet.trade.llm.gemini_client import GeminiClient
from ai_prophet.trade.llm.base import LLMMessage, LLMRequest, ToolSchema


def _make_client() -> GeminiClient:
    return GeminiClient(model="gemini-2.0-flash", api_key="test-api-key-secret")


def _fake_tool() -> ToolSchema:
    return ToolSchema(
        name="submit_test",
        description="Test tool",
        parameters={"type": "object", "properties": {"value": {"type": "number"}}, "required": ["value"]},
    )


def _ok_response(tool_args: dict | None = None) -> MagicMock:
    """Build a minimal fake httpx response with status 200."""
    mock_resp = MagicMock()
    mock_resp.status_code = 200
    parts = []
    if tool_args is not None:
        parts.append({"functionCall": {"name": "submit_test", "args": tool_args}})
    else:
        parts.append({"text": '{"p_yes": 0.6, "rationale": "test"}'})
    mock_resp.json.return_value = {
        "candidates": [{
            "content": {"parts": parts},
            "finishReason": "STOP",
        }],
        "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15},
    }
    return mock_resp


# ── BUG 10: API key must go in header, not URL query string ────────────────

def test_gemini_api_key_sent_as_header_not_query_param():
    """API key must be in x-goog-api-key header, never in the URL."""
    client = _make_client()
    req = LLMRequest(
        messages=[LLMMessage(role="user", content="hello")],
    )

    with patch.object(client.http_client, "post", return_value=_ok_response()) as mock_post:
        client.generate(req)

    call_kwargs = mock_post.call_args
    url_called = call_kwargs[0][0] if call_kwargs[0] else call_kwargs.kwargs.get("url", "")
    headers_sent = call_kwargs.kwargs.get("headers", {})

    # Key must NOT appear in the URL
    assert "test-api-key-secret" not in url_called, (
        "API key leaked into request URL — would appear in proxy logs and exception tracebacks"
    )
    # Key MUST appear in the header
    assert headers_sent.get("x-goog-api-key") == "test-api-key-secret"


# ── BUG 11: response_format must be merged into generationConfig ───────────

def test_gemini_response_format_applied_to_generation_config():
    """response_format fields must reach generationConfig in the request body."""
    client = _make_client()
    schema = {"type": "OBJECT", "properties": {"p_yes": {"type": "NUMBER"}}, "required": ["p_yes"]}
    req = LLMRequest(
        messages=[LLMMessage(role="user", content="forecast this")],
        response_format={
            "responseMimeType": "application/json",
            "responseSchema": schema,
        },
    )

    with patch.object(client.http_client, "post", return_value=_ok_response()) as mock_post:
        client.generate(req)

    body_sent = mock_post.call_args.kwargs["json"]
    gen_config = body_sent.get("generationConfig", {})

    assert gen_config.get("responseMimeType") == "application/json", (
        "responseMimeType not forwarded to generationConfig — model returns free text"
    )
    assert gen_config.get("responseSchema") == schema, (
        "responseSchema not forwarded to generationConfig — structured output constraint ignored"
    )


def test_gemini_no_response_format_does_not_crash():
    """Requests without response_format should work unchanged."""
    client = _make_client()
    req = LLMRequest(messages=[LLMMessage(role="user", content="hello")])

    with patch.object(client.http_client, "post", return_value=_ok_response()) as mock_post:
        resp = client.generate(req)

    assert resp is not None
    body_sent = mock_post.call_args.kwargs["json"]
    # generationConfig should not contain mime type keys
    assert "responseMimeType" not in body_sent.get("generationConfig", {})
