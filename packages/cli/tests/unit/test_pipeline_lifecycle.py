from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from unittest.mock import MagicMock, patch

from ai_prophet.trade.agent.pipeline import AgentPipeline
from ai_prophet.trade.agent.stages import StageResult
from ai_prophet.trade.search.client import SearchClient


def test_agent_pipeline_close_closes_search_client():
    llm_client = MagicMock()
    api_client = MagicMock()
    search_client = MagicMock()

    pipeline = AgentPipeline(
        llm_client=llm_client,
        event_store=None,
        api_client=api_client,
        config={"search_client": search_client},
    )

    pipeline.close()

    api_client.close.assert_called_once()
    llm_client.close.assert_called_once()
    search_client.close.assert_called_once()


def test_search_client_close_is_idempotent():
    client = SearchClient(api_key="test-key")
    client.close()
    client.close()

    assert client._loop is None


def test_pipeline_aborts_stages_when_deadline_passed():
    """Pipeline must not start a new stage when < 30 s remain before deadline.

    Without this guard a slow LLM chain can generate intents after the
    submission window closes and have them silently rejected server-side.
    """
    llm_client = MagicMock()
    api_client = MagicMock()

    pipeline = AgentPipeline(
        llm_client=llm_client,
        event_store=None,
        api_client=api_client,
    )

    # Make the first stage (review) return a valid result so the loop
    # proceeds to check the deadline before the second stage.
    first_stage_result = StageResult(
        stage_name="review",
        success=True,
        data={"review": []},
    )

    tick_ctx = MagicMock()
    tick_ctx.candidates = [MagicMock()]  # non-empty so pipeline doesn't short-circuit
    tick_ctx.tick_ts = datetime(2026, 1, 20, 6, 0, 0, tzinfo=UTC)
    tick_ctx.positions = []
    tick_ctx.cash = Decimal("10000")
    # Deadline 10 s in the past — well past the 30 s guard
    # Deadline already 10 s in the past — guard fires before any stage runs.
    tick_ctx.submission_deadline = datetime.now(UTC) - timedelta(seconds=10)

    call_count = 0

    def fake_execute(tc, prev):
        nonlocal call_count
        call_count += 1
        return first_stage_result

    for stage in pipeline.stages:
        stage.execute = fake_execute

    result = pipeline.execute(tick_ctx, run_id="test")

    # No stage should run — guard detects stale deadline before the first stage.
    assert call_count == 0, (
        f"Expected 0 stages to run when deadline already passed, got {call_count}"
    )
    assert result.intents == []


def test_pipeline_runs_normally_when_deadline_is_far():
    """Pipeline must NOT abort when plenty of time remains."""
    llm_client = MagicMock()
    api_client = MagicMock()

    pipeline = AgentPipeline(
        llm_client=llm_client,
        event_store=None,
        api_client=api_client,
    )

    tick_ctx = MagicMock()
    tick_ctx.candidates = [MagicMock()]
    tick_ctx.tick_ts = datetime(2026, 1, 20, 6, 0, 0, tzinfo=UTC)
    tick_ctx.positions = []
    tick_ctx.cash = Decimal("10000")
    # Deadline 10 minutes away — well within the 30 s guard
    tick_ctx.submission_deadline = datetime.now(UTC) + timedelta(minutes=10)

    call_count = 0

    def fake_execute(tc, prev):
        nonlocal call_count
        call_count += 1
        return StageResult(stage_name="stage", success=True, data={"review": [], "summaries": {}, "forecasts": {}, "intents": [], "decisions": {}})

    for stage in pipeline.stages:
        stage.execute = fake_execute

    pipeline.execute(tick_ctx, run_id="test")

    # All 4 stages should run
    assert call_count == 4
