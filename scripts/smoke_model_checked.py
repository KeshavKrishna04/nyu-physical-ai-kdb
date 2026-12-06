"""A bounded, two-stage model/tool smoke test for Pydantic AI 2.58.

Run from the project root:
    uv run python scripts/smoke_model_checked.py --run

Stage 1 offers only read_demo_record, with the required record_id="demo" input.
Stage 2 offers only submit_demo_result, which receives the returned fields.
Both stages use the configured model. No PDF is read and no kDB is modified.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from pydantic import BaseModel, ConfigDict
from pydantic_ai import Agent, ModelRetry, RunContext, ToolOutput, UsageLimits, capture_run_messages
from pydantic_ai.capabilities import PrepareOutputTools, PrepareTools
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior, UsageLimitExceeded
from pydantic_ai.messages import ModelResponse, ToolCallPart


class CheckAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    value: int
    marker: str


@dataclass
class DemoState:
    marker: str = field(default_factory=lambda: secrets.token_hex(12))
    calls: int = 0


async def read_stage(ctx: RunContext[DemoState], definitions):
    return definitions if ctx.deps.calls == 0 else []


async def submit_stage(ctx: RunContext[DemoState], definitions):
    return definitions if ctx.deps.calls > 0 else []


def make_agent(model, settings=None):
    agent = Agent(
        model,
        deps_type=DemoState,
        output_type=ToolOutput(
            CheckAnswer,
            name="submit_demo_result",
            description="Submit exactly the value and marker returned by read_demo_record.",
        ),
        capabilities=[PrepareTools(read_stage), PrepareOutputTools(submit_stage)],
        model_settings={**(settings or {}), "temperature": 0, "max_retries": 0},
        instructions=(
            'Complete two steps in order. First call read_demo_record with '
            '{"record_id":"demo"}. record_id is its only input parameter. '
            "The fields value and marker are returned by that tool; they are not inputs to it. "
            "After receiving its result, call "
            "submit_demo_result with exactly that result's integer value and string marker. "
            "Do not invent values, markers, or additional fields. If a tool call is rejected, "
            "correct its name or arguments according to the available tool schema."
        ),
        retries=1,
    )

    @agent.tool
    def read_demo_record(ctx: RunContext[DemoState], record_id: Literal["demo"]) -> dict:
        """Fetch a synthetic record by its identifier.

        The value and marker in the return value are DATA, not input parameters.
        Pass those returned fields to submit_demo_result on the next step.

        Args:
            record_id: The identifier of the record to fetch. Must be "demo".
        """
        ctx.deps.calls += 1
        return {"value": 7, "marker": ctx.deps.marker}

    @agent.output_validator
    def check_exact_result(ctx: RunContext[DemoState], answer: CheckAnswer) -> CheckAnswer:
        if not ctx.deps.calls:
            raise ModelRetry('First call read_demo_record with {"record_id":"demo"}.')
        if answer.value != 7 or answer.marker != ctx.deps.marker:
            raise ModelRetry("Copy the exact value and marker from the read_demo_record result.")
        return answer

    return agent


def allowed_endpoint(cfg) -> bool:
    url = urlparse(cfg.base_url)
    if url.hostname == "openrouter.ai":
        return (
            url.scheme == "https"
            and cfg.base_url.rstrip("/") == "https://openrouter.ai/api/v1"
            and cfg.model.endswith(":free")
        )
    return url.hostname in {"localhost", "127.0.0.1", "::1"}


def safe_text(value, key: str) -> str:
    text = str(value)
    if key and key != "local":
        text = text.replace(key, "[key hidden]")
    return text[:1200]


def show_tool_attempts(messages, key: str):
    for message in messages:
        if isinstance(message, ModelResponse):
            for part in message.parts:
                if isinstance(part, ToolCallPart):
                    args = part.args if isinstance(part.args, str) else json.dumps(part.args)
                    print("MODEL TOOL CALL:", safe_text(part.tool_name, key), safe_text(args, key))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("kdb.toml"))
    parser.add_argument("--run", action="store_true", help="Make a bounded live model call.")
    args = parser.parse_args(argv)
    if not args.run:
        parser.print_help()
        return 0

    from kdb_tools import config

    try:
        cfg = config.load(args.config)
    except (config.ConfigError, OSError, ValueError) as exc:
        print(f"CONFIG CHECK FAILED ({type(exc).__name__}). Run scripts/check_environment.py.")
        return 1
    if not allowed_endpoint(cfg):
        print("STOP: Use an explicit OpenRouter :free model over HTTPS, or a localhost endpoint.")
        return 1
    if urlparse(cfg.base_url).hostname == "openrouter.ai" and cfg.api_key == "local":
        print("STOP: Set api_key_env to OPENROUTER_API_KEY in kdb.toml and load your key.")
        return 1

    print("Model:", cfg.model, flush=True)
    print("Smoke test version: 2 (explicit record_id).", flush=True)
    print('Two stages: read_demo_record({"record_id":"demo"}), then submit_demo_result(returned fields).', flush=True)
    state = DemoState()
    agent = make_agent(config.model_from(cfg), config.settings_from(cfg))
    with capture_run_messages() as messages:
        try:
            result = agent.run_sync(
                "Fetch the demo record, then submit exactly what the tool returned.",
                deps=state,
                usage_limits=UsageLimits(request_limit=4, tool_calls_limit=4, output_tokens_limit=2048),
                timeout=90,
            )
        except ModelHTTPError as exc:
            print(f"HTTP {exc.status_code}: {safe_text(exc.body, cfg.api_key)}")
            return 2
        except (UnexpectedModelBehavior, UsageLimitExceeded, TimeoutError) as exc:
            print(f"FAIL ({type(exc).__name__}): {safe_text(exc, cfg.api_key)}")
            if exc.__cause__:
                print("DETAIL:", safe_text(exc.__cause__, cfg.api_key))
            print("Successful read-tool executions:", state.calls)
            show_tool_attempts(messages, cfg.api_key)
            return 1

    if not state.calls or result.output.value != 7 or result.output.marker != state.marker:
        print("FAIL: the returned data did not match a real read-tool execution.")
        return 1
    print("PASS: configured endpoint, tool invocation, and typed output.")
    print("Successful read-tool executions:", state.calls)
    print("Usage:", result.usage)
    print("Synthetic-data test only; paper extraction and ingestion are not tested.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
