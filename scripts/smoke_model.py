"""A tiny model/tool test using synthetic data. No PDF content is sent.

The default help invocation does not call a model. Use --run deliberately.
Free OpenRouter models and localhost endpoints are accepted. This setup helper
does not enable paid calls; a paid key's strict credit limit must be configured
before using the project agent with a paid model.
"""
from __future__ import annotations
import argparse
import secrets
from pathlib import Path
from urllib.parse import urlparse

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("kdb.toml"))
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if not args.run:
        parser.print_help()
        return 0
    from kdb_tools import config
    from pydantic import BaseModel
    from pydantic_ai import Agent, UsageLimits
    cfg = config.load(args.config)
    host = urlparse(cfg.base_url).hostname
    if host == "openrouter.ai":
        if not cfg.model.endswith(":free"):
            raise SystemExit("This setup test accepts only a catalog model whose ID ends in :free.")
    elif host not in {"localhost", "127.0.0.1", "::1"}:
        raise SystemExit("Use your own localhost model server or an explicit OpenRouter :free model for this test.")

    class CheckAnswer(BaseModel):
        value: int
        marker: str

    marker = secrets.token_hex(6)
    calls = []
    agent = Agent(config.model_from(cfg), output_type=CheckAnswer,
                  model_settings=config.settings_from(cfg),
                  instructions="Call read_demo_record, then return its value and marker exactly.", retries=1)

    @agent.tool_plain
    def read_demo_record() -> dict:
        """Return the synthetic record required for this connectivity test."""
        calls.append(True)
        return {"value": 7, "marker": marker}

    result = agent.run_sync(
        "Read the demo record using the tool and return it.",
        usage_limits=UsageLimits(request_limit=4, tool_calls_limit=4, output_tokens_limit=2048),
        timeout=90,
    )
    if not calls or result.output.value != 7 or result.output.marker != marker:
        raise SystemExit("FAIL: the model did not complete the typed tool round trip correctly.")
    print("PASS: configured endpoint, tool invocation, and typed output.")
    print("Usage:", result.usage)
    print("This test uses synthetic data; it does not validate paper extraction.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

