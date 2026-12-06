"""Share endpoint checks, model settings, and error redaction across entry points."""

from urllib.parse import urlparse

from kdb_tools import config


def allowed_endpoint(cfg) -> bool:
    url = urlparse(cfg.base_url)
    if url.hostname == "openrouter.ai":
        return cfg.base_url.rstrip("/") == "https://openrouter.ai/api/v1" and cfg.model.endswith(":free")
    return url.scheme in {"http", "https"} and url.hostname in {"localhost", "127.0.0.1", "::1"}


def safe_text(value, key: str) -> str:
    message = str(value)
    if key and key != "local":
        message = message.replace(key, "[key hidden]")
    return message[:1600]


def preview_settings(cfg) -> dict:
    settings = {**config.settings_from(cfg), "temperature": 0, "max_tokens": 4096, "max_retries": 0}
    if (cfg.base_url.rstrip("/") == "https://openrouter.ai/api/v1"
            and cfg.model == "nvidia/nemotron-3.5-super-vl:free"):
        # Reasoning shares the completion budget. Preserve the settings used by
        # the working OpenRouter pilot for this particular model.
        settings.pop("openai_reasoning_effort", None)
        settings["extra_body"] = {"reasoning": {"enabled": False}}
    return settings
