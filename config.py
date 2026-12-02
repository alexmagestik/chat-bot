"""Загрузка и валидация настроек приложения."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
ENV_FILE = BASE_DIR / ".env"

load_dotenv(ENV_FILE)

DEFAULT_SYSTEM_PROMPT = (
    "Ты полезный и дружелюбный ассистент. "
    "Отвечай на русском языке, если пользователь не попросил использовать другой. "
    "Будь кратким и отвечай по существу."
)


class ConfigError(RuntimeError):
    """Настройки отсутствуют или содержат некорректное значение."""


@dataclass(frozen=True, slots=True)
class Settings:
    bot_token: str
    openai_api_key: str
    openai_model: str
    openai_base_url: str | None
    openai_timeout: float
    openai_max_retries: int
    max_completion_tokens: int
    temperature: float
    system_prompt: str
    context_max_messages: int
    log_level: str


def _required(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ConfigError(
            f"Не задана переменная {name}. Добавьте её в файл {ENV_FILE.name}."
        )
    return value


def _optional(name: str) -> str | None:
    value = os.getenv(name, "").strip()
    return value or None


def _int(name: str, default: int, *, minimum: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ConfigError(
            f"{name} должна быть целым числом, получено: {raw!r}"
        ) from exc
    if value < minimum:
        raise ConfigError(f"{name} должна быть не меньше {minimum}.")
    return value


def _float(
    name: str,
    default: float,
    *,
    minimum: float,
    maximum: float | None = None,
) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} должна быть числом, получено: {raw!r}") from exc
    if value < minimum:
        raise ConfigError(f"{name} должна быть не меньше {minimum}.")
    if maximum is not None and value > maximum:
        raise ConfigError(f"{name} должна быть не больше {maximum}.")
    return value


def load_settings() -> Settings:
    """Читает настройки из окружения и .env, проверяя их корректность."""
    log_level = os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO"
    allowed_levels = {"CRITICAL", "ERROR", "WARNING", "INFO", "DEBUG"}
    if log_level not in allowed_levels:
        raise ConfigError(
            f"LOG_LEVEL должна быть одной из: {', '.join(sorted(allowed_levels))}."
        )

    return Settings(
        bot_token=_required("BOT_TOKEN"),
        openai_api_key=_required("OPENAI_API_KEY"),
        openai_model=os.getenv("OPENAI_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
        openai_base_url=_optional("OPENAI_BASE_URL"),
        openai_timeout=_float("OPENAI_TIMEOUT", 60.0, minimum=1.0, maximum=300.0),
        openai_max_retries=_int("OPENAI_MAX_RETRIES", 2, minimum=0),
        max_completion_tokens=_int("MAX_COMPLETION_TOKENS", 1000, minimum=1),
        temperature=_float("OPENAI_TEMPERATURE", 0.7, minimum=0.0, maximum=2.0),
        system_prompt=os.getenv("SYSTEM_PROMPT", DEFAULT_SYSTEM_PROMPT).strip()
        or DEFAULT_SYSTEM_PROMPT,
        context_max_messages=_int("CONTEXT_MAX_MESSAGES", 20, minimum=2),
        log_level=log_level,
    )
