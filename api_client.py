"""Асинхронный клиент OpenAI с логированием запросов и ошибок."""

from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from typing import Any

from openai import (
    APIConnectionError,
    APIError,
    APITimeoutError,
    AsyncOpenAI,
    AuthenticationError,
    BadRequestError,
    RateLimitError,
)

from config import Settings

logger = logging.getLogger(__name__)


class OpenAIRequestError(RuntimeError):
    """Ошибка запроса к OpenAI с безопасным текстом для пользователя."""


class OpenAIClient:
    def __init__(self, settings: Settings) -> None:
        kwargs: dict[str, Any] = {
            "api_key": settings.openai_api_key,
            "timeout": settings.openai_timeout,
            "max_retries": settings.openai_max_retries,
        }
        if settings.openai_base_url:
            kwargs["base_url"] = settings.openai_base_url

        self._client = AsyncOpenAI(**kwargs)
        self._model = settings.openai_model
        self._temperature = settings.temperature
        self._max_completion_tokens = settings.max_completion_tokens
        self._timeout = settings.openai_timeout

    async def complete(self, messages: Sequence[dict[str, str]]) -> str:
        """Отправляет историю в OpenAI и возвращает текст ответа."""
        logger.info(
            "Параметры запроса OpenAI: model=%s, messages=%d, temperature=%.2f, "
            "max_completion_tokens=%d, timeout=%.1fs",
            self._model,
            len(messages),
            self._temperature,
            self._max_completion_tokens,
            self._timeout,
        )
        logger.debug(
            "Сообщения запроса OpenAI: %s",
            json.dumps(list(messages), ensure_ascii=False),
        )

        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=list(messages),  # type: ignore[arg-type]
                temperature=self._temperature,
                max_completion_tokens=self._max_completion_tokens,
            )
        except APITimeoutError as exc:
            logger.exception("Таймаут запроса к OpenAI")
            raise OpenAIRequestError(
                "OpenAI не ответил вовремя. Попробуйте ещё раз."
            ) from exc
        except RateLimitError as exc:
            logger.exception("OpenAI вернул ошибку лимита запросов")
            raise OpenAIRequestError(
                "Слишком много запросов к OpenAI. Подождите немного и повторите."
            ) from exc
        except AuthenticationError as exc:
            logger.exception("Ошибка авторизации в OpenAI. Проверьте OPENAI_API_KEY")
            raise OpenAIRequestError(
                "Ошибка авторизации OpenAI. Проверьте ключ в настройках бота."
            ) from exc
        except BadRequestError as exc:
            logger.exception("OpenAI отклонил некорректный запрос")
            raise OpenAIRequestError(
                "OpenAI отклонил запрос. Попробуйте переформулировать сообщение."
            ) from exc
        except APIConnectionError as exc:
            logger.exception("Не удалось подключиться к OpenAI")
            raise OpenAIRequestError(
                "Не удалось подключиться к OpenAI. Попробуйте позже."
            ) from exc
        except APIError as exc:
            logger.exception("Ошибка OpenAI API")
            raise OpenAIRequestError(
                "Сервис OpenAI временно недоступен. Попробуйте позже."
            ) from exc
        except Exception as exc:
            logger.exception("Неожиданная ошибка при запросе к OpenAI")
            raise OpenAIRequestError(
                "Внутренняя ошибка при обращении к OpenAI."
            ) from exc

        if not response.choices:
            logger.error("OpenAI вернул ответ без вариантов: id=%s", response.id)
            raise OpenAIRequestError("OpenAI вернул пустой ответ. Попробуйте ещё раз.")

        choice = response.choices[0]
        content = choice.message.content
        if not isinstance(content, str) or not content.strip():
            logger.error(
                "OpenAI вернул пустой текст: id=%s, finish_reason=%s, refusal=%s",
                response.id,
                choice.finish_reason,
                choice.message.refusal,
            )
            raise OpenAIRequestError("OpenAI вернул пустой ответ. Попробуйте ещё раз.")

        usage = response.usage
        logger.info(
            "Ответ OpenAI получен: model=%s, finish_reason=%s, "
            "prompt_tokens=%s, completion_tokens=%s, total_tokens=%s",
            response.model,
            choice.finish_reason,
            getattr(usage, "prompt_tokens", None),
            getattr(usage, "completion_tokens", None),
            getattr(usage, "total_tokens", None),
        )
        return content.strip()

    async def close(self) -> None:
        await self._client.close()
