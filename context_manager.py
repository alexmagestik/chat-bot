"""Хранение истории диалога в памяти процесса."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Literal, TypedDict

# Ключ (chat_id, user_id) не смешивает контексты разных людей в групповых чатах.
ContextKey = tuple[int, int]


class ChatMessage(TypedDict):
    role: Literal["user", "assistant"]
    content: str


class ContextManager:
    """Хранит последние сообщения для каждого пользователя.

    История существует только в оперативной памяти и теряется при перезапуске.
    """

    def __init__(self, system_prompt: str, max_messages: int = 20) -> None:
        if max_messages < 2:
            raise ValueError("max_messages должен быть не меньше 2")

        self._system_prompt = system_prompt
        self._max_messages = max_messages
        self._histories: dict[ContextKey, list[ChatMessage]] = defaultdict(list)
        self._locks: dict[ContextKey, asyncio.Lock] = defaultdict(asyncio.Lock)

    @asynccontextmanager
    async def turn(self, key: ContextKey) -> AsyncIterator[None]:
        """Сериализует обработку сообщений одного пользователя.

        Блокировка удерживается и во время запроса к OpenAI, поэтому соседние
        сообщения не могут перемешать порядок реплик в истории.
        """
        async with self._locks[key]:
            yield

    def build_messages(self, key: ContextKey, user_text: str) -> list[dict[str, str]]:
        """Собирает системный промпт, историю и новое сообщение для API."""
        return [
            {"role": "system", "content": self._system_prompt},
            *self._histories[key],
            {"role": "user", "content": user_text},
        ]

    def add_exchange(
        self, key: ContextKey, user_text: str, assistant_text: str
    ) -> None:
        """Сохраняет успешный обмен репликами и обрезает старую историю."""
        history = self._histories[key]
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": assistant_text})
        self._trim(history)

    def clear(self, key: ContextKey) -> int:
        """Удаляет контекст пользователя и возвращает число удалённых сообщений."""
        removed = len(self._histories.get(key, ()))
        self._histories.pop(key, None)
        return removed

    def get_history(self, key: ContextKey) -> list[ChatMessage]:
        """Возвращает копию истории (полезно для отладки и тестов)."""
        return list(self._histories.get(key, ()))

    def count(self, key: ContextKey) -> int:
        return len(self._histories.get(key, ()))

    def _trim(self, history: list[ChatMessage]) -> None:
        if len(history) <= self._max_messages:
            return

        del history[: len(history) - self._max_messages]

        # История должна начинаться с сообщения пользователя, иначе после
        # обрезки может остаться ответ ассистента без вопроса.
        while history and history[0]["role"] != "user":
            history.pop(0)
