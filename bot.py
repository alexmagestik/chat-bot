"""Telegram-бот с диалогом и контекстом в оперативной памяти."""

from __future__ import annotations

import asyncio
import logging
import sys

from aiogram import Bot, Dispatcher, F, Router
from aiogram.client.default import DefaultBotProperties
from aiogram.enums import ChatAction
from aiogram.exceptions import TelegramAPIError
from aiogram.filters import Command, CommandStart
from aiogram.types import ErrorEvent, Message

from api_client import OpenAIClient, OpenAIRequestError
from config import ConfigError, Settings, load_settings
from context_manager import ContextKey, ContextManager

MAX_MESSAGE_LENGTH = 4000

logger = logging.getLogger(__name__)
router = Router(name="dialog")


def setup_logging(level: str) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )
    # Собственные INFO/DEBUG-логи не должны тонуть в шуме HTTP-клиентов.
    for noisy_logger in ("aiogram.event", "httpx", "httpcore", "openai"):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)


def _context_key(message: Message) -> ContextKey:
    user_id = message.from_user.id if message.from_user else message.chat.id
    return message.chat.id, user_id


def split_text(text: str, limit: int = MAX_MESSAGE_LENGTH) -> list[str]:
    """Делит длинный ответ на части, помещающиеся в сообщение Telegram."""
    text = text.strip()
    if not text:
        return ["Пустой ответ."]

    chunks: list[str] = []
    while len(text) > limit:
        split_at = text.rfind("\n", 0, limit)
        if split_at < limit // 2:
            split_at = text.rfind(" ", 0, limit)
        if split_at <= 0:
            split_at = limit

        chunk = text[:split_at].strip()
        if chunk:
            chunks.append(chunk)
        text = text[split_at:].strip()

    if text:
        chunks.append(text)
    return chunks


@router.message(CommandStart())
async def cmd_start(message: Message) -> None:
    logger.info(
        "Команда /start: chat_id=%s, user_id=%s",
        message.chat.id,
        message.from_user.id if message.from_user else None,
    )
    await message.answer(
        "Привет! Я чат-бот с памятью. Просто напишите сообщение — "
        "я запомню контекст диалога.\n\n"
        "/reset или /clear — очистить контекст.\n"
        "/help — помощь."
    )


@router.message(Command("help"))
async def cmd_help(message: Message) -> None:
    await message.answer(
        "Как пользоваться:\n"
        "• Отправьте обычное текстовое сообщение — бот ответит с учётом "
        "предыдущих реплик.\n"
        "• /reset или /clear — удалить историю текущего диалога.\n\n"
        "История хранится в памяти и сбрасывается при перезапуске бота."
    )


@router.message(Command("reset", "clear"))
async def cmd_reset(
    message: Message,
    context_manager: ContextManager,
) -> None:
    key = _context_key(message)
    async with context_manager.turn(key):
        removed = context_manager.clear(key)

    logger.info(
        "Контекст очищен: chat_id=%s, user_id=%s, removed_messages=%d",
        key[0],
        key[1],
        removed,
    )
    if removed:
        await message.answer(
            f"Контекст очищен (удалено сообщений: {removed}). "
            "Можем начать новый диалог."
        )
    else:
        await message.answer("Контекст уже пуст. Можете начать новый диалог.")


@router.message(F.text)
async def handle_dialog(
    message: Message,
    context_manager: ContextManager,
    api_client: OpenAIClient,
) -> None:
    text = (message.text or "").strip()
    if not text:
        await message.answer("Пришлите текстовое сообщение.")
        return

    key = _context_key(message)
    logger.info(
        "Новое сообщение: chat_id=%s, user_id=%s, chars=%d",
        key[0],
        key[1],
        len(text),
    )

    try:
        await message.bot.send_chat_action(
            chat_id=message.chat.id,
            action=ChatAction.TYPING,
        )
    except TelegramAPIError:
        logger.warning(
            "Не удалось отправить статус «печатает»: chat_id=%s",
            message.chat.id,
            exc_info=True,
        )

    try:
        async with context_manager.turn(key):
            messages = context_manager.build_messages(key, text)
            logger.debug(
                "Контекст запроса: chat_id=%s, user_id=%s, history_messages=%d",
                key[0],
                key[1],
                context_manager.count(key),
            )
            answer = await api_client.complete(messages)
            context_manager.add_exchange(key, text, answer)
    except OpenAIRequestError as exc:
        logger.warning(
            "Запрос к OpenAI не выполнен: chat_id=%s, user_id=%s, error=%s",
            key[0],
            key[1],
            exc,
        )
        await message.answer(f"⚠️ {exc}")
        return
    except Exception:
        logger.exception(
            "Неожиданная ошибка при обработке сообщения: chat_id=%s, user_id=%s",
            key[0],
            key[1],
        )
        await message.answer("⚠️ Внутренняя ошибка. Попробуйте позже.")
        return

    for chunk in split_text(answer):
        try:
            await message.answer(chunk)
        except TelegramAPIError:
            logger.exception(
                "Не удалось отправить ответ: chat_id=%s, user_id=%s",
                key[0],
                key[1],
            )
            return


@router.message()
async def handle_unsupported(message: Message) -> None:
    if message.chat.type == "private":
        await message.answer("Пока я понимаю только текстовые сообщения.")


@router.errors()
async def handle_unexpected_error(event: ErrorEvent) -> None:
    logger.error(
        "Необработанная ошибка: update_id=%s",
        event.update.update_id,
        exc_info=event.exception,
    )


async def main() -> None:
    settings: Settings = load_settings()
    setup_logging(settings.log_level)

    logger.info(
        "Запуск бота: model=%s, context_max_messages=%d",
        settings.openai_model,
        settings.context_max_messages,
    )

    context_manager = ContextManager(
        system_prompt=settings.system_prompt,
        max_messages=settings.context_max_messages,
    )
    api_client = OpenAIClient(settings)
    bot = Bot(
        token=settings.bot_token,
        default=DefaultBotProperties(link_preview_is_disabled=True),
    )
    dispatcher = Dispatcher()
    dispatcher.include_router(router)
    dispatcher["context_manager"] = context_manager
    dispatcher["api_client"] = api_client

    try:
        await bot.delete_webhook(drop_pending_updates=True)
        await dispatcher.start_polling(
            bot,
            close_bot_session=False,
            allowed_updates=dispatcher.resolve_used_update_types(),
        )
    finally:
        await api_client.close()
        await bot.session.close()
        logger.info("Бот остановлен")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except ConfigError as exc:
        print(f"Ошибка конфигурации: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    except KeyboardInterrupt:
        pass
