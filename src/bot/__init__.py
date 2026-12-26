"""Telegram signal bot and operational alerting package."""

from src.bot.ops import OpsAlerter, TelegramSenderProtocol
from src.bot.telegram_bot import (
    ACTION_PAPER,
    ACTION_REAL,
    ACTION_SKIP,
    MAX_CALLBACK_DATA_BYTES,
    BotRepositoryProtocol,
    TelegramSignalBot,
    build_signal_keyboard,
    format_signal_message,
    parse_callback_data,
)

__all__ = [
    "ACTION_PAPER",
    "ACTION_REAL",
    "ACTION_SKIP",
    "BotRepositoryProtocol",
    "MAX_CALLBACK_DATA_BYTES",
    "OpsAlerter",
    "TelegramSenderProtocol",
    "TelegramSignalBot",
    "build_signal_keyboard",
    "format_signal_message",
    "parse_callback_data",
]
