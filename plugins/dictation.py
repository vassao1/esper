"""Plugin global: digitação/transcrição por voz onde o cursor estiver."""

from __future__ import annotations

import time
from typing import Optional

import win32api
import win32clipboard
import win32con

from plugins.base import BasePlugin, CommandContext

_START_TRIGGERS = (
    "digite",
    "digita",
    "digitar",
    "transcreva",
    "transcreve",
    "transcrever",
    "escreva",
    "escreve",
)

_STOP_PHRASES = (
    "para de digitar",
    "parar de digitar",
    "para transcricao",
    "parar transcricao",
    "encerra transcricao",
    "encerrar transcricao",
    "encerra ditado",
    "encerrar ditado",
    "fim ditado",
    "sair ditado",
    "desativa ditado",
    "desativar ditado",
)

_SEND_PHRASES = (
    "enviar transcricao",
    "envia transcricao",
    "enviar mensagem",
    "envia mensagem",
    "enviar texto",
    "envia texto",
    "enviar ditado",
    "envia ditado",
    "mandar mensagem",
    "manda mensagem",
    "enviar tudo",
    "pode enviar",
)


def _read_clipboard_text() -> Optional[str]:
    for _ in range(5):
        try:
            win32clipboard.OpenClipboard()
            try:
                if win32clipboard.IsClipboardFormatAvailable(win32con.CF_UNICODETEXT):
                    return win32clipboard.GetClipboardData(win32con.CF_UNICODETEXT)
                return None
            finally:
                win32clipboard.CloseClipboard()
        except Exception:
            time.sleep(0.02)
    return None


def _write_clipboard_text(text: str) -> None:
    for _ in range(5):
        try:
            win32clipboard.OpenClipboard()
            try:
                win32clipboard.EmptyClipboard()
                win32clipboard.SetClipboardData(win32con.CF_UNICODETEXT, text)
                return
            finally:
                win32clipboard.CloseClipboard()
        except Exception:
            time.sleep(0.02)


def _type_text_via_paste(text: str) -> None:
    """Insere texto com acentos/pontuação intactos via Ctrl+V e restaura o clipboard."""
    previous_text = _read_clipboard_text()
    _write_clipboard_text(text)

    win32api.keybd_event(win32con.VK_CONTROL, 0, 0, 0)
    win32api.keybd_event(ord("V"), 0, 0, 0)
    time.sleep(0.02)
    win32api.keybd_event(ord("V"), 0, win32con.KEYEVENTF_KEYUP, 0)
    win32api.keybd_event(win32con.VK_CONTROL, 0, win32con.KEYEVENTF_KEYUP, 0)

    # Pequena espera para o app destino ler o clipboard antes de restaurar
    time.sleep(0.08)
    if previous_text is not None:
        _write_clipboard_text(previous_text)


def _press_enter() -> None:
    win32api.keybd_event(win32con.VK_RETURN, 0, 0, 0)
    time.sleep(0.02)
    win32api.keybd_event(win32con.VK_RETURN, 0, win32con.KEYEVENTF_KEYUP, 0)


class DictationPlugin(BasePlugin):
    target_processes = []  # Global
    requires_prefix = True
    vocabulary_hints = [
        "digite",
        "transcreva",
        "parar de digitar",
        "encerrar transcrição",
        "enviar transcrição",
    ]

    def __init__(self) -> None:
        self._continuous = False

    def _is_stop_command(self, clean_text: str) -> bool:
        return self.match_phrases(clean_text, _STOP_PHRASES) >= 0.8

    def _is_send_command(self, clean_text: str) -> bool:
        return self.match_phrases(clean_text, _SEND_PHRASES) >= 0.8

    def _match_start_trigger(self, first_word: str) -> float:
        if first_word in _START_TRIGGERS:
            return 1.0
        return self.match_phrases(first_word, _START_TRIGGERS)

    def can_handle(self, ctx: CommandContext) -> float:
        if not ctx.clean_text:
            return 0.0

        # Em modo contínuo, captura tudo que for falado até o comando de parada ou envio
        if self._continuous:
            if self._is_send_command(ctx.clean_text) or self._is_stop_command(ctx.clean_text):
                return 1.0
            return 0.92

        # Fora do modo contínuo, exige prefixo + gatilho ("esper digite ..." ou "esper transcreva")
        if not ctx.has_prefix:
            return 0.0

        first_word = ctx.clean_text.split(maxsplit=1)[0]
        return self._match_start_trigger(first_word)

    def execute(self, ctx: CommandContext) -> Optional[str]:
        # Modo contínuo ativo
        if self._continuous:
            if self._is_send_command(ctx.clean_text):
                self._continuous = False
                self.requires_prefix = True
                _press_enter()
                return "Transcrição enviada e encerrada."

            if self._is_stop_command(ctx.clean_text):
                self._continuous = False
                self.requires_prefix = True
                return "Modo transcrição encerrado."

            text = ctx.raw_text.strip()
            if not text:
                return None
            _type_text_via_paste(text + " ")
            preview = text[:55] + ("..." if len(text) > 55 else "")
            return f'Digitado: "{preview}"'

        # Fora do modo contínuo: verifica se veio texto junto ou só o gatilho
        parts = ctx.raw_text.split(maxsplit=1)
        if len(parts) < 2 or not parts[1].strip():
            self._continuous = True
            self.requires_prefix = False
            return "Modo transcrição ativado. Diga 'parar de digitar' para sair."

        text = parts[1].strip().lstrip(":,- ").strip()
        if not text:
            self._continuous = True
            self.requires_prefix = False
            return "Modo transcrição ativado. Diga 'parar de digitar' para sair."

        _type_text_via_paste(text)
        preview = text[:55] + ("..." if len(text) > 55 else "")
        return f'Digitado: "{preview}"'
