"""Plugin global: captura rápida de notas faladas ou do texto selecionado em inbox.md."""

from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import win32api
import win32clipboard
import win32con

from plugins.base import BasePlugin, CommandContext

_DICTATION_TRIGGERS = ("anota", "anotar", "ideia", "nota", "lembra", "lembrar")
_SELECTION_PHRASES = (
    "anota isso",
    "anotar isso",
    "salva isso",
    "salvar isso",
    "guarda isso",
    "guardar isso",
    "salva selecao",
    "salva seleção",
    "anota selecao",
    "anota seleção",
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


def _capture_selected_text() -> str:
    """Envia Ctrl+C na janela ativa, lê o texto selecionado e restaura o clipboard anterior."""
    previous_text = _read_clipboard_text()
    seq_before = win32clipboard.GetClipboardSequenceNumber()

    win32api.keybd_event(win32con.VK_CONTROL, 0, 0, 0)
    win32api.keybd_event(ord("C"), 0, 0, 0)
    time.sleep(0.02)
    win32api.keybd_event(ord("C"), 0, win32con.KEYEVENTF_KEYUP, 0)
    win32api.keybd_event(win32con.VK_CONTROL, 0, win32con.KEYEVENTF_KEYUP, 0)

    selected = ""
    for _ in range(15):  # até ~300 ms para a janela copiar o texto
        time.sleep(0.02)
        if win32clipboard.GetClipboardSequenceNumber() != seq_before:
            selected = (_read_clipboard_text() or "").strip()
            break

    if previous_text is not None:
        _write_clipboard_text(previous_text)

    return selected


class QuickNotesPlugin(BasePlugin):
    target_processes = []  # Global
    requires_prefix = True
    vocabulary_hints = ["anota", "anota isso", "salva isso", "ideia", "nota", "lembra"]

    def __init__(self, notes_file: str = "inbox.md") -> None:
        self.notes_path = Path(notes_file)

    def _is_selection_command(self, clean_text: str) -> float:
        return self.match_phrases(clean_text, _SELECTION_PHRASES)

    def needs_continuation(self, ctx: CommandContext) -> bool:
        words = ctx.clean_text.split()
        if len(words) != 1:
            return False
        return words[0] in _DICTATION_TRIGGERS or self.match_phrases(words[0], _DICTATION_TRIGGERS) >= 0.85

    def can_handle(self, ctx: CommandContext) -> float:
        sel_score = self._is_selection_command(ctx.clean_text)
        if sel_score >= 0.8:
            return sel_score

        words = ctx.clean_text.split(maxsplit=1)
        if len(words) < 2:
            return 0.0
        first = words[0]
        if first in _DICTATION_TRIGGERS:
            return 1.0
        return self.match_phrases(first, _DICTATION_TRIGGERS)

    def _append_note(self, content: str, source: str, is_selection: bool = False) -> None:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
        lines = content.splitlines()
        if len(lines) <= 1:
            entry = f"- [{timestamp}] ({source}) {content}\n"
        else:
            tag = " [seleção]" if is_selection else ""
            quoted = "\n".join(f"  > {ln}" for ln in lines)
            entry = f"- [{timestamp}] ({source}){tag}:\n{quoted}\n"

        with self.notes_path.open("a", encoding="utf-8") as f:
            f.write(entry)

    def execute(self, ctx: CommandContext) -> Optional[str]:
        source = ctx.active_process or "sistema"

        if self._is_selection_command(ctx.clean_text) >= 0.8:
            selected = _capture_selected_text()
            if not selected:
                raise RuntimeError("Nenhum texto selecionado para salvar.")
            self._append_note(selected, source, is_selection=True)
            preview = selected.replace("\n", " ")[:60]
            suffix = "..." if len(selected) > 60 else ""
            return f'Seleção salva em {self.notes_path.name}: "{preview}{suffix}"'

        parts = ctx.raw_text.split(maxsplit=1)
        content = parts[1].strip() if len(parts) > 1 else ctx.raw_text.strip()
        content = content.lstrip(":,- ").strip()
        if not content:
            return None

        self._append_note(content, source, is_selection=False)
        return f'Nota salva em {self.notes_path.name}: "{content}"'
