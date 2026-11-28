"""Plugin contextual: atalhos rápidos para navegadores sem exigir prefixo."""

from __future__ import annotations

import time
from typing import Optional

import win32api
import win32con

from plugins.base import BasePlugin, CommandContext


def _send_shortcut(*vk_codes: int) -> None:
    """Envia combinação de teclas (ex: Ctrl+T)."""
    for vk in vk_codes:
        win32api.keybd_event(vk, 0, 0, 0)
    time.sleep(0.02)
    for vk in reversed(vk_codes):
        win32api.keybd_event(vk, 0, win32con.KEYEVENTF_KEYUP, 0)


class BrowserControlPlugin(BasePlugin):
    target_processes = [
        "chrome.exe",
        "msedge.exe",
        "brave.exe",
        "firefox.exe",
        "opera.exe",
        "zen.exe"
    ]
    requires_prefix = False  # No navegador, aceita comando direto sem dizer "esper"
    vocabulary_hints = [
        "nova aba",
        "fecha aba",
        "reabre aba",
        "atualiza página",
        "próxima aba",
        "aba anterior",
    ]

    _COMMANDS: dict[str, tuple[tuple[str, ...], tuple[int, ...], str]] = {
        "new_tab": (
            ("nova aba", "abre aba", "abrir aba", "abre nova aba", "abrir nova aba"),
            (win32con.VK_CONTROL, ord("T")),
            "Nova aba aberta",
        ),
        "close_tab": (
            ("fecha aba", "fechar aba"),
            (win32con.VK_CONTROL, ord("W")),
            "Aba fechada",
        ),
        "reopen_tab": (
            ("reabre aba", "reabrir aba", "volta aba", "recupera aba", "reabre ultima aba"),
            (win32con.VK_CONTROL, win32con.VK_SHIFT, ord("T")),
            "Última aba reaberta",
        ),
        "reload": (
            (
                "atualiza",
                "atualizar",
                "atualiza pagina",
                "atualiza aba",
                "atualizar aba",
                "recarrega",
                "recarregar",
                "recarrega pagina",
                "recarrega aba",
                "recarregar aba",
            ),
            (win32con.VK_F5,),
            "Página atualizada",
        ),
        "next_tab": (
            ("proxima aba", "muda aba", "avanca aba"),
            (win32con.VK_CONTROL, win32con.VK_TAB),
            "Próxima aba",
        ),
        "prev_tab": (
            ("aba anterior", "volta aba anterior"),
            (win32con.VK_CONTROL, win32con.VK_SHIFT, win32con.VK_TAB),
            "Aba anterior",
        ),
    }

    def _find_best(self, clean_text: str) -> tuple[Optional[str], float]:
        best_action: Optional[str] = None
        best_score = 0.0
        for action, (phrases, _, _) in self._COMMANDS.items():
            score = self.match_phrases(clean_text, phrases)
            if score > best_score:
                best_score = score
                best_action = action
        return best_action, best_score

    def can_handle(self, ctx: CommandContext) -> float:
        _, score = self._find_best(ctx.clean_text)
        return score

    def execute(self, ctx: CommandContext) -> Optional[str]:
        action, _ = self._find_best(ctx.clean_text)
        if action is None:
            return None
        _, keys, label = self._COMMANDS[action]
        _send_shortcut(*keys)
        return label
