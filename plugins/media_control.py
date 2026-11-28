"""Plugin global: controle de mídia e volume do Windows sem roubar foco."""

from __future__ import annotations

import time
from typing import Optional

import win32api
import win32con

from plugins.base import BasePlugin, CommandContext

# Virtual-Key codes de mídia do Windows
VK_VOLUME_MUTE = 0xAD
VK_VOLUME_DOWN = 0xAE
VK_VOLUME_UP = 0xAF
VK_MEDIA_NEXT_TRACK = 0xB0
VK_MEDIA_PREV_TRACK = 0xB1
VK_MEDIA_PLAY_PAUSE = 0xB3


def _tap_key(vk_code: int, times: int = 1, delay_s: float = 0.08) -> None:
    for i in range(times):
        win32api.keybd_event(vk_code, 0, 0, 0)
        win32api.keybd_event(vk_code, 0, win32con.KEYEVENTF_KEYUP, 0)
        if i + 1 < times and delay_s > 0:
            time.sleep(delay_s)


class MediaControlPlugin(BasePlugin):
    target_processes = []  # Global
    requires_prefix = True
    vocabulary_hints = [
        "pausa",
        "play",
        "próxima",
        "anterior",
        "muta",
        "aumenta volume",
        "abaixa volume",
    ]

    _COMMANDS: dict[str, tuple[tuple[str, ...], int, int, str]] = {
        "play_pause": (
            (
                "pausa",
                "pausar",
                "pausa musica",
                "pausar musica",
                "pausa video",
                "pausar video",
                "para musica",
                "parar musica",
                "play",
                "da play",
                "dar play",
                "toca",
                "tocar",
                "toca musica",
                "continua",
                "continuar",
                "continua musica",
                "retoma",
                "retomar",
            ),
            VK_MEDIA_PLAY_PAUSE,
            1,
            "Play / Pause",
        ),
        "next": (
            (
                "proxima",
                "proxima musica",
                "proxima faixa",
                "pula",
                "pular",
                "pula musica",
                "pular musica",
                "pula faixa",
                "passa musica",
                "avanca musica",
            ),
            VK_MEDIA_NEXT_TRACK,
            1,
            "Próxima faixa",
        ),
        "prev": (
            (
                "anterior",
                "musica anterior",
                "faixa anterior",
                "volta musica",
                "voltar musica",
                "volta faixa",
            ),
            VK_MEDIA_PREV_TRACK,
            2,
            "Faixa anterior",
        ),
        "restart": (
            (
                "recomeca",
                "recomecar",
                "recomeca musica",
                "do comeco",
                "toca de novo",
            ),
            VK_MEDIA_PREV_TRACK,
            1,
            "Música reiniciada",
        ),
        "mute": (
            (
                "muta",
                "mutar",
                "muta som",
                "muta audio",
                "desmuta",
                "desmutar",
                "silencia",
                "silenciar",
                "tira som",
                "tirar som",
            ),
            VK_VOLUME_MUTE,
            1,
            "Mudo alternado",
        ),
        "vol_up": (
            (
                "aumenta",
                "aumentar",
                "aumenta volume",
                "aumentar volume",
                "aumenta som",
                "aumenta musica",
                "sobe volume",
                "subir volume",
                "mais alto",
                "mais volume",
            ),
            VK_VOLUME_UP,
            5,
            "Volume aumentado",
        ),
        "vol_down": (
            (
                "abaixa",
                "abaixar",
                "abaixa volume",
                "abaixar volume",
                "abaixa som",
                "abaixa musica",
                "diminui volume",
                "diminuir volume",
                "diminui som",
                "mais baixo",
                "menos volume",
            ),
            VK_VOLUME_DOWN,
            5,
            "Volume reduzido",
        ),
    }

    def _find_best(self, clean_text: str) -> tuple[Optional[str], float]:
        best_action: Optional[str] = None
        best_score = 0.0
        for action, (phrases, _, _, _) in self._COMMANDS.items():
            score = self.match_phrases(clean_text, phrases, allow_extra_words=True)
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
        _, vk_code, times, label = self._COMMANDS[action]
        _tap_key(vk_code, times=times)
        return label
