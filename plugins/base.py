"""Contrato base para todos os plugins do Voice Daemon (Esper)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterable, Optional
import unicodedata

from rapidfuzz import fuzz

_FILLER_WORDS = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas",
    "de", "do", "da", "dos", "das",
    "esse", "essa", "este", "esta", "aquele", "aquela",
    "ai", "por", "favor", "pfv", "pf", "pra", "mim", "me",
}


def strip_accents(text: str) -> str:
    """Remove acentos para comparação robusta (ex: 'música' -> 'musica')."""
    nfkd = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in nfkd if not unicodedata.combining(ch))


def simplify_command(text: str) -> str:
    """Remove acentos e artigos/palavras de preenchimento ('pausa a música' -> 'pausa musica')."""
    clean = strip_accents(text.lower())
    words = [w for w in clean.split() if w not in _FILLER_WORDS]
    return " ".join(words) if words else clean.strip()


@dataclass
class CommandContext:
    """Contexto completo de um comando de voz entregue aos plugins."""

    raw_text: str           # Texto transcrito (sem o prefixo, quando presente)
    clean_text: str         # Texto normalizado (minúsculas, sem pontuação, sem prefixo)
    active_process: str     # Ex: "chrome.exe", "reaper.exe"
    window_title: str       # Título da janela em foco
    has_prefix: bool = False


class BasePlugin(ABC):
    """Interface abstrata que todo plugin em plugins/ deve herdar."""

    # Executáveis onde o plugin atua (em minúsculas). Vazio = global (qualquer janela)
    target_processes: list[str] = []

    # Palavras-chave injetadas no initial_prompt do Whisper quando o contexto está ativo
    vocabulary_hints: list[str] = []

    # Palavras difíceis/raras reforçadas via hotwords do faster-whisper
    hotwords: list[str] = []

    # True = só executa quando o usuário começa com o prefixo configurado (ex: "esper ...")
    # False = aceita comando direto sem prefixo
    requires_prefix: bool = True

    # "cpu" para liberar 100% da VRAM quando o processo estiver ativo, "cuda", ou None (padrão)
    preferred_device: Optional[str] = None

    @staticmethod
    def match_phrases(
        text: str,
        phrases: Iterable[str],
        allow_extra_words: bool = False,
        max_extra_words: int = 3,
    ) -> float:
        """Retorna a maior similaridade [0.0, 1.0] entre `text` e uma coleção de frases.

        Ignora acentos e artigos/preposições curtas ('pausa a música' == 'pausa musica').
        Com `allow_extra_words=True`, aceita comandos naturais curtos contendo a frase-alvo.
        """
        if not text:
            return 0.0

        norm_text = strip_accents(text.lower()).strip()
        simp_text = simplify_command(norm_text)
        simp_words = simp_text.split()

        best = 0.0
        for phrase in phrases:
            norm_phrase = strip_accents(phrase.lower()).strip()
            simp_phrase = simplify_command(norm_phrase)
            phrase_words = simp_phrase.split()

            score = max(
                fuzz.ratio(norm_text, norm_phrase),
                fuzz.ratio(simp_text, simp_phrase),
            ) / 100.0

            if (
                allow_extra_words
                and simp_words
                and len(simp_words) <= len(phrase_words) + max_extra_words
            ):
                # Verifica se todas as palavras da frase aparecem no comando (com tolerância fuzzy)
                token_score = fuzz.token_set_ratio(simp_text, simp_phrase) / 100.0
                if token_score > score:
                    score = token_score * 0.98  # leve preferência para match exato

            if score > best:
                best = score
        return best

    def needs_continuation(self, ctx: CommandContext) -> bool:
        """Retorna True se o comando veio incompleto e deve abrir escuta estendida (ex: 'anota')."""
        return False

    @abstractmethod
    def can_handle(self, ctx: CommandContext) -> float:
        """Retorna score entre 0.0 e 1.0 indicando confiança para tratar o comando."""
        raise NotImplementedError

    @abstractmethod
    def execute(self, ctx: CommandContext) -> Optional[str]:
        """Executa a ação e retorna uma mensagem opcional de feedback."""
        raise NotImplementedError
