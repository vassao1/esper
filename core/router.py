"""Roteador de comandos: descoberta de plugins, prefixo, contexto e despacho isolado."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
import queue
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

from rapidfuzz import fuzz

import plugins as plugins_pkg
from core.context import WindowContext
from core.feedback import Feedback
from core.transcriber import TranscriptionResult, normalize_text
from plugins.base import BasePlugin, CommandContext


class CommandRouter:
    """Thread 3: consome transcrições, escolhe o melhor plugin e executa isoladamente."""

    CONTEXT_BONUS = 0.05  # Desempate a favor de plugins específicos da janela ativa

    def __init__(
        self,
        text_queue: queue.Queue[TranscriptionResult],
        feedback: Feedback,
        min_score: float = 0.8,
        prefix: str = "esper",
        prefix_aliases: Optional[list[str]] = None,
        extended_silence_ms: int = 1800,
        extended_timeout_s: float = 8.0,
        on_silence_change: Optional[Callable[[Optional[int]], None]] = None,
        max_workers: int = 4,
    ) -> None:
        self.text_queue = text_queue
        self.feedback = feedback
        self.min_score = min_score
        self.prefix = normalize_text(prefix)
        self.prefix_aliases = {
            normalize_text(a) for a in (prefix_aliases or []) if normalize_text(a)
        }
        if self.prefix:
            self.prefix_aliases.add(self.prefix)

        self.extended_silence_ms = extended_silence_ms
        self.extended_timeout_s = extended_timeout_s
        self.on_silence_change = on_silence_change

        self._pending_raw: Optional[str] = None
        self._pending_clean: Optional[str] = None
        self._pending_expires_at: float = 0.0

        self.plugins: list[BasePlugin] = []
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="Plugin")
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self.discover_plugins()

    def discover_plugins(self) -> list[BasePlugin]:
        """Importa automaticamente todas as subclasses de BasePlugin em plugins/."""
        loaded: list[BasePlugin] = []
        for module_info in pkgutil.iter_modules(plugins_pkg.__path__):
            if module_info.name.startswith("_") or module_info.name == "base":
                continue
            module_name = f"plugins.{module_info.name}"
            try:
                module = importlib.import_module(module_name)
                for _, obj in inspect.getmembers(module, inspect.isclass):
                    if (
                        issubclass(obj, BasePlugin)
                        and obj is not BasePlugin
                        and obj.__module__ == module_name
                    ):
                        instance = obj()
                        instance.target_processes = [p.lower() for p in instance.target_processes]
                        loaded.append(instance)
            except Exception as exc:
                print(f"[Router] Falha ao carregar {module_name}: {exc}")

        self.plugins = loaded
        names = ", ".join(p.__class__.__name__ for p in self.plugins) or "nenhum"
        print(f"[Router] {len(self.plugins)} plugin(s) carregado(s): {names}")
        return self.plugins

    def get_eligible_plugins(self, active_process: str) -> list[BasePlugin]:
        proc = (active_process or "").lower()
        return [
            p
            for p in self.plugins
            if not p.target_processes or proc in p.target_processes
        ]

    def get_cpu_preferred_processes(self) -> set[str]:
        procs: set[str] = set()
        for plugin in self.plugins:
            if (plugin.preferred_device or "").lower() == "cpu":
                procs.update(plugin.target_processes)
        return procs

    def get_prompt_for_context(self, ctx: WindowContext) -> Optional[str]:
        hints: list[str] = []
        seen: set[str] = set()

        eligible = self.get_eligible_plugins(ctx.active_process)
        if self.prefix and any(p.requires_prefix for p in eligible):
            cap = self.prefix.capitalize()
            hints.append(cap)
            seen.add(cap.lower())

        for plugin in eligible:
            for hint in plugin.vocabulary_hints:
                key = hint.strip().lower()
                if key and key not in seen:
                    hints.append(hint.strip())
                    seen.add(key)

        return ", ".join(hints) if hints else None

    def get_hotwords_for_context(self, ctx: WindowContext) -> Optional[str]:
        words: list[str] = []
        seen: set[str] = set()

        eligible = self.get_eligible_plugins(ctx.active_process)
        if self.prefix and any(p.requires_prefix for p in eligible):
            cap = self.prefix.capitalize()
            words.append(cap)
            seen.add(cap.lower())

        for plugin in eligible:
            for word in plugin.hotwords:
                key = word.strip().lower()
                if key and key not in seen:
                    words.append(word.strip())
                    seen.add(key)

        return " ".join(words) if words else None

    def _extract_prefix(self, raw_text: str, clean_text: str) -> tuple[bool, str, str]:
        """Verifica se a fala começa com o prefixo e remove-o dos textos."""
        if not self.prefix or not clean_text:
            return False, raw_text, clean_text

        parts = clean_text.split(maxsplit=1)
        first_word = parts[0]

        is_match = first_word in self.prefix_aliases
        if not is_match and len(first_word) >= 4:
            is_match = fuzz.ratio(first_word, self.prefix) >= 82.0

        if not is_match:
            return False, raw_text, clean_text

        new_clean = parts[1].strip() if len(parts) > 1 else ""
        # Remove a primeira palavra (e pontuação/espaço logo após) do raw_text
        new_raw = re.sub(r"^\s*\S+[\s,.:;!?-]*", "", raw_text, count=1).strip()
        return True, new_raw, new_clean

    def _enter_extended_listening(self, pending_raw: str, pending_clean: str, label: str) -> None:
        self._pending_raw = pending_raw
        self._pending_clean = pending_clean
        self._pending_expires_at = time.monotonic() + self.extended_timeout_s
        if self.on_silence_change is not None:
            self.on_silence_change(self.extended_silence_ms)
        self.feedback.listening(label)

    def _clear_extended_listening(self, expired: bool = False) -> None:
        if self._pending_clean is None:
            return
        self._pending_raw = None
        self._pending_clean = None
        self._pending_expires_at = 0.0
        if self.on_silence_change is not None:
            self.on_silence_change(None)
        if expired:
            print("[Router] Janela de escuta estendida encerrada.")

    def route(self, result: TranscriptionResult) -> None:
        now = time.monotonic()
        if self._pending_clean is not None and now > self._pending_expires_at:
            self._clear_extended_listening(expired=True)

        has_prefix, stripped_raw, stripped_clean = self._extract_prefix(
            result.raw_text, result.clean_text
        )

        # Continuação de uma janela de escuta estendida ("esper" ou "esper anota")
        if self._pending_clean is not None:
            base_raw = self._pending_raw or ""
            base_clean = self._pending_clean
            self._clear_extended_listening(expired=False)

            cont_raw = stripped_raw if has_prefix else result.raw_text
            cont_clean = stripped_clean if has_prefix else result.clean_text
            if not cont_clean:
                return

            combined_raw = f"{base_raw} {cont_raw}".strip() if base_raw else cont_raw
            combined_clean = f"{base_clean} {cont_clean}".strip() if base_clean else cont_clean

            proc = result.active_process or "desconhecido"
            print(
                f'[{proc}] "{combined_raw}" '
                f"(continuação | whisper={result.latency_ms:.0f}ms)"
            )
            ctx = CommandContext(
                raw_text=combined_raw,
                clean_text=combined_clean,
                active_process=result.active_process,
                window_title=result.window_title,
                has_prefix=True,
            )
            self._dispatch(ctx)
            return

        proc = result.active_process or "desconhecido"
        tag = f"prefixo:{self.prefix}" if has_prefix else "sem-prefixo"
        print(
            f'[{proc}] "{result.raw_text}" '
            f"({tag} | whisper={result.latency_ms:.0f}ms)"
        )

        # Falou apenas o prefixo ("esper") -> abre escuta estendida
        if has_prefix and not stripped_clean:
            self._enter_extended_listening(
                "",
                "",
                f"Aguardando comando (até {self.extended_timeout_s:.0f}s)...",
            )
            return

        ctx = CommandContext(
            raw_text=stripped_raw if has_prefix else result.raw_text,
            clean_text=stripped_clean if has_prefix else result.clean_text,
            active_process=result.active_process,
            window_title=result.window_title,
            has_prefix=has_prefix,
        )

        # Falou apenas um gatilho incompleto (ex: "esper anota") -> abre escuta estendida
        if has_prefix:
            for plugin in self.get_eligible_plugins(ctx.active_process):
                try:
                    if plugin.needs_continuation(ctx):
                        self._enter_extended_listening(
                            stripped_raw,
                            stripped_clean,
                            f'Aguardando continuação de "{stripped_clean}"...',
                        )
                        return
                except Exception as exc:
                    print(f"[Router] Erro em {plugin.__class__.__name__}.needs_continuation: {exc}")

        self._dispatch(ctx)

    def _dispatch(self, ctx: CommandContext) -> None:
        eligible = self.get_eligible_plugins(ctx.active_process)
        if not ctx.has_prefix:
            eligible = [p for p in eligible if not p.requires_prefix]

        best_plugin: Optional[BasePlugin] = None
        best_rank = 0.0
        best_score = 0.0

        for plugin in eligible:
            try:
                score = float(plugin.can_handle(ctx))
            except Exception as exc:
                print(f"[Router] Erro em {plugin.__class__.__name__}.can_handle: {exc}")
                continue

            if score < self.min_score:
                continue

            bonus = self.CONTEXT_BONUS if plugin.target_processes else 0.0
            rank = min(1.0, score + bonus)
            if rank > best_rank:
                best_rank = rank
                best_score = score
                best_plugin = plugin

        if best_plugin is None:
            return

        print(
            f"[Router] -> {best_plugin.__class__.__name__} "
            f"(score={best_score:.2f} | cmd=\"{ctx.clean_text}\")"
        )
        self._executor.submit(self._execute_plugin, best_plugin, ctx)

    def _execute_plugin(self, plugin: BasePlugin, ctx: CommandContext) -> None:
        try:
            msg = plugin.execute(ctx)
            self.feedback.ok(msg or f"{plugin.__class__.__name__} executado.")
        except Exception as exc:
            self.feedback.error(f"Falha em {plugin.__class__.__name__}: {exc}")

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="CommandRouter", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._executor.shutdown(wait=False)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                result = self.text_queue.get(timeout=0.2)
            except queue.Empty:
                if self._pending_clean is not None and time.monotonic() > self._pending_expires_at:
                    self._clear_extended_listening(expired=True)
                continue
            self.route(result)
