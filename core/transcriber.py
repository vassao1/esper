"""Worker persistente de transcrição local usando faster-whisper."""

from __future__ import annotations

import gc
import os
import queue
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import yaml

from core.audio_listener import AudioListener, AudioSegment
from core.context import WindowContext, get_active_window

_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)
_SPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Normaliza texto para matching: minúsculas, sem pontuação e espaços colapsados."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return _SPACE_RE.sub(" ", cleaned).strip()


def _register_cuda_dll_dirs() -> None:
    """Adiciona pastas bin dos pacotes nvidia-*-cu12 do venv ao PATH de DLLs no Windows."""
    if sys.platform != "win32":
        return

    for base in sys.path:
        nvidia_dir = Path(base) / "nvidia"
        if not nvidia_dir.is_dir():
            continue
        for bin_dir in nvidia_dir.glob("*/bin"):
            if bin_dir.is_dir():
                try:
                    os.add_dll_directory(str(bin_dir))
                except OSError:
                    pass
                bin_str = str(bin_dir)
                if bin_str not in os.environ.get("PATH", ""):
                    os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")


@dataclass
class TranscriptionResult:
    """Resultado de uma transcrição pronta para o roteador."""

    raw_text: str
    clean_text: str
    active_process: str
    window_title: str
    latency_ms: float
    audio_duration_s: float
    avg_logprob: float
    no_speech_prob: float


class Transcriber:
    """Thread consumidora de áudio e produtora de texto transcrito."""

    def __init__(
        self,
        audio_queue: queue.Queue[AudioSegment],
        text_queue: queue.Queue[TranscriptionResult],
        model_size: str = "base",
        device: str = "cuda",
        compute_type: str = "int8",
        cpu_model_size: Optional[str] = None,
        cpu_compute_type: str = "int8",
        language: Optional[str] = "pt",
        beam_size: int = 1,
        max_no_speech_prob: float = 0.65,
        min_avg_logprob: float = -1.2,
        initial_hints: Optional[list[str]] = None,
        hotwords: Optional[list[str]] = None,
        context_provider: Optional[Callable[[], WindowContext]] = None,
        prompt_provider: Optional[Callable[[WindowContext], Optional[str]]] = None,
        hotwords_provider: Optional[Callable[[WindowContext], Optional[str]]] = None,
    ) -> None:
        self.audio_queue = audio_queue
        self.text_queue = text_queue
        self.model_size = model_size
        self.default_device = device
        self.compute_type = compute_type
        self.cpu_model_size = cpu_model_size or model_size
        self.cpu_compute_type = cpu_compute_type
        self.language = language
        self.beam_size = beam_size
        self.max_no_speech_prob = max_no_speech_prob
        self.min_avg_logprob = min_avg_logprob
        self.context_provider = context_provider or get_active_window
        self.prompt_provider = prompt_provider
        self.hotwords_provider = hotwords_provider

        self._lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._vocabulary_hints: list[str] = list(initial_hints or [])
        self._hotwords: list[str] = list(hotwords or [])
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        if device in ("cuda", "auto"):
            _register_cuda_dll_dirs()

        self.current_device = device
        self.model = self._load_model(device)

    def _load_model(self, target_device: str):
        from faster_whisper import WhisperModel

        is_cpu = target_device == "cpu"
        size = self.cpu_model_size if is_cpu else self.model_size
        ctype = self.cpu_compute_type if is_cpu else self.compute_type

        t0 = time.perf_counter()
        model = WhisperModel(size, device=target_device, compute_type=ctype)
        load_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"[Whisper] Modelo '{size}' carregado em {target_device}/{ctype} "
            f"({load_ms:.0f} ms)."
        )
        return model

    def switch_device(self, target_device: str) -> None:
        """Troca dinamicamente entre cuda e cpu, descarregando a VRAM ao ir para cpu."""
        if target_device == self.current_device:
            return
        if target_device in ("cuda", "auto"):
            _register_cuda_dll_dirs()

        with self._model_lock:
            if target_device == self.current_device:
                return
            prev = self.current_device
            self.model = None
            gc.collect()
            self.model = self._load_model(target_device)
            self.current_device = target_device
            note = " (VRAM liberada)" if target_device == "cpu" else ""
            print(f"[Whisper] Dispositivo alterado: {prev} -> {target_device}{note}")

    def set_vocabulary_hints(self, hints: list[str]) -> None:
        with self._lock:
            self._vocabulary_hints = list(hints)

    def set_hotwords(self, words: list[str]) -> None:
        with self._lock:
            self._hotwords = list(words)

    def _build_initial_prompt(self, ctx: WindowContext) -> Optional[str]:
        if self.prompt_provider is not None:
            prompt = self.prompt_provider(ctx)
            if prompt:
                return prompt
        with self._lock:
            if not self._vocabulary_hints:
                return None
            return ", ".join(self._vocabulary_hints)

    def _build_hotwords(self, ctx: WindowContext) -> Optional[str]:
        words: list[str] = []
        seen: set[str] = set()

        def _add(item: str) -> None:
            w = item.strip()
            key = w.lower()
            if w and key not in seen:
                words.append(w)
                seen.add(key)

        if self.hotwords_provider is not None:
            hw = self.hotwords_provider(ctx)
            if hw:
                for token in hw.split():
                    _add(token)

        with self._lock:
            for item in self._hotwords:
                _add(item)

        return " ".join(words) if words else None

    def transcribe_segment(
        self,
        segment: AudioSegment,
        ctx: Optional[WindowContext] = None,
    ) -> Optional[TranscriptionResult]:
        window_ctx = ctx or self.context_provider()
        initial_prompt = self._build_initial_prompt(window_ctx)
        hotwords = self._build_hotwords(window_ctx)

        t0 = time.perf_counter()
        with self._model_lock:
            segments_iter, _info = self.model.transcribe(
                segment.audio,
                language=self.language,
                beam_size=self.beam_size,
                initial_prompt=initial_prompt,
                hotwords=hotwords,
                condition_on_previous_text=False,
                vad_filter=False,  # VAD já foi aplicado no AudioListener
            )
            segments = list(segments_iter)

        texts: list[str] = []
        logprobs: list[float] = []
        no_speech_probs: list[float] = []

        for seg in segments:
            if seg.no_speech_prob > self.max_no_speech_prob:
                continue
            if seg.avg_logprob < self.min_avg_logprob:
                continue
            text = seg.text.strip()
            if text:
                texts.append(text)
                logprobs.append(seg.avg_logprob)
                no_speech_probs.append(seg.no_speech_prob)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        raw_text = " ".join(texts).strip()
        if not raw_text:
            return None

        return TranscriptionResult(
            raw_text=raw_text,
            clean_text=normalize_text(raw_text),
            active_process=window_ctx.active_process,
            window_title=window_ctx.window_title,
            latency_ms=latency_ms,
            audio_duration_s=segment.duration_s,
            avg_logprob=sum(logprobs) / len(logprobs),
            no_speech_prob=sum(no_speech_probs) / len(no_speech_probs),
        )

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="WhisperWorker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                segment = self.audio_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                result = self.transcribe_segment(segment)
                if result is not None:
                    self.text_queue.put(result)
            except Exception as exc:
                print(f"[Whisper] Erro na transcrição: {exc}")


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    cfg = load_config("config.yaml")
    audio_cfg = cfg.get("audio", {})
    whisper_cfg = cfg.get("whisper", {})
    router_cfg = cfg.get("router", {})

    prefix = (router_cfg.get("prefix") or "").strip()
    initial_hints = [prefix.capitalize()] if prefix else []
    hotwords = [prefix.capitalize()] if prefix else []

    audio_q: queue.Queue[AudioSegment] = queue.Queue()
    text_q: queue.Queue[TranscriptionResult] = queue.Queue()

    # Guarda o contexto no instante em que a fala começa (evita erro se der Alt+Tab)
    ctx_lock = threading.Lock()
    speech_ctx: list[WindowContext] = [get_active_window()]

    def capture_ctx_on_start() -> None:
        with ctx_lock:
            speech_ctx[0] = get_active_window()

    def read_captured_ctx() -> WindowContext:
        with ctx_lock:
            return speech_ctx[0]

    transcriber = Transcriber(
        audio_queue=audio_q,
        text_queue=text_q,
        model_size=whisper_cfg.get("model", "base"),
        device=whisper_cfg.get("device", "cuda"),
        compute_type=whisper_cfg.get("compute_type", "int8"),
        language=whisper_cfg.get("language", "pt"),
        beam_size=whisper_cfg.get("beam_size", 1),
        max_no_speech_prob=whisper_cfg.get("max_no_speech_prob", 0.65),
        min_avg_logprob=whisper_cfg.get("min_avg_logprob", -1.2),
        initial_hints=initial_hints,
        hotwords=hotwords,
        context_provider=read_captured_ctx,
    )

    if prefix:
        print(f"[Whisper] initial_prompt={initial_hints} | hotwords={hotwords}")

    listener = AudioListener(
        audio_queue=audio_q,
        threshold=audio_cfg.get("vad_threshold", 0.5),
        pre_roll_ms=audio_cfg.get("pre_roll_ms", 200),
        silence_ms=audio_cfg.get("silence_ms", 300),
        min_speech_ms=audio_cfg.get("min_speech_ms", 150),
        max_speech_s=audio_cfg.get("max_speech_s", 15.0),
        device=audio_cfg.get("device"),
        on_speech_start=capture_ctx_on_start,
    )

    transcriber.start()
    listener.start()
    print("\nPronto! Troque de janela e fale comandos. Pressione Ctrl+C para sair.\n")

    try:
        while True:
            try:
                res = text_q.get(timeout=0.2)
            except queue.Empty:
                continue

            proc = res.active_process or "desconhecido"
            print(
                f'[{proc}] "{res.raw_text}" '
                f"(whisper={res.latency_ms:.0f}ms | audio={res.audio_duration_s:.2f}s)"
            )
    except KeyboardInterrupt:
        print("\nEncerrando...")
    finally:
        listener.stop()
        transcriber.stop()


if __name__ == "__main__":
    main()
