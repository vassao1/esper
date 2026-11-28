"""Orquestrador principal do Voice Daemon (Esper)."""

from __future__ import annotations

import queue
import sys
import threading
import time
from pathlib import Path

import psutil
import yaml

from core.audio_listener import AudioListener, AudioSegment
from core.context import WindowContext, get_active_window
from core.feedback import Feedback
from core.router import CommandRouter
from core.transcriber import Transcriber, TranscriptionResult


def load_config(path: str = "config.yaml") -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def set_below_normal_priority() -> None:
    """Mantém jogos e DAWs com prioridade de CPU acima do daemon."""
    if sys.platform != "win32":
        return
    try:
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
    except Exception:
        pass


def any_process_running(target_names: set[str]) -> bool:
    if not target_names:
        return False
    for proc in psutil.process_iter(["name"]):
        try:
            name = (proc.info["name"] or "").lower()
            if name in target_names:
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return False


def main() -> None:
    set_below_normal_priority()

    cfg = load_config("config.yaml")
    audio_cfg = cfg.get("audio", {})
    whisper_cfg = cfg.get("whisper", {})
    router_cfg = cfg.get("router", {})
    feedback_cfg = cfg.get("feedback", {})

    audio_q: queue.Queue[AudioSegment] = queue.Queue()
    text_q: queue.Queue[TranscriptionResult] = queue.Queue()

    feedback = Feedback(
        enabled=feedback_cfg.get("enabled", feedback_cfg.get("beep", True)),
        volume=feedback_cfg.get("volume", 0.5),
        sound_ok=feedback_cfg.get("sound_ok"),
        sound_error=feedback_cfg.get("sound_error"),
        sound_listening=feedback_cfg.get("sound_listening"),
    )
    router = CommandRouter(
        text_queue=text_q,
        feedback=feedback,
        min_score=router_cfg.get("min_score", 0.8),
        prefix=router_cfg.get("prefix", "esper"),
        prefix_aliases=router_cfg.get("prefix_aliases", []),
        extended_silence_ms=router_cfg.get("extended_silence_ms", 1800),
        extended_timeout_s=router_cfg.get("extended_timeout_s", 8.0),
    )

    # Captura a janela ativa no início da fala para evitar erro em Alt+Tab
    ctx_lock = threading.Lock()
    speech_ctx: list[WindowContext] = [get_active_window()]

    def capture_ctx_on_start() -> None:
        with ctx_lock:
            speech_ctx[0] = get_active_window()

    def read_captured_ctx() -> WindowContext:
        with ctx_lock:
            return speech_ctx[0]

    default_device = whisper_cfg.get("device", "cuda")
    gpu_cooldown_s = float(whisper_cfg.get("gpu_cooldown_s", 30))

    cpu_only_procs = {
        p.lower() for p in whisper_cfg.get("cpu_only_processes", []) if p
    } | router.get_cpu_preferred_processes()

    initial_device = (
        "cpu"
        if default_device != "cpu" and any_process_running(cpu_only_procs)
        else default_device
    )

    transcriber = Transcriber(
        audio_queue=audio_q,
        text_queue=text_q,
        model_size=whisper_cfg.get("model", "small"),
        device=initial_device,
        compute_type=whisper_cfg.get("compute_type", "float16"),
        cpu_model_size=whisper_cfg.get("cpu_model"),
        cpu_compute_type=whisper_cfg.get("cpu_compute_type", "int8"),
        language=whisper_cfg.get("language", "pt"),
        beam_size=whisper_cfg.get("beam_size", 5),
        max_no_speech_prob=whisper_cfg.get("max_no_speech_prob", 0.65),
        min_avg_logprob=whisper_cfg.get("min_avg_logprob", -1.2),
        hotwords=whisper_cfg.get("custom_hotwords", []),
        context_provider=read_captured_ctx,
        prompt_provider=router.get_prompt_for_context,
        hotwords_provider=router.get_hotwords_for_context,
    )

    listener = AudioListener(
        audio_queue=audio_q,
        threshold=audio_cfg.get("vad_threshold", 0.65),
        pre_roll_ms=audio_cfg.get("pre_roll_ms", 200),
        silence_ms=audio_cfg.get("silence_ms", 800),
        min_speech_ms=audio_cfg.get("min_speech_ms", 150),
        max_speech_s=audio_cfg.get("max_speech_s", 15.0),
        device=audio_cfg.get("device"),
        on_speech_start=capture_ctx_on_start,
    )
    router.on_silence_change = listener.set_silence_ms

    router.start()
    transcriber.start()
    listener.start()

    print("\nEsper ativo! Fale comandos (Ctrl+C para encerrar).")
    if cpu_only_procs:
        print(f"[GPU Guard] Processos em modo CPU (0 VRAM): {sorted(cpu_only_procs)}")
    print()

    last_cpu_proc_seen = time.monotonic() if initial_device == "cpu" else 0.0
    try:
        while True:
            time.sleep(2.0)
            if default_device == "cpu" or not cpu_only_procs:
                continue

            if any_process_running(cpu_only_procs):
                last_cpu_proc_seen = time.monotonic()
                if transcriber.current_device != "cpu":
                    transcriber.switch_device("cpu")
            elif transcriber.current_device == "cpu":
                if (time.monotonic() - last_cpu_proc_seen) >= gpu_cooldown_s:
                    transcriber.switch_device(default_device)
    except KeyboardInterrupt:
        print("\nEncerrando Esper...")
    finally:
        listener.stop()
        transcriber.stop()
        router.stop()


if __name__ == "__main__":
    main()
