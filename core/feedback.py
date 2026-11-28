"""Feedback sonoro não-intrusivo com suporte a .ogg/.mp3/.wav e chime suave em RAM."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd


def _load_audio_file(path: Path) -> tuple[np.ndarray, int]:
    """Decodifica .ogg, .mp3, .wav, .flac etc. para NumPy float32 via PyAV (já instalado)."""
    import av

    with av.open(str(path)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError(f"Nenhuma faixa de áudio encontrada em {path}")

        layout = "stereo" if (stream.channels or 1) >= 2 else "mono"
        sample_rate = stream.rate or 44100
        resampler = av.audio.resampler.AudioResampler(
            format="fltp",
            layout=layout,
            rate=sample_rate,
        )

        frames: list[np.ndarray] = []
        for frame in container.decode(stream):
            for resampled in resampler.resample(frame):
                # fltp retorna (channels, samples) -> transpor para (samples, channels)
                frames.append(resampled.to_ndarray().T.copy())

        for resampled in resampler.resample(None):
            frames.append(resampled.to_ndarray().T.copy())

        if not frames:
            raise ValueError(f"Áudio vazio em {path}")

        audio = np.concatenate(frames, axis=0).astype(np.float32)
        return audio, sample_rate


def _synth_chime(
    notes_hz: list[float],
    note_ms: int = 140,
    overlap_ms: int = 45,
    sample_rate: int = 44100,
) -> tuple[np.ndarray, int]:
    """Gera um chime suave e encorpado com harmônico leve e cauda natural."""
    n_note = int(sample_rate * (note_ms / 1000.0))
    step = max(1, n_note - int(sample_rate * (overlap_ms / 1000.0)))
    total_samples = n_note + step * max(0, len(notes_hz) - 1)
    mix = np.zeros(total_samples, dtype=np.float32)

    t = np.linspace(0.0, note_ms / 1000.0, n_note, endpoint=False, dtype=np.float32)
    attack = max(1, int(sample_rate * 0.008))
    env = np.exp(-t * 11.0).astype(np.float32)
    env[:attack] *= np.linspace(0.0, 1.0, attack, dtype=np.float32)
    # Garante fade-out limpo no final sem estalo
    release = max(1, int(sample_rate * 0.015))
    env[-release:] *= np.linspace(1.0, 0.0, release, dtype=np.float32)

    for idx, freq in enumerate(notes_hz):
        tone = (
            np.sin(2.0 * np.pi * freq * t)
            + 0.22 * np.sin(2.0 * np.pi * (freq * 2.0) * t)
        )
        wave_data = (tone * env * 0.55).astype(np.float32)
        start = idx * step
        mix[start : start + n_note] += wave_data

    peak = float(np.max(np.abs(mix)))
    if peak > 0.95:
        mix *= 0.95 / peak
    return mix, sample_rate


class Feedback:
    """Reproduz sons personalizados (.ogg/.mp3/.wav) ou chimes suaves em memória."""

    def __init__(
        self,
        enabled: bool = True,
        volume: float = 0.5,
        sound_ok: Optional[str] = None,
        sound_error: Optional[str] = None,
        sound_listening: Optional[str] = None,
    ) -> None:
        self.enabled = enabled
        self.volume = float(np.clip(volume, 0.0, 1.0))
        self._play_lock = threading.Lock()

        self._ok_audio = self._prepare_sound(sound_ok, fallback_notes=[587.33, 880.0], note_ms=145)
        self._err_audio = self._prepare_sound(sound_error, fallback_notes=[392.0, 293.66], note_ms=160)
        self._listen_audio = self._prepare_sound(sound_listening, fallback_notes=[659.25], note_ms=140)

    def _prepare_sound(
        self,
        path_str: Optional[str],
        fallback_notes: list[float],
        note_ms: int,
    ) -> tuple[np.ndarray, int]:
        if path_str:
            p = Path(path_str)
            if p.is_file():
                try:
                    return _load_audio_file(p)
                except Exception as exc:
                    print(f"[Feedback] Não foi possível carregar '{p}': {exc}. Usando chime padrão.")
            else:
                print(f"[Feedback] Arquivo de som não encontrado: '{p}'. Usando chime padrão.")
        return _synth_chime(fallback_notes, note_ms=note_ms)

    def _play_async(self, clip: tuple[np.ndarray, int]) -> None:
        if not self.enabled or self.volume <= 0.0:
            return

        audio, sr = clip
        scaled = audio * self.volume

        def _worker() -> None:
            with self._play_lock:
                try:
                    sd.play(scaled, samplerate=sr, blocking=True)
                except Exception:
                    pass

        threading.Thread(target=_worker, daemon=True).start()

    def ok(self, message: str = "") -> None:
        if message:
            print(f"[OK] {message}")
        self._play_async(self._ok_audio)

    def listening(self, message: str = "") -> None:
        if message:
            print(f"[OUVINDO] {message}")
        self._play_async(self._listen_audio)

    def error(self, message: str = "") -> None:
        if message:
            print(f"[ERRO] {message}")
        self._play_async(self._err_audio)
