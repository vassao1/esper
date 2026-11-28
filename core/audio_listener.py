from __future__ import annotations

import argparse
import collections
import glob
import math
import os
import queue
import threading
import time
import wave
from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np
import onnxruntime as ort
import sounddevice as sd


@dataclass
class AudioSegment:
    """Clipe de fala recortado em memória (16 kHz, float32 mono)."""

    audio: np.ndarray
    sample_rate: int
    duration_s: float
    started_at: float
    ended_at: float


class SileroVADOnnx:
    """Wrapper leve de streaming para o modelo ONNX do Silero VAD (sem PyTorch)."""

    def __init__(self, model_path: Optional[str] = None, sample_rate: int = 16000) -> None:
        if sample_rate != 16000:
            raise ValueError("SileroVADOnnx suporta apenas sample_rate=16000.")

        self.sample_rate = sample_rate
        self.model_path = model_path or self._find_bundled_model()

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.log_severity_level = 3

        self.session = ort.InferenceSession(
            self.model_path,
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

        inputs = {inp.name: inp for inp in self.session.get_inputs()}
        self._has_state = "state" in inputs
        self._has_sr = "sr" in inputs
        # silero_vad_v6 (faster-whisper) usa input=(1, 576), h=(1, 1, 128), c=(1, 1, 128) sem sr
        self._context_size = 64 if (self._has_state or not self._has_sr) else 0
        self._hc_shape = (
            tuple(dim if isinstance(dim, int) else 1 for dim in inputs["h"].shape)
            if "h" in inputs
            else (1, 1, 128)
        )
        self.reset()

    @staticmethod
    def _find_bundled_model() -> str:
        from faster_whisper.utils import get_assets_path

        assets_dir = get_assets_path()
        candidates = sorted(glob.glob(os.path.join(assets_dir, "silero_vad*.onnx")))
        if not candidates:
            raise FileNotFoundError(
                f"Nenhum arquivo silero_vad*.onnx encontrado em {assets_dir}."
            )
        return candidates[-1]

    def reset(self) -> None:
        self._context = np.zeros((1, self._context_size), dtype=np.float32)
        if self._has_state:
            self._state = np.zeros((2, 1, 128), dtype=np.float32)
        else:
            self._h = np.zeros(self._hc_shape, dtype=np.float32)
            self._c = np.zeros(self._hc_shape, dtype=np.float32)

    def __call__(self, chunk: np.ndarray) -> float:
        """Retorna a probabilidade de fala [0.0, 1.0] para um bloco de 512 amostras."""
        x = np.asarray(chunk, dtype=np.float32).reshape(1, -1)
        x_in = np.concatenate([self._context, x], axis=1) if self._context_size else x

        if self._has_state:
            feed = {"input": x_in, "state": self._state}
            if self._has_sr:
                feed["sr"] = np.array(self.sample_rate, dtype=np.int64)
            out, self._state = self.session.run(None, feed)
        else:
            feed = {"input": x_in, "h": self._h, "c": self._c}
            if self._has_sr:
                feed["sr"] = np.array(self.sample_rate, dtype=np.int64)
            out, self._h, self._c = self.session.run(None, feed)

        if self._context_size:
            self._context = x[:, -self._context_size :]
        return float(np.squeeze(out))


class AudioListener:
    """Thread produtora: lê o microfone em 16 kHz, filtra com Silero VAD e enfileira clipes."""

    SAMPLE_RATE = 16000
    CHUNK_SAMPLES = 512  # 32 ms em 16 kHz (nativo do Silero VAD)

    def __init__(
        self,
        audio_queue: queue.Queue[AudioSegment],
        threshold: float = 0.5,
        pre_roll_ms: int = 200,
        silence_ms: int = 300,
        min_speech_ms: int = 150,
        max_speech_s: float = 15.0,
        device: Optional[int | str] = None,
        on_speech_start: Optional[Callable[[], None]] = None,
        on_prob: Optional[Callable[[float, bool], None]] = None,
    ) -> None:
        self.audio_queue = audio_queue
        self.threshold = threshold
        self.device = device
        self.on_speech_start = on_speech_start
        self.on_prob = on_prob

        chunk_ms = (self.CHUNK_SAMPLES / self.SAMPLE_RATE) * 1000.0
        self._chunk_ms = chunk_ms
        self.default_silence_ms = silence_ms
        self.pre_roll_chunks = max(1, math.ceil(pre_roll_ms / chunk_ms))
        self.silence_chunks = max(1, math.ceil(silence_ms / chunk_ms))
        self.min_speech_chunks = max(1, math.ceil(min_speech_ms / chunk_ms))
        self.max_speech_chunks = max(1, math.ceil((max_speech_s * 1000.0) / chunk_ms))

        self.vad = SileroVADOnnx(sample_rate=self.SAMPLE_RATE)
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def set_silence_ms(self, silence_ms: Optional[int]) -> None:
        """Ajusta dinamicamente o tempo de silêncio para encerrar a fala (None = padrão)."""
        target = self.default_silence_ms if silence_ms is None else silence_ms
        self.silence_chunks = max(1, math.ceil(target / self._chunk_ms))

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name="AudioListener", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    def _run(self) -> None:
        pre_roll: collections.deque[np.ndarray] = collections.deque(maxlen=self.pre_roll_chunks)
        speech_buffer: list[np.ndarray] = []

        in_speech = False
        speech_chunks = 0
        trailing_silence = 0
        started_at = 0.0

        with sd.InputStream(
            samplerate=self.SAMPLE_RATE,
            channels=1,
            dtype="float32",
            blocksize=self.CHUNK_SAMPLES,
            device=self.device,
        ) as stream:
            while not self._stop_event.is_set():
                data, _overflowed = stream.read(self.CHUNK_SAMPLES)
                chunk = data[:, 0].copy()
                prob = self.vad(chunk)
                is_voice = prob >= self.threshold

                if self.on_prob is not None:
                    self.on_prob(prob, in_speech or is_voice)

                if not in_speech:
                    pre_roll.append(chunk)
                    if is_voice:
                        in_speech = True
                        started_at = time.perf_counter()
                        speech_chunks = 1
                        trailing_silence = 0
                        speech_buffer = list(pre_roll)
                        if self.on_speech_start is not None:
                            self.on_speech_start()
                else:
                    speech_buffer.append(chunk)
                    if is_voice:
                        speech_chunks += 1
                        trailing_silence = 0
                    else:
                        trailing_silence += 1

                    reached_end = trailing_silence >= self.silence_chunks
                    reached_max = len(speech_buffer) >= self.max_speech_chunks

                    if reached_end or reached_max:
                        if speech_chunks >= self.min_speech_chunks:
                            audio = np.concatenate(speech_buffer)
                            segment = AudioSegment(
                                audio=audio,
                                sample_rate=self.SAMPLE_RATE,
                                duration_s=len(audio) / self.SAMPLE_RATE,
                                started_at=started_at,
                                ended_at=time.perf_counter(),
                            )
                            self.audio_queue.put(segment)

                        in_speech = False
                        speech_buffer = []
                        pre_roll.clear()
                        speech_chunks = 0
                        trailing_silence = 0
                        self.vad.reset()


def save_wav(path: str, audio: np.ndarray, sample_rate: int = 16000) -> None:
    """Salva um array float32 [-1, 1] como WAV PCM 16-bit (útil apenas para debug)."""
    pcm16 = (np.clip(audio, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())


def list_input_devices() -> None:
    default_in = sd.default.device[0]
    print("Dispositivos de entrada disponíveis:")
    for idx, dev in enumerate(sd.query_devices()):
        if dev["max_input_channels"] > 0:
            marker = " *" if idx == default_in else "  "
            print(f"{marker} [{idx}] {dev['name']} ({int(dev['default_samplerate'])} Hz)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Teste isolado do Silero VAD em tempo real.")
    parser.add_argument("--list-devices", action="store_true", help="Lista microfones e sai.")
    parser.add_argument("--device", type=int, default=None, help="Índice do microfone.")
    parser.add_argument("--threshold", type=float, default=0.5, help="Limiar do VAD (0.0–1.0).")
    parser.add_argument("--pre-roll-ms", type=int, default=200, help="Pre-roll em ms.")
    parser.add_argument("--silence-ms", type=int, default=300, help="Silêncio para encerrar fala (ms).")
    parser.add_argument("--save-wav", type=str, default=None, help="Salva o último clipe em WAV.")
    parser.add_argument("--meter", action="store_true", help="Mostra barra de probabilidade ao vivo.")
    args = parser.parse_args()

    if args.list_devices:
        list_input_devices()
        return

    audio_q: queue.Queue[AudioSegment] = queue.Queue()

    def print_meter(prob: float, active: bool) -> None:
        bars = int(prob * 25)
        state = "FALA" if active else "----"
        print(f"\r[{state}] |{'#' * bars:<25}| {prob:.2f}", end="", flush=True)

    listener = AudioListener(
        audio_queue=audio_q,
        threshold=args.threshold,
        pre_roll_ms=args.pre_roll_ms,
        silence_ms=args.silence_ms,
        device=args.device,
        on_speech_start=(lambda: print("\n[VAD] Fala iniciada...")) if not args.meter else None,
        on_prob=print_meter if args.meter else None,
    )

    print(f"Modelo VAD: {listener.vad.model_path}")
    print(f"Escutando (threshold={args.threshold}, pre_roll={args.pre_roll_ms}ms, silence={args.silence_ms}ms)...")
    print("Fale algo no microfone. Pressione Ctrl+C para sair.\n")

    listener.start()
    clip_count = 0
    try:
        while True:
            try:
                seg = audio_q.get(timeout=0.2)
            except queue.Empty:
                continue

            clip_count += 1
            prefix = "\n" if args.meter else ""
            print(
                f"{prefix}[VAD] Clipe #{clip_count}: {seg.duration_s:.2f}s "
                f"({len(seg.audio)} amostras | pico={float(np.max(np.abs(seg.audio))):.2f})"
            )
            if args.save_wav:
                save_wav(args.save_wav, seg.audio, seg.sample_rate)
                print(f"[VAD] Salvo em: {args.save_wav}")
    except KeyboardInterrupt:
        print("\nEncerrando...")
    finally:
        listener.stop()


if __name__ == "__main__":
    main()
