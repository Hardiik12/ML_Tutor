"""Optional local Hugging Face Whisper ASR for Module 1 audio diagnosis.

Loads `openai/whisper-tiny` lazily on CPU only when `transformers` + `torch`
are installed and `audio_uri` resolves to a local readable `.wav` file.
Reads PCM WAV directly via Python stdlib `wave` so no `ffmpeg` binary is needed.
"""

from __future__ import annotations

import os
import wave
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

DEFAULT_WHISPER_MODEL = "openai/whisper-tiny"


def _resolve_local_wav(audio_uri: str) -> Path | None:
    if audio_uri.startswith("file://"):
        parsed = urlparse(audio_uri)
        path = Path(parsed.path)
    elif "://" in audio_uri:
        return None
    else:
        path = Path(audio_uri)
    if path.exists() and path.is_file() and path.suffix.lower() == ".wav":
        return path
    return None


def _read_wav_16k_mono(path: Path) -> Any | None:
    import numpy as np

    with wave.open(str(path), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        raw = wf.readframes(wf.getnframes())

    if sample_width == 2:
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 1:
        audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        return None

    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)

    if sample_rate != 16000 and len(audio) > 1:
        target_len = int(round(len(audio) * (16000.0 / sample_rate)))
        old_x = np.linspace(0.0, 1.0, num=len(audio))
        new_x = np.linspace(0.0, 1.0, num=max(1, target_len))
        audio = np.interp(new_x, old_x, audio).astype(np.float32)

    return audio


@lru_cache(maxsize=1)
def _load_whisper(model_name: str) -> tuple[Any, Any]:
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_name)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(model_name)
    model.eval()
    return processor, model


def transcribe_audio_with_whisper(audio_uri: str, model_name: str | None = None) -> tuple[str, str] | None:
    """Return `(transcript, model_name)` for a local `.wav` file, or `None` if unavailable."""
    if os.getenv("MOD1_WHISPER_ENABLED", "auto").strip().lower() in {"0", "false", "off"}:
        return None
    wav_path = _resolve_local_wav(audio_uri)
    if wav_path is None:
        return None
    try:
        import numpy  # noqa: F401
        import torch
        import transformers  # noqa: F401
    except ImportError:
        return None

    audio = _read_wav_16k_mono(wav_path)
    if audio is None or len(audio) == 0:
        return None

    chosen = (model_name or os.getenv("MOD1_WHISPER_MODEL") or DEFAULT_WHISPER_MODEL).strip()
    processor, model = _load_whisper(chosen)
    inputs = processor(audio, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad():
        predicted_ids = model.generate(inputs.input_features, max_new_tokens=128)
    transcript = processor.batch_decode(predicted_ids, skip_special_tokens=True)[0].strip()
    return (transcript, chosen) if transcript else None
