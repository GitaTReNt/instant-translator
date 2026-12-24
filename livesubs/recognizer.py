"""Sentence-level recognition with faster-whisper."""
from __future__ import annotations

import logging
import os
from collections.abc import Iterator

import numpy as np

from livesubs.events import SAMPLE_RATE, AudioChunk, Transcript, Word
from livesubs.translators import _norm_lang, _to_iso2

log = logging.getLogger(__name__)


class WhisperRecognizer:
    """Transcribes one whole utterance per accept() call. Everything it yields is final."""

    def __init__(self, model, language: str | None, word_timestamps: bool, options: dict | None = None):
        self.model = model  # anything with faster-whisper's transcribe()
        self.language = language or None
        self.word_timestamps = bool(word_timestamps)
        self.options = dict(options or {})  # what the model was loaded with; only read by the bench report

    def accept(self, audio: AudioChunk) -> Iterator[Transcript]:
        samples = np.frombuffer(audio.pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        transcribe_kwargs = {
            "beam_size": 1,
            "vad_filter": False,
            "condition_on_previous_text": False,
            "word_timestamps": self.word_timestamps,
        }
        if self.language:
            transcribe_kwargs["language"] = self.language
        segments, _info = self.model.transcribe(samples, **transcribe_kwargs)
        # `segments` is a one-shot generator that decodes as it is consumed, so
        # each segment is handed on as soon as it is decoded and never revisited.
        for seg in segments:
            seg_start = float(getattr(seg, "start", 0.0) or 0.0)
            seg_end = float(getattr(seg, "end", seg_start))
            words = getattr(seg, "words", None) or []
            yield Transcript(
                text=seg.text or "",
                origin=audio.start,
                start=seg_start,
                end=seg_end,
                audio_end=audio.end,
                words=tuple(Word(w.word, w.start, w.end) for w in words),
            )

    def flush(self) -> Iterator[Transcript]:
        return iter(())


def load_whisper(
    *, model_name: str, source_lang: str, device: str, compute_type: str, cpu_threads: int, word_timestamps: bool
) -> WhisperRecognizer:
    """Load a Whisper model and wrap it. Slow, and downloads the model on first use."""
    from faster_whisper import WhisperModel  # here, not at import time: heavy, and not needed by the bench's fakes

    language = _to_iso2(_norm_lang(source_lang, for_target=False)) or None
    # English-only models cannot transcribe non-English source speech.
    if language and language != "en" and str(model_name).endswith(".en"):
        model_name = str(model_name).replace(".en", "")

    model_kwargs = {"device": device, "compute_type": compute_type, "num_workers": 1}
    if str(device).lower() == "cpu":
        threads = int(cpu_threads or 0)
        if threads <= 0:
            threads = max(1, min(4, (os.cpu_count() or 4) // 2))
        model_kwargs["cpu_threads"] = threads
    log.info(
        "Loading Whisper model %s (%s) for language %s, word timestamps %s",
        model_name,
        ", ".join(f"{k}={v}" for k, v in model_kwargs.items()),
        language or "auto",
        "on" if word_timestamps else "off",
    )
    model = WhisperModel(model_name, **model_kwargs)
    # Warm up Whisper to avoid first chunk latency.
    warmup_kwargs = {"beam_size": 1}
    if language:
        warmup_kwargs["language"] = language
    list(model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), **warmup_kwargs))
    # What was really loaded: the two rules above can make it differ from the settings.
    options = {"model": model_name, **model_kwargs, "language": language or "auto"}
    return WhisperRecognizer(model, language, word_timestamps, options)
