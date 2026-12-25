"""From saved settings to a running pipeline: the one place that chooses the components."""
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from livesubs.audio import MicrophoneSource
from livesubs.clock import MonotonicClock
from livesubs.events import FRAME_MS, SAMPLE_RATE
from livesubs.interfaces import AudioSource, Chunker, Clock, Recognizer, Segmenter, Sink, Translator
from livesubs.pipeline import Pipeline
from livesubs.recognizer import load_whisper
from livesubs.segmenter import WordGroupSegmenter
from livesubs.translators import build_translator
from livesubs.vad import EnergyVadChunker

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EngineConfig:
    """What the pipeline is built from, after the low-power and language rules have been applied.

    No defaults on purpose: settings.DEFAULTS stays the only set of defaults.
    """

    source_lang: str
    target_lang: str
    model_name: str
    device: str
    compute_type: str
    cpu_threads: int
    word_timestamps: bool
    min_chunk_ms: int
    max_sil_ms: int
    vad_thresh_mult: float
    translator_provider: str
    deepl_api_base: str
    libre_api_base: str
    deepl_key: str = field(repr=False)  # repr=False: a config can be printed or logged without leaking a key
    libre_key: str = field(repr=False)


def engine_config_from_settings(data: Mapping[str, Any]) -> EngineConfig:
    """Apply the rules that sit between the saved settings and the engine. The same for the app and the bench."""
    source_lang = data.get("source_lang", "EN")
    model_name = data.get("model_name", "tiny.en")
    min_chunk_ms = int(data.get("min_chunk_ms", 600))
    max_sil_ms = int(data.get("max_sil_ms", 350))
    cpu_threads = int(data.get("cpu_threads", 2))
    word_timestamps = bool(data.get("word_timestamps", False))
    low_power_mode = bool(data.get("low_power_mode", True))
    if low_power_mode:
        if model_name in {"base.en", "base"}:
            model_name = "tiny.en" if model_name.endswith(".en") else "tiny"
        min_chunk_ms = max(min_chunk_ms, 900)
        max_sil_ms = max(max_sil_ms, 450)
        word_timestamps = False
        if cpu_threads <= 0:
            cpu_threads = 2
    if source_lang == "AUTO" and model_name.endswith(".en"):
        model_name = model_name.replace(".en", "")
    deepl_key = data.get("deepl_key", "")
    return EngineConfig(
        source_lang=source_lang,
        target_lang=data.get("target_lang", "ZH"),
        model_name=model_name,
        device=data.get("device", "cpu"),
        compute_type=data.get("compute_type", "int8"),
        cpu_threads=cpu_threads,
        word_timestamps=word_timestamps,
        min_chunk_ms=min_chunk_ms,
        max_sil_ms=max_sil_ms,
        vad_thresh_mult=float(data.get("vad_thresh_mult", 2.5)),
        translator_provider=data.get("translator_provider", "deepl"),
        deepl_api_base="https://api-free.deepl.com" if deepl_key.endswith(":fx") else "https://api.deepl.com",
        libre_api_base=data.get("libre_api_base", "http://127.0.0.1:5000"),
        deepl_key=deepl_key,
        libre_key=data.get("libre_key", ""),
    )


def build_pipeline(
    config: EngineConfig,
    sinks: Sequence[Sink],
    *,
    source: AudioSource | None = None,
    chunker: Chunker | None = None,
    recognizer: Recognizer | None = None,
    segmenter: Segmenter | None = None,
    translator: Translator | None = None,
    clock: Clock | None = None,
    on_finished: Callable[[], None] | None = None,
) -> Pipeline:
    """Assemble the pipeline the app runs. The keyword arguments replace single parts (bench, tests).

    Every part is ready to work when this returns: models are loaded here, not on first use.
    """
    clock = clock or MonotonicClock()
    if source is None:
        source = MicrophoneSource(clock)  # first: a missing PortAudio fails before the slow model load
    if chunker is None:
        chunker = EnergyVadChunker(SAMPLE_RATE, FRAME_MS, config.min_chunk_ms, config.max_sil_ms, config.vad_thresh_mult)
    if recognizer is None:
        recognizer = load_whisper(
            model_name=config.model_name,
            source_lang=config.source_lang,
            device=config.device,
            compute_type=config.compute_type,
            cpu_threads=config.cpu_threads,
            word_timestamps=config.word_timestamps,
        )
    if translator is None:
        translator = build_translator(
            provider=config.translator_provider,
            target_lang=config.target_lang,
            source_lang=config.source_lang,
            deepl_key=config.deepl_key,
            deepl_api_base=config.deepl_api_base,
            libre_api_base=config.libre_api_base,
            libre_key=config.libre_key,
        )
    log.info(
        "Engine ready: translator %s, %s -> %s",
        type(translator).__name__,
        getattr(translator, "src", "") or "auto",
        getattr(translator, "lang", "-"),
    )
    if segmenter is None:
        segmenter = WordGroupSegmenter()
    return Pipeline(
        source=source,
        chunker=chunker,
        recognizer=recognizer,
        segmenter=segmenter,
        translator=translator,
        sinks=sinks,
        clock=clock,
        on_finished=on_finished,
    )
