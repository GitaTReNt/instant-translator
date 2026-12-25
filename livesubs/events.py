"""The data that flows between pipeline components.

Every time is in seconds on the pipeline's clock (time.monotonic() in the app,
a simulated clock in the bench), except where a field says it is relative.
"""
from __future__ import annotations

from dataclasses import dataclass

SAMPLE_RATE = 16000  # the only audio format inside the pipeline: mono, signed 16-bit, little-endian
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 320
FRAME_BYTES = FRAME_SAMPLES * 2  # 640


@dataclass(frozen=True)
class AudioChunk:
    """A run of audio: one 20 ms frame from a source, or what a chunker gathered for the recognizer."""

    pcm16: bytes
    end: float  # clock time at which its last sample was captured

    @property
    def duration(self) -> float:
        return len(self.pcm16) / 2 / SAMPLE_RATE

    @property
    def start(self) -> float:
        return self.end - self.duration


@dataclass(frozen=True)
class Word:
    text: str  # with its own leading space where one belongs, so "".join(texts) is the segment's text
    start: float | None  # seconds after Transcript.origin; None when the recognizer gave no time
    end: float | None


@dataclass(frozen=True)
class Transcript:
    """What a recognizer says about one segment of speech.

    A recognizer has at most one open segment. final=False is its current
    reading of the open segment and replaces the previous non-final
    Transcript; final=True closes the segment for good. In a non-final
    Transcript the last word may still grow ("EVERY" -> "EVERYONE").
    """

    text: str  # the whole segment so far, not a delta
    origin: float  # clock time that start, end and the word times are measured from
    start: float  # seconds after origin
    end: float
    audio_end: float  # clock time of the newest audio the recognizer had been given
    final: bool = True
    words: tuple[Word, ...] = ()


@dataclass(frozen=True)
class Caption:
    """One revision of one caption line. A later Caption with the same id replaces it."""

    id: int  # 1, 2, 3, ... in the order captions open
    src: str
    start: float  # clock time at which the first word of src began
    end: float  # clock time at which the last word of src ended (a tentative caption: the last word shown so far)
    tgt: str | None = None  # None: no translation yet
    src_final: bool = True  # False: the source text is tentative and will be revised
    tgt_final: bool = False  # False: tgt is missing, or only a preview
    tgt_end: float | None = None  # clock time up to which tgt covers the speech; equals end once tgt is final
    audio_end: float = 0.0  # copied from the Transcript the source text came from
    emitted_at: float = 0.0  # clock time at which the pipeline handed this revision to the sinks

    @property
    def complete(self) -> bool:
        return self.src_final and self.tgt_final
