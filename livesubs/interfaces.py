"""The interfaces the pipeline components implement. Structural: nothing inherits from them."""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from typing import Protocol

from livesubs.events import AudioChunk, Caption, Transcript

# Called on a pipeline thread with every caption revision. Must be thread-safe and must not block.
Sink = Callable[[Caption], None]


class Clock(Protocol):
    def now(self) -> float: ...

    def sleep(self, seconds: float) -> None:
        """Let `seconds` pass without computing. Returns at once when seconds <= 0."""


class AudioSource(Protocol):
    def frames(self) -> Iterator[AudioChunk]:
        """Open the device or file and yield 20 ms frames (FRAME_BYTES each), each stamped with the clock
        time its last sample was captured, until stop() is called or the audio ends. The device is
        released when the generator finishes."""

    def stop(self) -> None:
        """Make frames() return soon. Called from another thread."""


class Chunker(Protocol):
    def process(self, pcm16: bytes) -> bytes | None:
        """Take one frame. Return the audio to hand to the recognizer, ending with this frame, or None."""


class Recognizer(Protocol):
    def accept(self, audio: AudioChunk) -> Iterable[Transcript]:
        """Take the next audio and yield what is new. May be lazy: the caller handles each item before
        asking for the next, in a single pass.

        A streaming recognizer yields its open segment as a non-final Transcript on every call while
        that segment has text, even when the text has not changed: audio_end then tells the segmenter
        how much silence has followed the last word. If the audio does not continue where the previous
        call ended (blocks were dropped), it starts a new segment at audio.start."""

    def flush(self) -> Iterable[Transcript]:
        """The audio has ended: close the open segment, if there is one."""


class Segmenter(Protocol):
    def push(self, transcript: Transcript) -> Iterable[Caption]:
        """Turn recognizer output into new or revised captions (ids assigned here, tgt left None).

        Yields a caption only when its text, times or finality changed, so a repeated Transcript yields
        nothing. Never makes the last word of a non-final Transcript final: it may still grow."""

    def flush(self) -> Iterable[Caption]:
        """The audio has ended: make the tentative caption final, if there is one."""


class Translator(Protocol):
    def translate(self, text: str) -> str: ...
