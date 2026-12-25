"""The pipeline: audio source -> chunker -> recognizer -> segmenter -> translator -> sinks."""
from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace

from livesubs.clock import MonotonicClock
from livesubs.events import AudioChunk, Caption
from livesubs.interfaces import AudioSource, Chunker, Clock, Recognizer, Segmenter, Sink, Translator

log = logging.getLogger(__name__)


class Pipeline:
    """Runs the components, on two threads (start/stop: the app) or on the caller's (run: the bench).

    Threaded: "audio-capture" reads the source and cuts it into chunks; "transcribe" recognizes,
    segments, translates and calls the sinks. Both ways of running go through the same five methods.
    """

    def __init__(
        self,
        *,
        source: AudioSource,
        chunker: Chunker,
        recognizer: Recognizer,
        segmenter: Segmenter,
        translator: Translator,
        sinks: Sequence[Sink],
        clock: Clock | None = None,
        chunk_queue_size: int = 200,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        self.source = source
        self.chunker = chunker
        self.recognizer = recognizer
        self.segmenter = segmenter
        self.translator = translator
        self.sinks = list(sinks)
        self.clock = clock or MonotonicClock()
        self.on_finished = on_finished  # called once, on the thread that emitted, after the last caption
        self.failed_chunks = 0
        self.dropped_chunks = 0
        self.dropped_audio_s = 0.0
        self.capture_error: Exception | None = None  # what ended the capture thread, if an error did
        self.finishing = False  # True once the audio has ended and the open captions are being closed
        self._capture_done = threading.Event()
        self._chunk_q: queue.Queue[AudioChunk] = queue.Queue(maxsize=chunk_queue_size)
        self._threads: list[threading.Thread] = []

    # ---- the pipeline itself: shared by both ways of running

    def _chunks(self) -> Iterator[AudioChunk]:
        for frame in self.source.frames():
            done = self.chunker.process(frame.pcm16)
            if done:
                yield AudioChunk(done, end=frame.end)  # start = end - duration

    def _handle_chunk(self, chunk: AudioChunk) -> None:
        try:
            # One pass: the recognizer decodes as it is consumed, and each caption
            # goes out before the next stretch of audio is decoded.
            for transcript in self.recognizer.accept(chunk):
                self._publish(self.segmenter.push(transcript))
        except Exception:
            self.failed_chunks += 1
            log.exception("Could not transcribe an audio chunk of %.1f s", chunk.end - chunk.start)

    def _finish(self) -> None:
        self.finishing = True
        try:
            for transcript in self.recognizer.flush():
                self._publish(self.segmenter.push(transcript))
            self._publish(self.segmenter.flush())
        except Exception:
            log.exception("Could not finish the last caption")

    def _publish(self, captions: Iterable[Caption]) -> None:
        captions = list(captions)
        # Everything the recognizer just said is shown before any of it is translated:
        # a translation can take seconds, and must not hold back text that is already known.
        for caption in captions:
            self._emit(caption)
        for caption in captions:
            if caption.src_final:
                tgt = self.translator.translate(caption.src)
                self._emit(replace(caption, tgt=tgt, tgt_final=True, tgt_end=caption.end))

    def _emit(self, caption: Caption) -> None:
        caption = replace(caption, emitted_at=self.clock.now())
        for sink in self.sinks:
            sink(caption)

    # ---- on the calling thread, to the end of the source: the bench

    def run(self) -> None:
        try:
            for chunk in self._chunks():
                self._handle_chunk(chunk)
            self._finish()
        finally:
            if self.on_finished is not None:
                self.on_finished()

    # ---- on two threads: the app

    def start(self) -> None:
        self._threads = [
            threading.Thread(target=self._capture_loop, daemon=True, name="audio-capture"),
            threading.Thread(target=self._worker_loop, daemon=True, name="transcribe"),
        ]
        try:
            for thread in self._threads:
                thread.start()
        except BaseException:
            self.stop()  # the caller gets the error and may drop the pipeline: a thread that did start must not stay
            raise

    def stop(self) -> None:
        self.source.stop()  # frames() returns, the capture thread ends, and the worker follows it

    def join(self, timeout: float | None = None) -> None:
        for thread in self._threads:
            thread.join(timeout)

    def _capture_loop(self) -> None:
        try:
            for chunk in self._chunks():
                self._push_chunk(chunk)
        except Exception as e:
            self.capture_error = e  # for whoever joins
            # Reported from here, as for a thread that died of it, and then kept without its traceback:
            # the frames in it hold this pipeline, and the two would keep each other and the model alive.
            threading.excepthook(threading.ExceptHookArgs((type(e), e, e.__traceback__, threading.current_thread())))
            e.__traceback__ = None
        finally:
            self._capture_done.set()  # no more audio will come: the worker finishes what is queued and ends

    def _push_chunk(self, chunk: AudioChunk) -> None:
        try:
            self._chunk_q.put_nowait(chunk)
        except queue.Full:
            try:
                self._count_dropped(self._chunk_q.get_nowait())
            except queue.Empty:
                pass
            try:
                self._chunk_q.put_nowait(chunk)
            except queue.Full:
                self._count_dropped(chunk)

    def _count_dropped(self, chunk: AudioChunk) -> None:
        self.dropped_chunks += 1
        self.dropped_audio_s += chunk.duration

    def _worker_loop(self) -> None:
        try:
            # Ends only after the capture thread has: audio it delivers late is still recognized,
            # and _finish() always comes after the last chunk.
            while not self._capture_done.is_set() or not self._chunk_q.empty():
                try:
                    chunk = self._chunk_q.get(timeout=0.3)
                except queue.Empty:
                    continue
                self._handle_chunk(chunk)
            self._finish()
        finally:
            if self.on_finished is not None:
                self.on_finished()
