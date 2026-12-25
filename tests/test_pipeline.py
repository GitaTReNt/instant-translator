"""Pipeline: the same components run on the calling thread (run) and on two threads (start/stop/join)."""
import gc
import logging
import threading
import time
import traceback
import weakref

import pytest

from livesubs.clock import SimClock
from livesubs.events import AudioChunk, Caption, Transcript, Word
from livesubs.pipeline import Pipeline
from livesubs.segmenter import WordGroupSegmenter

FRAME = 640  # bytes in a 20 ms frame


def frame(n, end=None):
    """Frame number n (1, 2, ...): recognizable content, stamped n * 20 ms unless told otherwise."""
    return AudioChunk(bytes([n % 250]) * FRAME, end=n * 0.02 if end is None else end)


class ListSource:
    """Hands over the frames it was given, then ends, like a file."""

    def __init__(self, frames):
        self._frames = list(frames)
        self.stopped = threading.Event()
        self.threads = []

    def frames(self):
        self.threads.append(threading.current_thread().name)
        for f in self._frames:
            if self.stopped.is_set():
                return
            yield f

    def stop(self):
        self.stopped.set()


class EveryN:
    """A chunker that closes a chunk after every n frames, whatever is in them."""

    def __init__(self, n=1):
        self.n = n
        self.held = []

    def process(self, pcm16):
        self.held.append(pcm16)
        if len(self.held) < self.n:
            return None
        done = b"".join(self.held)
        self.held = []
        return done


class FakeRecognizer:
    """One final transcript per chunk (" c1.", " c2.", ...), and whatever `tail` holds when the audio ends."""

    def __init__(self, tail=()):
        self.tail = list(tail)
        self.log = []
        self.chunks = []
        self.threads = []

    def accept(self, audio):
        self.log.append("accept")
        self.chunks.append(audio)
        self.threads.append(threading.current_thread().name)
        yield Transcript(
            f" c{len(self.chunks)}.", origin=audio.start, start=0.0, end=audio.duration, audio_end=audio.end
        )

    def flush(self):
        self.log.append("flush")
        yield from self.tail


class Echo:
    def __init__(self):
        self.log = []

    def translate(self, text, context=""):
        self.log.append(text)
        return f"<{text}>"


class FakeTimer:
    """Stands in for time.perf_counter: time passes only when a test double spends it."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def frozen_clock():
    return SimClock(timer=lambda: 0.0)


def make_pipeline(frames=(), out=None, **overrides):
    parts = {
        "source": ListSource(frames),
        "chunker": EveryN(1),
        "recognizer": FakeRecognizer(),
        "segmenter": WordGroupSegmenter(),
        "translator": Echo(),
        "sinks": [(out if out is not None else []).append],
        "clock": frozen_clock(),
    }
    parts.update(overrides)
    return Pipeline(**parts)


def finished(out):
    return [c for c in out if c.complete]


def assert_ended(pipeline):
    assert [t.is_alive() for t in pipeline._threads] == [False, False]


# ------------------------------------------- the pipeline itself, on one thread

def test_a_chunk_ends_when_its_closing_frame_was_captured():
    stamps = [10.0, 10.5, 11.25, 20.0, 20.5, 21.75, 30.0]
    source = ListSource(frame(n, end=end) for n, end in enumerate(stamps, start=1))
    pipeline = make_pipeline(source=source, chunker=EveryN(3))

    pipeline.run()

    first, second = pipeline.recognizer.chunks
    assert first == AudioChunk(b"\x01" * FRAME + b"\x02" * FRAME + b"\x03" * FRAME, end=11.25)
    assert second == AudioChunk(b"\x04" * FRAME + b"\x05" * FRAME + b"\x06" * FRAME, end=21.75)
    # start = end - length, as before: the stamps of the earlier frames play no part.
    assert first.start == 11.25 - 3 * FRAME / 2 / 16000
    # The seventh frame never closed a chunk: a half-gathered utterance is dropped when the audio ends.
    assert pipeline.chunker.held == [b"\x07" * FRAME]


def test_every_caption_reaches_every_sink_twice_first_without_and_then_with_its_translation():
    timer = FakeTimer()

    class SlowTranslator:
        def translate(self, text, context=""):
            timer.t += 0.5
            return f"<{text}>"

    first_sink, second_sink = [], []
    pipeline = make_pipeline(
        [frame(1), frame(2)],
        translator=SlowTranslator(),
        sinks=[first_sink.append, second_sink.append],
        clock=SimClock(timer),
    )

    pipeline.run()

    assert first_sink == second_sink
    assert [(c.id, c.src, c.tgt, c.src_final, c.tgt_final, c.complete) for c in first_sink] == [
        (1, "c1.", None, True, False, False),
        (1, "c1.", "<c1.>", True, True, True),
        (2, "c2.", None, True, False, False),
        (2, "c2.", "<c2.>", True, True, True),
    ]
    # Stamped by the pipeline when it hands the revision over: the translation took half a second.
    assert [c.emitted_at for c in first_sink] == [0.0, 0.5, 0.5, 1.0]
    source_only, complete = first_sink[0], first_sink[1]
    assert source_only.tgt_end is None
    assert complete.tgt_end == complete.end == 0.02
    assert (complete.start, complete.audio_end) == (0.0, 0.02)


def test_all_source_text_of_a_transcript_is_emitted_before_any_of_it_is_translated():
    order = []

    class Translator:
        def translate(self, text, context=""):
            order.append(f"translate {text}")
            return text

    pipeline = make_pipeline(
        translator=Translator(), sinks=[lambda c: order.append(f"emit {c.id} {'done' if c.complete else 'src'}")]
    )
    words = tuple(Word(w, i * 0.1, i * 0.1 + 0.1) for i, w in enumerate([" One,", " two.", " Three"]))

    pipeline._publish(pipeline.segmenter.push(Transcript(" One, two. Three", 5.0, 0.0, 0.3, 6.0, words=words)))

    assert order == [
        "emit 1 src", "emit 2 src", "emit 3 src",
        "translate One,", "emit 1 done",
        "translate two.", "emit 2 done",
        "translate Three", "emit 3 done",
    ]


def test_a_caption_is_translated_before_the_next_stretch_of_audio_is_decoded():
    order = []

    class LazyRecognizer:
        def accept(self, audio):
            for i in range(3):
                order.append(f"decode{i}")
                yield Transcript(f" s{i}.", origin=audio.start, start=float(i), end=i + 0.5, audio_end=audio.end)

        def flush(self):
            return iter(())

    class Translator:
        def translate(self, text, context=""):
            order.append(f"translate {text}")
            return text

    pipeline = make_pipeline(recognizer=LazyRecognizer(), translator=Translator())

    pipeline._handle_chunk(AudioChunk(b"\x00\x00" * 16000, end=50.0))

    assert order == ["decode0", "translate s0.", "decode1", "translate s1.", "decode2", "translate s2."]


def test_a_chunk_that_fails_in_translation_is_logged_and_the_next_one_is_handled(caplog):
    class FailsOnce(Echo):
        def translate(self, text, context=""):
            if not self.log:
                self.log.append(text)
                raise RuntimeError("translator blew up")
            return super().translate(text)

    out = []
    pipeline = make_pipeline([frame(n) for n in range(1, 11)], out, chunker=EveryN(5), translator=FailsOnce())

    with caplog.at_level(logging.ERROR, logger="livesubs.pipeline"):
        pipeline.run()

    assert pipeline.failed_chunks == 1
    (record,) = caplog.records
    assert record.name == "livesubs.pipeline"
    assert record.getMessage() == "Could not transcribe an audio chunk of 0.1 s"
    assert record.exc_info[0] is RuntimeError
    # What was already emitted for the failed chunk stays; the second chunk is complete.
    assert [(c.src, c.tgt) for c in out] == [("c1.", None), ("c2.", None), ("c2.", "<c2.>")]


def test_a_sink_that_raises_is_logged_and_counted_like_any_other_failure_in_a_chunk(caplog):
    out = []

    def broken_once(caption):
        if not out:
            out.append("raised")
            raise OSError("disk full")
        out.append(caption)

    pipeline = make_pipeline([frame(1), frame(2)], sinks=[broken_once])

    with caplog.at_level(logging.ERROR, logger="livesubs.pipeline"):
        pipeline.run()

    assert pipeline.failed_chunks == 1
    assert [r.getMessage() for r in caplog.records] == ["Could not transcribe an audio chunk of 0.0 s"]
    assert caplog.records[0].exc_info[0] is OSError
    assert [(c.src, c.tgt) for c in out[1:]] == [("c2.", None), ("c2.", "<c2.>")]


def test_a_caption_that_is_not_final_is_emitted_once_and_not_translated():
    class TentativeSegmenter:
        def push(self, transcript):
            yield Caption(1, "hello every", transcript.origin, transcript.audio_end, src_final=False)

        def flush(self):
            return iter(())

    out = []
    pipeline = make_pipeline([frame(1)], out, segmenter=TentativeSegmenter())

    pipeline.run()

    (caption,) = out
    assert (caption.src, caption.tgt, caption.src_final, caption.tgt_final) == ("hello every", None, False, False)
    assert pipeline.translator.log == []


def test_what_the_recognizer_and_the_segmenter_hold_back_is_published_when_the_audio_ends():
    class HoldsOneBack(WordGroupSegmenter):
        def flush(self):
            yield Caption(99, "from the segmenter", 8.0, 9.0)

    seen = []
    pipeline = make_pipeline(
        [frame(1)],
        recognizer=FakeRecognizer(tail=[Transcript(" from the recognizer.", 9.0, 0.0, 0.5, 9.5)]),
        segmenter=HoldsOneBack(),
    )
    pipeline.sinks = [lambda c: seen.append((c.src, c.tgt, pipeline.finishing))]
    assert not pipeline.finishing

    pipeline.run()

    assert pipeline.recognizer.log == ["accept", "flush"]
    assert seen == [
        ("c1.", None, False),
        ("c1.", "<c1.>", False),
        # Closed only because the audio ended: `finishing` says so while they go out.
        ("from the recognizer.", None, True),
        ("from the recognizer.", "<from the recognizer.>", True),
        ("from the segmenter", None, True),
        ("from the segmenter", "<from the segmenter>", True),
    ]
    assert pipeline.finishing


def test_a_failure_while_finishing_is_logged_and_the_run_still_ends(caplog):
    class BrokenFlush(FakeRecognizer):
        def flush(self):
            raise RuntimeError("no more")

    out, ended = [], []
    pipeline = make_pipeline(
        [frame(1)], out, recognizer=BrokenFlush(), on_finished=lambda: ended.append(len(out))
    )

    with caplog.at_level(logging.ERROR, logger="livesubs.pipeline"):
        pipeline.run()

    assert [r.getMessage() for r in caplog.records] == ["Could not finish the last caption"]
    assert pipeline.failed_chunks == 0
    assert ended == [2]


def test_on_finished_is_called_even_when_the_run_fails():
    class BrokenSource(ListSource):
        def frames(self):
            yield frame(1)
            raise OSError("device unplugged")

    out, ended = [], []
    pipeline = make_pipeline(out=out, source=BrokenSource([]), on_finished=lambda: ended.append(len(out)))

    with pytest.raises(OSError, match="device unplugged"):
        pipeline.run()

    assert ended == [2]  # once, after the caption that did get through


# ---------------------------------------------------------------- the chunk queue

def test_the_chunk_queue_holds_200_chunks():
    assert make_pipeline()._chunk_q.maxsize == 200


def test_when_the_chunk_queue_is_full_the_oldest_chunk_goes_and_is_counted():
    pipeline = make_pipeline(chunk_queue_size=2)

    for i in range(5):
        pipeline._push_chunk(AudioChunk(b"\x00" * 3200, end=float(i)))  # 0.1 s each

    assert [c.end for c in pipeline._chunk_q.queue] == [3.0, 4.0]  # the two newest
    assert pipeline.dropped_chunks == 3
    assert pipeline.dropped_audio_s == pytest.approx(0.3)


def test_chunks_still_queued_when_the_capture_thread_ends_are_transcribed():
    out = []
    pipeline = make_pipeline(out=out)
    pipeline._chunk_q.put(AudioChunk(b"\x00" * 3200, end=1.0))
    pipeline._chunk_q.put(AudioChunk(b"\x00" * 3200, end=2.0))
    pipeline._capture_done.set()

    pipeline._worker_loop()  # returns by itself: nothing more can arrive

    assert [c.src for c in finished(out)] == ["c1.", "c2."]
    assert pipeline.recognizer.log == ["accept", "accept", "flush"]


# ---------------------------------------------------------------- on two threads

def test_the_two_threads_keep_their_names():
    seen = []
    pipeline = make_pipeline([frame(1), frame(2)], sinks=[lambda c: seen.append(threading.current_thread().name)])

    pipeline.start()
    assert [(t.name, t.daemon) for t in pipeline._threads] == [("audio-capture", True), ("transcribe", True)]
    pipeline.join(5)

    assert_ended(pipeline)
    assert pipeline.source.threads == ["audio-capture"]
    assert pipeline.recognizer.threads == ["transcribe", "transcribe"]
    assert seen == ["transcribe"] * 4


def test_a_source_that_ends_lets_join_return():
    out = []
    pipeline = make_pipeline([frame(n) for n in range(1, 7)], out, chunker=EveryN(2))

    pipeline.start()
    pipeline.join(5)

    assert_ended(pipeline)
    assert [c.src for c in finished(out)] == ["c1.", "c2.", "c3."]
    assert pipeline.capture_error is None
    assert pipeline._chunk_q.empty()


def test_stop_does_not_wait_and_both_threads_end_after_it():
    class Microphone:
        """Yields frames until stopped, and then takes its time to close, like a device."""

        def __init__(self):
            self.stopped = threading.Event()
            self.may_close = threading.Event()

        def frames(self):
            while not self.stopped.is_set():
                time.sleep(0.002)
                yield frame(1)
            self.may_close.wait(5)

        def stop(self):
            self.stopped.set()

    out = []
    pipeline = make_pipeline(out=out, source=Microphone())
    pipeline.start()
    deadline = time.monotonic() + 5.0
    while not out and time.monotonic() < deadline:
        time.sleep(0.002)
    assert out  # it is running

    pipeline.stop()

    # stop() has returned although the capture thread is still closing its device.
    capture, worker = pipeline._threads
    assert capture.is_alive() and worker.is_alive()
    pipeline.source.may_close.set()
    pipeline.join(5)
    assert_ended(pipeline)
    assert pipeline._chunk_q.empty()


def test_audio_handed_over_while_stopping_is_recognized_before_the_flush():
    class LateSource:
        """Like a microphone: after stop() it still hands over what it was holding."""

        def __init__(self):
            self.stopped = threading.Event()

        def frames(self):
            while not self.stopped.is_set():
                time.sleep(0.005)
                yield frame(1)
            for _ in range(3):
                time.sleep(0.02)
                yield frame(2)

        def stop(self):
            self.stopped.set()

    for _ in range(10):
        pipeline = make_pipeline(source=LateSource())
        pipeline.start()
        time.sleep(0.03)
        pipeline.stop()
        pipeline.join(5)

        assert_ended(pipeline)
        assert pipeline._chunk_q.empty()
        log = pipeline.recognizer.log
        assert log[-1] == "flush" and log.count("flush") == 1
        assert [c.pcm16[:1] for c in pipeline.recognizer.chunks[-3:]] == [b"\x02"] * 3


def test_an_error_in_the_capture_thread_is_reported_under_its_name_and_the_worker_still_ends(monkeypatch):
    class BrokenSource(ListSource):
        def frames(self):
            yield frame(1)
            raise OSError("could not open the microphone")

    reported = []
    monkeypatch.setattr(threading, "excepthook", lambda args: reported.append((args.thread.name, args.exc_value)))
    out, ended = [], []
    pipeline = make_pipeline(out=out, source=BrokenSource([]), on_finished=lambda: ended.append(len(out)))

    pipeline.start()
    pipeline.join(5)

    assert_ended(pipeline)
    assert isinstance(pipeline.capture_error, OSError)
    # Not swallowed: it is reported with its traceback, which the app's excepthook writes to the log.
    assert reported == [("audio-capture", pipeline.capture_error)]
    # The chunk that was cut before the error is still transcribed, and then the worker ends by itself.
    assert [c.src for c in finished(out)] == ["c1."]
    assert ended == [2]


def test_the_report_of_a_capture_error_shows_the_way_it_came(monkeypatch):
    class BrokenSource(ListSource):
        def frames(self):
            raise OSError("could not open the microphone")
            yield

    reported = []
    monkeypatch.setattr(
        threading,
        "excepthook",
        lambda args: reported.append([f.f_code.co_name for f, _ in traceback.walk_tb(args.exc_traceback)]),
    )
    pipeline = make_pipeline(source=BrokenSource([]))

    pipeline.start()
    pipeline.join(5)

    # What the log needs to say where the microphone failed: the pipeline's own frames, down to the source's.
    assert len(reported) == 1
    assert reported[0][-3:] == ["_capture_loop", "_chunks", "frames"]


def test_a_start_that_cannot_start_its_second_thread_does_not_leave_the_first_running(monkeypatch):
    class Endless(ListSource):
        def frames(self):
            while not self.stopped.is_set():
                time.sleep(0.002)
                yield frame(1)

    start_thread = threading.Thread.start

    def start_unless_transcribe(thread):
        if thread.name == "transcribe":
            raise RuntimeError("can't start new thread")
        start_thread(thread)

    monkeypatch.setattr(threading.Thread, "start", start_unless_transcribe)
    pipeline = make_pipeline(source=Endless([]))

    with pytest.raises(RuntimeError, match="can't start new thread"):
        pipeline.start()

    # The caller got the error and may drop the pipeline: nobody is left to stop the microphone.
    capture = pipeline._threads[0]
    assert capture.name == "audio-capture" and capture.ident is not None  # it had started
    capture.join(2)
    ended_by_itself = not capture.is_alive()
    pipeline.stop()  # so that a failure here does not leave the thread to the tests that follow
    assert ended_by_itself


def run_inline(pipeline):
    pipeline.run()


def run_threaded(pipeline):
    pipeline.start()
    pipeline.join(5)
    assert_ended(pipeline)


@pytest.fixture
def no_gc():
    """Without the cyclic collector: what is still alive after its last reference went is held by a cycle."""
    was_enabled = gc.isenabled()
    gc.disable()
    yield
    if was_enabled:
        gc.enable()


@pytest.mark.parametrize("run", [run_inline, run_threaded])
def test_a_pipeline_whose_capture_failed_is_freed_with_its_recognizer_when_it_is_dropped(run, monkeypatch, no_gc):
    class BrokenSource(ListSource):
        def frames(self):
            yield frame(1)
            raise OSError("could not open the microphone")

    monkeypatch.setattr(threading, "excepthook", lambda args: None)
    recognizer = FakeRecognizer()  # stands for the model: the largest thing a pipeline holds
    alive = weakref.ref(recognizer)
    pipeline = make_pipeline(source=BrokenSource([]), recognizer=recognizer)
    del recognizer

    if run is run_inline:
        try:
            run(pipeline)
        except OSError:
            pass
        else:
            pytest.fail("the inline run raises what the source raised")
    else:
        run(pipeline)
        assert isinstance(pipeline.capture_error, OSError)
    assert alive() is not None

    del pipeline  # Stop, in the app: the next Start loads another model

    assert alive() is None


def test_both_ways_of_running_give_the_same_captions():
    def captions(run):
        out = []
        tail = [Transcript(" tail.", 9.0, 0.0, 0.5, 9.5)]
        pipeline = make_pipeline(
            [frame(n) for n in range(1, 10)], out, chunker=EveryN(2), recognizer=FakeRecognizer(tail=tail)
        )
        run(pipeline)
        return out

    inline = captions(run_inline)

    assert [c.src for c in finished(inline)] == ["c1.", "c2.", "c3.", "c4.", "tail."]
    assert len(inline) == 10
    assert captions(run_threaded) == inline


@pytest.mark.parametrize("run", [run_inline, run_threaded])
def test_on_finished_is_called_once_after_the_last_caption(run):
    out, ended = [], []
    pipeline = make_pipeline(
        [frame(1), frame(2), frame(3)],
        out,
        recognizer=FakeRecognizer(tail=[Transcript(" tail.", 9.0, 0.0, 0.5, 9.5)]),
        on_finished=lambda: ended.append((len(out), threading.current_thread().name)),
    )

    run(pipeline)

    emitting_thread = "transcribe" if run is run_threaded else threading.current_thread().name
    assert ended == [(8, emitting_thread)]  # three chunks and the tail, two revisions each
    assert out[-1].src == "tail." and out[-1].complete
