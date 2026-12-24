"""Turning Whisper output into captions (AsrEngine._handle_chunk)."""
import logging
import queue
import threading
from collections import namedtuple

import pytest

from livesubs import asr_engine

Seg = namedtuple("Seg", "text start end words")
Word = namedtuple("Word", "word start end")

CHUNK = b"\x00\x00" * 16000  # one second of silence; the stub model ignores it
START = 100.0  # monotonic time at which the chunk began


class OneShotModel:
    """Mimics faster-whisper: transcribe() returns a generator that can be read once."""

    def __init__(self, segments):
        self.segments = segments
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return (seg for seg in self.segments), None


class EchoTranslator:
    def translate(self, text):
        return f"<{text}>"


def make_engine(segments, word_timestamps=False, language="en"):
    engine = object.__new__(asr_engine.AsrEngine)  # skip __init__: no model download, no microphone
    engine.model = OneShotModel(segments)
    engine.translator = EchoTranslator()
    engine.word_timestamps = word_timestamps
    engine.whisper_lang = language
    engine.output_q = queue.Queue()
    return engine


def captions(engine):
    out = []
    while not engine.output_q.empty():
        out.append(engine.output_q.get())
    return out


def words(*triples):
    return [Word(w, s, e) for w, s, e in triples]


def test_segments_become_captions_when_word_timestamps_are_off():
    # The default configuration. This used to emit nothing: the segment
    # generator was consumed by a first loop that looked for word timings.
    engine = make_engine([
        Seg(" Hello world.", 0.0, 0.9, None),
        Seg(" Second sentence.", 1.0, 2.0, None),
    ])

    engine._handle_chunk(CHUNK, START, START + 2.0)

    assert captions(engine) == [
        {"src": "Hello world.", "tgt": "<Hello world.>", "start": START + 0.0, "end": START + 0.9},
        {"src": "Second sentence.", "tgt": "<Second sentence.>", "start": START + 1.0, "end": START + 2.0},
    ]


def test_word_timestamps_split_captions_at_punctuation():
    engine = make_engine(
        [Seg(" Hello there, world.", 0.0, 1.2, words((" Hello", 0.0, 0.3), (" there,", 0.3, 0.6), (" world.", 0.7, 1.2)))],
        word_timestamps=True,
    )

    engine._handle_chunk(CHUNK, START, START + 1.2)

    got = captions(engine)
    assert [c["src"] for c in got] == ["Hello there,", "world."]
    assert (got[0]["start"], got[0]["end"]) == (START + 0.0, START + 0.6)
    assert (got[1]["start"], got[1]["end"]) == (START + 0.7, START + 1.2)


def test_word_timestamps_cap_a_caption_at_eight_words():
    ten = words(*[(f" w{i}", i * 0.1, i * 0.1 + 0.1) for i in range(10)])
    engine = make_engine([Seg("ignored", 0.0, 1.0, ten)], word_timestamps=True)

    engine._handle_chunk(CHUNK, START, START + 1.0)

    assert [c["src"] for c in captions(engine)] == ["w0 w1 w2 w3 w4 w5 w6 w7", "w8 w9"]


def test_a_segment_without_word_timings_is_not_dropped():
    # Word timestamps requested, but one segment came back without them.
    engine = make_engine(
        [
            Seg(" With words.", 0.0, 0.8, words((" With", 0.0, 0.3), (" words.", 0.3, 0.8))),
            Seg(" Without words.", 1.0, 1.9, []),
        ],
        word_timestamps=True,
    )

    engine._handle_chunk(CHUNK, START, START + 1.9)

    assert [c["src"] for c in captions(engine)] == ["With words.", "Without words."]


def test_blank_segments_produce_no_caption():
    engine = make_engine([Seg("   ", 0.0, 0.5, None), Seg("", 0.5, 1.0, None)])

    engine._handle_chunk(CHUNK, START, START + 1.0)

    assert captions(engine) == []


@pytest.mark.parametrize("word_timestamps", [False, True])
def test_transcribe_is_asked_for_the_configured_language_and_timestamps(word_timestamps):
    engine = make_engine([], word_timestamps=word_timestamps, language="ja")

    engine._handle_chunk(CHUNK, START, START + 1.0)

    (call,) = engine.model.calls
    assert call["language"] == "ja"
    assert call["word_timestamps"] is word_timestamps


def test_language_is_left_to_whisper_when_set_to_auto():
    engine = make_engine([], language=None)

    engine._handle_chunk(CHUNK, START, START + 1.0)

    assert "language" not in engine.model.calls[0]


def test_a_failing_chunk_is_logged_and_the_next_one_still_handled(caplog):
    class FailsOnce(OneShotModel):
        def transcribe(self, audio, **kwargs):
            if not self.calls:
                self.calls.append(kwargs)
                raise RuntimeError("decoder blew up")
            return super().transcribe(audio, **kwargs)

    engine = make_engine([Seg(" Still works.", 0.0, 0.5, None)])
    engine.model = FailsOnce(engine.model.segments)
    engine.chunk_q = queue.Queue()
    engine.chunk_q.put((CHUNK, START, START + 1.0))
    engine.chunk_q.put((CHUNK, START + 1.0, START + 2.0))
    engine._stop = threading.Event()
    engine._stop.set()  # drain what is queued, then return

    with caplog.at_level(logging.ERROR, logger="livesubs.asr_engine"):
        engine._translate_loop()

    assert [c["src"] for c in captions(engine)] == ["Still works."]
    assert "Could not transcribe an audio chunk" in caplog.text
    assert "decoder blew up" in caplog.text  # the traceback is kept
