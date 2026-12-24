"""Turning Whisper output into captions (WhisperRecognizer + WordGroupSegmenter + Pipeline._handle_chunk)."""
import logging
from collections import namedtuple

import pytest

from livesubs.events import AudioChunk
from livesubs.pipeline import Pipeline
from livesubs.recognizer import WhisperRecognizer
from livesubs.segmenter import WordGroupSegmenter

Seg = namedtuple("Seg", "text start end words")
Word = namedtuple("Word", "word start end")

CHUNK = b"\x00\x00" * 16000  # one second of silence; the stub model ignores it
START = 100.0  # clock time at which the chunk began


class OneShotModel:
    """Mimics faster-whisper: transcribe() returns a generator that can be read once."""

    def __init__(self, segments):
        self.segments = segments
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append(kwargs)
        return (seg for seg in self.segments), None


class EchoTranslator:
    def translate(self, text, context=""):
        return f"<{text}>"


def make_pipeline(segments, word_timestamps=False, language="en"):
    out = []
    pipeline = Pipeline(  # no source and no chunker: the tests hand it chunks directly
        source=None,
        chunker=None,
        recognizer=WhisperRecognizer(OneShotModel(segments), language, word_timestamps),
        segmenter=WordGroupSegmenter(),
        translator=EchoTranslator(),
        sinks=[out.append],
    )
    return pipeline, out


def captions(out):
    """What ends up on screen and in the files: the complete revisions, as the four values the tests compare."""
    return [{"src": c.src, "tgt": c.tgt, "start": c.start, "end": c.end} for c in out if c.complete]


def words(*triples):
    return [Word(w, s, e) for w, s, e in triples]


def test_segments_become_captions_when_word_timestamps_are_off():
    # The default configuration. This used to emit nothing: the segment
    # generator was consumed by a first loop that looked for word timings.
    pipeline, out = make_pipeline([
        Seg(" Hello world.", 0.0, 0.9, None),
        Seg(" Second sentence.", 1.0, 2.0, None),
    ])

    pipeline._handle_chunk(AudioChunk(CHUNK, end=START + 1.0))

    assert captions(out) == [
        {"src": "Hello world.", "tgt": "<Hello world.>", "start": START + 0.0, "end": START + 0.9},
        {"src": "Second sentence.", "tgt": "<Second sentence.>", "start": START + 1.0, "end": START + 2.0},
    ]


def test_word_timestamps_split_captions_at_punctuation():
    pipeline, out = make_pipeline(
        [Seg(" Hello there, world.", 0.0, 1.2, words((" Hello", 0.0, 0.3), (" there,", 0.3, 0.6), (" world.", 0.7, 1.2)))],
        word_timestamps=True,
    )

    pipeline._handle_chunk(AudioChunk(CHUNK, end=START + 1.0))

    got = captions(out)
    assert [c["src"] for c in got] == ["Hello there,", "world."]
    assert (got[0]["start"], got[0]["end"]) == (START + 0.0, START + 0.6)
    assert (got[1]["start"], got[1]["end"]) == (START + 0.7, START + 1.2)


def test_word_timestamps_cap_a_caption_at_eight_words():
    ten = words(*[(f" w{i}", i * 0.1, i * 0.1 + 0.1) for i in range(10)])
    pipeline, out = make_pipeline([Seg("ignored", 0.0, 1.0, ten)], word_timestamps=True)

    pipeline._handle_chunk(AudioChunk(CHUNK, end=START + 1.0))

    assert [c["src"] for c in captions(out)] == ["w0 w1 w2 w3 w4 w5 w6 w7", "w8 w9"]


def test_a_segment_without_word_timings_is_not_dropped():
    # Word timestamps requested, but one segment came back without them.
    pipeline, out = make_pipeline(
        [
            Seg(" With words.", 0.0, 0.8, words((" With", 0.0, 0.3), (" words.", 0.3, 0.8))),
            Seg(" Without words.", 1.0, 1.9, []),
        ],
        word_timestamps=True,
    )

    pipeline._handle_chunk(AudioChunk(CHUNK, end=START + 1.0))

    assert [c["src"] for c in captions(out)] == ["With words.", "Without words."]


def test_blank_segments_produce_no_caption():
    pipeline, out = make_pipeline([Seg("   ", 0.0, 0.5, None), Seg("", 0.5, 1.0, None)])

    pipeline._handle_chunk(AudioChunk(CHUNK, end=START + 1.0))

    assert captions(out) == []


@pytest.mark.parametrize("word_timestamps", [False, True])
def test_transcribe_is_asked_for_the_configured_language_and_timestamps(word_timestamps):
    pipeline, _ = make_pipeline([], word_timestamps=word_timestamps, language="ja")

    pipeline._handle_chunk(AudioChunk(CHUNK, end=START + 1.0))

    (call,) = pipeline.recognizer.model.calls
    assert call["language"] == "ja"
    assert call["word_timestamps"] is word_timestamps


def test_language_is_left_to_whisper_when_set_to_auto():
    pipeline, _ = make_pipeline([], language=None)

    pipeline._handle_chunk(AudioChunk(CHUNK, end=START + 1.0))

    assert "language" not in pipeline.recognizer.model.calls[0]


def test_a_failing_chunk_is_logged_and_the_next_one_still_handled(caplog):
    class FailsOnce(OneShotModel):
        def transcribe(self, audio, **kwargs):
            if not self.calls:
                self.calls.append(kwargs)
                raise RuntimeError("decoder blew up")
            return super().transcribe(audio, **kwargs)

    pipeline, out = make_pipeline([Seg(" Still works.", 0.0, 0.5, None)])
    pipeline.recognizer.model = FailsOnce(pipeline.recognizer.model.segments)
    pipeline._chunk_q.put(AudioChunk(CHUNK, end=START + 1.0))
    pipeline._chunk_q.put(AudioChunk(CHUNK, end=START + 2.0))
    pipeline._capture_done.set()  # drain what is queued, then return

    with caplog.at_level(logging.ERROR, logger="livesubs.pipeline"):
        pipeline._worker_loop()

    assert [c["src"] for c in captions(out)] == ["Still works."]
    assert "Could not transcribe an audio chunk" in caplog.text
    assert "decoder blew up" in caplog.text  # the traceback is kept
