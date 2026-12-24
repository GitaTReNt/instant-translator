"""WhisperRecognizer and load_whisper, with stand-ins for the model and for the faster_whisper package."""
import logging
import os
import sys
import types
from collections import namedtuple

import numpy as np
import pytest

from livesubs.events import AudioChunk, Word
from livesubs.recognizer import WhisperRecognizer, load_whisper

Seg = namedtuple("Seg", "text start end words")
W = namedtuple("W", "word start end")  # faster-whisper's word: the text is called `word`

CHUNK = b"\x00\x00" * 16000  # one second of silence; the stand-in models ignore it
END = 101.0  # clock time at which the chunk ended, so it began at 100.0


class LazyModel:
    """Mimics faster-whisper: transcribe() returns a generator that decodes a segment only when asked."""

    def __init__(self, segments):
        self.segments = segments
        self.calls = []
        self.decoded = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((audio, kwargs))

        def decode():
            for seg in self.segments:
                self.decoded.append(seg.text)
                yield seg

        return decode(), None


def recognizer(segments, language="en", word_timestamps=False):
    return WhisperRecognizer(LazyModel(segments), language, word_timestamps)


def test_accept_decodes_a_segment_only_when_it_is_asked_for():
    rec = recognizer([Seg(" One.", 0.0, 0.5, None), Seg(" Two.", 0.5, 1.0, None)])

    transcripts = rec.accept(AudioChunk(CHUNK, end=END))
    assert rec.model.calls == []  # nothing happens before the caller starts to iterate

    assert next(transcripts).text == " One."
    assert len(rec.model.calls) == 1
    assert rec.model.decoded == [" One."]  # the second segment waits until the first has been handled

    assert next(transcripts).text == " Two."
    assert rec.model.decoded == [" One.", " Two."]
    assert list(transcripts) == []
    assert len(rec.model.calls) == 1


def test_the_model_gets_the_samples_scaled_to_floats_and_the_cheapest_decoding_options():
    pcm16 = np.array([-32768, 0, 16384, 32767], dtype=np.int16).tobytes()

    for rec, expected in [
        (recognizer([], language="en"), {"word_timestamps": False, "language": "en"}),
        (recognizer([], language="ja", word_timestamps=True), {"word_timestamps": True, "language": "ja"}),
        (recognizer([], language=None), {"word_timestamps": False}),  # no language: Whisper detects it
        (recognizer([], language=""), {"word_timestamps": False}),
    ]:
        assert list(rec.accept(AudioChunk(pcm16, end=END))) == []

        ((samples, kwargs),) = rec.model.calls
        # Whisper wants float32 between -1 and 1; int16 full scale is 32768.
        assert samples.dtype == np.float32
        assert samples.tolist() == [-1.0, 0.0, 0.5, 32767 / 32768]
        # All of it: a wider beam, the model's own voice detection or conditioning on earlier text
        # would each change the captions or the CPU load without any other test noticing.
        assert kwargs == {
            "beam_size": 1,
            "vad_filter": False,
            "condition_on_previous_text": False,
            **expected,
        }


def test_transcripts_are_anchored_to_the_chunk_and_keep_the_models_relative_times():
    rec = recognizer([Seg(" Hello.", 0.25, 0.75, None), Seg(None, None, 0.5, None)])

    first, second = rec.accept(AudioChunk(CHUNK, end=END))

    assert (first.origin, first.audio_end) == (100.0, END)
    assert (first.start, first.end) == (0.25, 0.75)  # seconds after origin, not clock times
    assert first.text == " Hello."  # as the model gave it; trimming is the segmenter's business
    assert first.final
    assert first.words == ()
    # A segment without a text or a start time still comes out well-formed.
    assert (second.text, second.start, second.end) == ("", 0.0, 0.5)
    assert (second.origin, second.audio_end) == (100.0, END)


def test_word_timings_are_carried_over_untouched():
    rec = recognizer(
        [
            Seg(" Hi there.", 0.0, 1.0, [W(" Hi", 0.0, 0.25), W(" there.", None, 1.0), W(" ", 1.0, None)]),
            Seg(" No words.", 1.0, 2.0, []),
        ],
        word_timestamps=True,
    )

    first, second = rec.accept(AudioChunk(CHUNK, end=END))

    # No stripping, no conversion: 0.0 and None stay what they are.
    assert first.words == (Word(" Hi", 0.0, 0.25), Word(" there.", None, 1.0), Word(" ", 1.0, None))
    assert second.words == ()


def test_flush_yields_nothing():
    rec = recognizer([Seg(" One.", 0.0, 0.5, None)])
    list(rec.accept(AudioChunk(CHUNK, end=END)))

    assert list(rec.flush()) == []
    assert len(rec.model.calls) == 1


# ---------------------------------------------------------------- load_whisper

@pytest.fixture
def whisper_models(monkeypatch):
    """Install a fake faster_whisper package; return the list of models it was asked to load."""
    loaded = []

    class FakeWhisperModel:
        def __init__(self, name, **kwargs):
            self.name = name
            self.kwargs = kwargs
            self.calls = []
            loaded.append(self)

        def transcribe(self, audio, **kwargs):
            self.calls.append((audio, kwargs))
            return iter(()), None

    fake = types.ModuleType("faster_whisper")
    fake.WhisperModel = FakeWhisperModel
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    return loaded


def load(**overrides):
    kwargs = {
        "model_name": "tiny.en",
        "source_lang": "EN",
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": 2,
        "word_timestamps": False,
    }
    kwargs.update(overrides)
    return load_whisper(**kwargs)


def test_an_english_only_model_is_swapped_when_the_source_is_another_language(whisper_models):
    japanese = load(source_lang="JA")
    english = load(source_lang="EN")
    auto = load(source_lang="AUTO")
    multilingual = load(source_lang="JA", model_name="small")

    assert [m.name for m in whisper_models] == ["tiny", "tiny.en", "tiny.en", "small"]
    assert [r.model for r in (japanese, english, auto, multilingual)] == whisper_models
    assert (japanese.language, english.language) == ("ja", "en")
    assert auto.language is None  # Whisper detects the language itself


def test_the_cpu_thread_count_is_chosen_when_unset_and_left_out_off_the_cpu(whisper_models, monkeypatch):
    def threads_for(cpu_count, **overrides):
        monkeypatch.setattr(os, "cpu_count", lambda: cpu_count)
        load(**overrides)
        return whisper_models[-1].kwargs.get("cpu_threads")

    # Half the cores, at least 1 and at most 4.
    assert threads_for(16, cpu_threads=0) == 4
    assert threads_for(6, cpu_threads=0) == 3
    assert threads_for(1, cpu_threads=0) == 1
    assert threads_for(None, cpu_threads=0) == 2  # the core count is unknown
    assert threads_for(16, cpu_threads=-1) == 4
    assert threads_for(16, cpu_threads=None) == 4
    assert threads_for(16, cpu_threads=3) == 3  # a number the user set is used as it is
    assert threads_for(16, cpu_threads=0, device="CPU") == 4

    load(device="cuda", compute_type="float16", cpu_threads=0)
    assert whisper_models[-1].kwargs == {"device": "cuda", "compute_type": "float16", "num_workers": 1}


def test_the_model_is_called_once_with_a_second_of_silence_after_loading(whisper_models):
    load(source_lang="JA")
    load(source_lang="AUTO")

    for model, expected in zip(whisper_models, [{"beam_size": 1, "language": "ja"}, {"beam_size": 1}], strict=True):
        ((audio, kwargs),) = model.calls
        assert kwargs == expected
        assert audio.dtype == np.float32
        assert audio.shape == (16000,)
        assert not audio.any()


def test_loading_is_logged_with_the_model_and_its_arguments(whisper_models, caplog):
    with caplog.at_level(logging.INFO, logger="livesubs.recognizer"):
        load(source_lang="JA", cpu_threads=2, word_timestamps=True)
        load(source_lang="AUTO", device="cuda", compute_type="float16")

    assert [r.getMessage() for r in caplog.records if r.name == "livesubs.recognizer"] == [
        "Loading Whisper model tiny (device=cpu, compute_type=int8, num_workers=1, cpu_threads=2)"
        " for language ja, word timestamps on",
        "Loading Whisper model tiny.en (device=cuda, compute_type=float16, num_workers=1)"
        " for language auto, word timestamps off",
    ]


def test_the_recognizer_records_what_was_really_loaded(whisper_models, monkeypatch):
    monkeypatch.setattr(os, "cpu_count", lambda: 8)

    rec = load(model_name="tiny.en", source_lang="JA", cpu_threads=0, word_timestamps=True)

    (model,) = whisper_models
    assert rec.model is model
    assert rec.word_timestamps is True
    # After the model swap and the thread rule, not what was asked for.
    assert rec.options == {
        "model": "tiny",
        "device": "cpu",
        "compute_type": "int8",
        "num_workers": 1,
        "cpu_threads": 4,
        "language": "ja",
    }
    assert rec.options == {"model": model.name, **model.kwargs, "language": "ja"}
    assert load(source_lang="AUTO").options["language"] == "auto"


def test_loading_fails_with_import_error_when_faster_whisper_is_missing():
    # No fake installed: this is the autouse fixture in conftest.py at work.
    with pytest.raises(ImportError):
        load()
