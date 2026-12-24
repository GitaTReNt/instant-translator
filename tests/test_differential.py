"""The old AsrEngine against the new recognizer + segmenter + pipeline, on the same input.

Temporary: it proves that the split changes nothing, and is deleted together with asr_engine.py.
"""
import queue
import random
import sys
import threading
import time
import types
from collections import namedtuple

import numpy as np
import pytest

from livesubs import asr_engine, engine
from livesubs.events import AudioChunk
from livesubs.pipeline import Pipeline
from livesubs.recognizer import WhisperRecognizer
from livesubs.segmenter import WordGroupSegmenter
from livesubs.settings import DEFAULTS
from livesubs.vad import EnergyVadChunker

Seg = namedtuple("Seg", "text start end words")
Word = namedtuple("Word", "word start end")
TOKENS = [" hello", " world", " there,", " yes.", "!", " 你好。", " and", " so:", "  ", "", " well;", " ok?", "，", " a", " b"]


class OneShotModel:
    """Mimics faster-whisper: transcribe() returns a generator that can be read once."""

    def __init__(self, segments):
        self.segments = segments
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((len(audio), kwargs))
        return (s for s in self.segments), None


class RecordingTranslator:
    src = "EN"
    lang = "ZH"

    def __init__(self):
        self.log = []

    def translate(self, text, context=""):
        self.log.append(text)
        return f"<{text}>"


def old_engine(model, translator, word_timestamps, language):
    eng = object.__new__(asr_engine.AsrEngine)  # skip __init__: no model download, no microphone
    eng.model = model
    eng.translator = translator
    eng.word_timestamps = word_timestamps
    eng.whisper_lang = language
    eng.output_q = queue.Queue()
    return eng


def new_pipeline(model, translator, word_timestamps, language, sinks):
    return Pipeline(
        source=None,
        chunker=None,
        recognizer=WhisperRecognizer(model, language, word_timestamps),
        segmenter=WordGroupSegmenter(),
        translator=translator,
        sinks=sinks,
    )


def drain(q):
    out = []
    while not q.empty():
        out.append(q.get())
    return out


def as_dicts(revisions):
    """The complete revisions as the dicts the old engine put on its queue."""
    done = [c for c in revisions if c.complete]
    assert len(revisions) == 2 * len(done)  # every caption once without and once with its translation
    return [{"src": c.src, "tgt": c.tgt, "start": c.start, "end": c.end} for c in done]


# ------------------------------------------------------ 1. random chunks

def random_segments(rng):
    segs = []
    t = 0.0
    for _ in range(rng.randint(0, 5)):
        kind = rng.random()
        if kind < 0.15:
            segs.append(Seg(rng.choice(["", "   ", None]), t, t + 0.5, rng.choice([None, []])))
            t += 0.5
            continue
        n = rng.randint(1, 20)
        ws = []
        start = t
        for _ in range(n):
            gap = rng.choice([0.0, 0.0, 0.05, 0.3, 0.5, 0.51, 0.8])
            dur = rng.choice([0.0, 0.1, 0.25])
            ws_start = t + gap
            ws_end = ws_start + dur
            tok = rng.choice(TOKENS)
            # falsy quirks: zero and missing times
            s_val = rng.choice([ws_start] * 8 + [None, 0.0])
            e_val = rng.choice([ws_end] * 8 + [None, 0.0])
            ws.append(Word(tok, s_val, e_val))
            t = ws_end
        text = "".join(w.word for w in ws)
        with_words = kind > 0.5
        segs.append(Seg(" " + text, start, t, ws if with_words else rng.choice([None, []])))
    return segs


def old_run(segments, word_timestamps, language, pcm, start, end):
    eng = old_engine(OneShotModel(segments), RecordingTranslator(), word_timestamps, language)
    eng._handle_chunk(pcm, start, end)
    return drain(eng.output_q), eng.model.calls, eng.translator.log


def new_run(segments, word_timestamps, language, pcm, end):
    model, translator, out = OneShotModel(segments), RecordingTranslator(), []
    pipeline = new_pipeline(model, translator, word_timestamps, language, [out.append])
    pipeline._handle_chunk(AudioChunk(pcm, end=end))
    assert pipeline.failed_chunks == 0
    return as_dicts(out), model.calls, translator.log


def test_random_chunks_give_identical_captions_transcribe_arguments_and_translator_calls():
    rng = random.Random(20261224)
    with_captions = 0
    for _ in range(5000):
        segs = random_segments(rng)
        pcm = b"\x00\x00" * rng.randint(1, 16000 * 3)
        end = rng.uniform(1000.0, 90000.0)
        start = end - len(pcm) / 2 / 16000  # exactly what the old _audio_loop computes
        word_timestamps = rng.random() < 0.5
        language = rng.choice(["en", "ja", None])

        old = old_run(segs, word_timestamps, language, pcm, start, end)
        new = new_run(segs, word_timestamps, language, pcm, end)

        assert old == new  # caption dicts to the last bit, transcribe() calls, the texts sent for translation
        with_captions += bool(old[0])
    assert with_captions > 3000  # most of the random chunks do say something


# ------------------------------------ 2. decoding and translating take turns

def test_decoding_and_translating_alternate_in_the_same_order():
    def run(handle):
        order = []

        class LazyModel:
            def transcribe(self, audio, **kwargs):
                def decode():
                    for i in range(3):
                        order.append(f"decode{i}")
                        yield Seg(f" s{i}.", float(i), i + 0.5, None)

                return decode(), None

        class Translator:
            def translate(self, text, context=""):
                order.append(f"translate {text}")
                return text

        handle(LazyModel(), Translator())
        return order

    pcm = b"\x00\x00" * 16000

    old = run(lambda model, tr: old_engine(model, tr, False, "en")._handle_chunk(pcm, 49.0, 50.0))
    new = run(lambda model, tr: new_pipeline(model, tr, False, "en", [])._handle_chunk(AudioChunk(pcm, end=50.0)))

    assert old == ["decode0", "translate s0.", "decode1", "translate s1.", "decode2", "translate s2."]
    assert new == old


# ---------------------------- 3. end to end: fake microphone, fake model, real threads

def synthetic_signal():
    """Three bursts of noise between stretches of near silence: 9.9 s, float32, as PortAudio delivers it."""
    rng = np.random.default_rng(1)
    parts = [(0.001, 1200), (0.1, 1500), (0.001, 1300), (0.1, 1200), (0.001, 1500), (0.1, 2000), (0.001, 1200)]
    samples = np.concatenate([rng.normal(0, amplitude, ms * 16) for amplitude, ms in parts])
    return np.clip(samples, -1, 1).astype(np.float32)


SIGNAL = synthetic_signal()
BLOCK = 400  # not the 320 the stream is opened with, so the re-framing has work to do


def utterances_in_the_signal(min_chunk_ms, max_sil_ms, thresh_mult):
    """How many chunks the VAD cuts from SIGNAL, worked out without either engine."""
    pcm = (np.clip(SIGNAL, -1.0, 1.0) * 32768.0).astype(np.int16).tobytes()
    vad = EnergyVadChunker(16000, 20, min_chunk_ms, max_sil_ms, thresh_mult)
    return sum(1 for i in range(0, len(pcm) - 639, 640) if vad.process(pcm[i:i + 640]))


class FakeInputStream:
    """Stands in for sounddevice.InputStream: plays SIGNAL into the callback from a thread of its own."""

    opened = []

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.opened_on = self.closed_on = None
        self.feeder = threading.Thread(target=self._feed, daemon=True, name="fake-portaudio")
        FakeInputStream.opened.append(self)

    def _feed(self):
        callback = self.kwargs["callback"]
        for i in range(0, len(SIGNAL) - BLOCK + 1, BLOCK):
            callback(SIGNAL[i:i + BLOCK].reshape(-1, 1), BLOCK, None, None)

    def __enter__(self):
        self.opened_on = threading.current_thread().name
        self.feeder.start()
        return self

    def __exit__(self, *exc):
        self.closed_on = threading.current_thread().name


class FakeWhisperModel:
    def __init__(self, name, **kwargs):
        self.loaded_with = (name, kwargs)
        self.calls = []

    def transcribe(self, audio, **kwargs):
        self.calls.append((len(audio), kwargs))
        if "vad_filter" not in kwargs:  # the warm-up call
            return iter(()), None
        n = len(self.calls)
        # Like the real model: word timings only when they were asked for.
        words = [Word(" Utterance", 0.2, 0.4), Word(f" {n}", 0.4, 0.5), Word(" part", 1.2, 1.3), Word(" one.", 1.3, 1.5)]
        segments = [
            Seg(f" Utterance {n} part one.", 0.2, 0.9, words if kwargs["word_timestamps"] else None),
            Seg(f" Utterance {n} part two.", 1.6, 2.0, None),
        ]
        return (s for s in segments), None


def wait_for(items, q):
    """Wait until the queue holds that many items; give up after 5 s and let the assertions report it."""
    deadline = time.monotonic() + 5.0
    while q.qsize() < items and time.monotonic() < deadline:
        time.sleep(0.005)


def wait_for_threads_to_end(names=("audio-capture", "transcribe", "asr-engine", "fake-portaudio")):
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        alive = [t.name for t in threading.enumerate() if t.name in names]
        if not alive:
            break
        time.sleep(0.005)
    return alive


@pytest.mark.parametrize("word_timestamps", [False, True])
def test_the_old_engine_and_the_new_pipeline_agree_end_to_end(monkeypatch, word_timestamps):
    fake_sounddevice = types.ModuleType("sounddevice")
    fake_sounddevice.InputStream = FakeInputStream
    fake_whisper = types.ModuleType("faster_whisper")
    fake_whisper.WhisperModel = FakeWhisperModel
    # The old engine took both names at import time; the new modules import them when a pipeline is built.
    monkeypatch.setattr(asr_engine, "sd", fake_sounddevice)
    monkeypatch.setattr(asr_engine, "WhisperModel", FakeWhisperModel)
    monkeypatch.setitem(sys.modules, "sounddevice", fake_sounddevice)
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_whisper)
    monkeypatch.setattr(asr_engine, "build_translator", lambda **kwargs: RecordingTranslator())
    monkeypatch.setattr(engine, "build_translator", lambda **kwargs: RecordingTranslator())
    monkeypatch.setattr(FakeInputStream, "opened", [])

    config = engine.engine_config_from_settings(dict(DEFAULTS, low_power_mode=False, word_timestamps=word_timestamps))
    utterances = utterances_in_the_signal(config.min_chunk_ms, config.max_sil_ms, config.vad_thresh_mult)
    assert utterances == 3
    # Per utterance: with word timings the first segment splits in two (a pause, then a full stop); the second has none.
    expected = utterances * (3 if word_timestamps else 2)

    old_q = queue.Queue()
    old = asr_engine.AsrEngine(
        output_q=old_q,
        deepl_key=config.deepl_key,
        source_lang=config.source_lang,
        target_lang=config.target_lang,
        model_name=config.model_name,
        device=config.device,
        compute_type=config.compute_type,
        cpu_threads=config.cpu_threads,
        word_timestamps=config.word_timestamps,
        min_chunk_ms=config.min_chunk_ms,
        max_sil_ms=config.max_sil_ms,
        vad_thresh_mult=config.vad_thresh_mult,
        api_base=config.deepl_api_base,
        translator_provider=config.translator_provider,
        libre_api_base=config.libre_api_base,
        libre_key=config.libre_key,
    )
    old.start()
    wait_for(expected, old_q)
    old.stop()
    assert wait_for_threads_to_end() == []
    old_captions = drain(old_q)

    new_q = queue.Queue()
    new = engine.build_pipeline(config, [new_q.put])
    new.start()
    wait_for(2 * expected, new_q)
    new.stop()
    new.join(5)
    assert wait_for_threads_to_end() == []
    new_captions = as_dicts(drain(new_q))

    assert len(old_captions) == expected
    # The same audio reached the model in the same pieces, with the same arguments, warm-up included.
    assert old.model.loaded_with == new.recognizer.model.loaded_with
    assert new.recognizer.model.calls == old.model.calls
    assert len(old.model.calls) == 1 + utterances
    assert [c["src"] for c in new_captions] == [c["src"] for c in old_captions]
    assert [c["tgt"] for c in new_captions] == [c["tgt"] for c in old_captions]
    assert new.translator.log == old.translator.log
    # The two runs happened at different times, so the stamps differ; what each caption spans does not.
    old_spans = [c["end"] - c["start"] for c in old_captions]
    assert [c["end"] - c["start"] for c in new_captions] == pytest.approx(old_spans, abs=1e-6)
    per_utterance = [1.1, 0.2, 0.4] if word_timestamps else [0.7, 0.4]
    assert old_spans == pytest.approx(per_utterance * utterances, abs=1e-6)
    assert (new.failed_chunks, new.dropped_chunks, new.capture_error) == (0, 0, None)

    old_stream, new_stream = FakeInputStream.opened
    assert old_stream.kwargs == dict(new_stream.kwargs, callback=old._audio_cb)
    assert new_stream.kwargs["callback"] == new.source._audio_cb
    assert (old_stream.opened_on, old_stream.closed_on) == ("audio-capture", "audio-capture")
    assert (new_stream.opened_on, new_stream.closed_on) == ("audio-capture", "audio-capture")
