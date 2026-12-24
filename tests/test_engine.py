"""From saved settings to an assembled pipeline: the rules, and what build_pipeline hands to each part."""
import logging

import pytest

from livesubs import engine
from livesubs.clock import MonotonicClock, SimClock
from livesubs.engine import EngineConfig, build_pipeline, engine_config_from_settings
from livesubs.pipeline import Pipeline
from livesubs.segmenter import WordGroupSegmenter
from livesubs.settings import DEFAULTS
from livesubs.translators import MyMemoryClient
from livesubs.vad import EnergyVadChunker


def config_for(**changes):
    return engine_config_from_settings(dict(DEFAULTS, **changes))


# ------------------------------------------------- engine_config_from_settings

def test_the_default_settings_run_in_low_power_mode():
    assert engine_config_from_settings(DEFAULTS) == EngineConfig(
        source_lang="EN",
        target_lang="ZH",
        model_name="tiny.en",
        device="cpu",
        compute_type="int8",
        cpu_threads=2,
        word_timestamps=False,
        min_chunk_ms=900,  # raised from 600
        max_sil_ms=450,  # raised from 350
        vad_thresh_mult=2.5,
        translator_provider="deepl",
        deepl_api_base="https://api.deepl.com",
        libre_api_base="http://127.0.0.1:5000",
        deepl_key="",
        libre_key="",
    )


def test_low_power_mode_only_ever_raises_the_two_vad_times_and_turns_word_timestamps_off():
    low = config_for(min_chunk_ms=1200, max_sil_ms=800, word_timestamps=True)
    assert (low.min_chunk_ms, low.max_sil_ms, low.word_timestamps) == (1200, 800, False)

    low = config_for(min_chunk_ms=300, max_sil_ms=200)
    assert (low.min_chunk_ms, low.max_sil_ms) == (900, 450)


def test_without_low_power_mode_the_users_values_are_kept():
    config = config_for(
        low_power_mode=False, model_name="base.en", min_chunk_ms=300, max_sil_ms=200, word_timestamps=True
    )

    assert config.model_name == "base.en"
    assert (config.min_chunk_ms, config.max_sil_ms) == (300, 200)
    assert config.word_timestamps is True


def test_low_power_mode_replaces_the_base_models_with_the_tiny_ones():
    assert config_for(model_name="base.en").model_name == "tiny.en"
    assert config_for(model_name="base", source_lang="JA").model_name == "tiny"
    # Anything larger was chosen on purpose and stays.
    assert config_for(model_name="small.en").model_name == "small.en"
    assert config_for(model_name="medium").model_name == "medium"


def test_automatic_language_detection_needs_a_multilingual_model():
    assert config_for(source_lang="AUTO", model_name="small.en").model_name == "small"
    assert config_for(source_lang="AUTO", model_name="tiny.en", low_power_mode=False).model_name == "tiny"
    # Both rules, in order: base.en -> tiny.en (low power) -> tiny (AUTO).
    assert config_for(source_lang="AUTO", model_name="base.en").model_name == "tiny"
    # A set language keeps the English-only model here; load_whisper swaps it if the language is not English.
    assert config_for(source_lang="JA", model_name="small.en").model_name == "small.en"


def test_an_automatic_thread_count_becomes_two_in_low_power_mode_only():
    assert config_for(cpu_threads=0).cpu_threads == 2
    assert config_for(cpu_threads=-1).cpu_threads == 2
    assert config_for(cpu_threads=4).cpu_threads == 4
    assert config_for(cpu_threads=0, low_power_mode=False).cpu_threads == 0  # left for load_whisper to choose


def test_the_deepl_endpoint_follows_the_key():
    assert config_for(deepl_key="abc:fx").deepl_api_base == "https://api-free.deepl.com"
    assert config_for(deepl_key="abc").deepl_api_base == "https://api.deepl.com"
    assert config_for(deepl_key="").deepl_api_base == "https://api.deepl.com"


def test_keys_missing_from_the_settings_fall_back_to_fixed_values():
    expected = {
        "source_lang": "EN",
        "target_lang": "ZH",
        "model_name": "tiny.en",
        "device": "cpu",
        "compute_type": "int8",
        "cpu_threads": 2,
        "word_timestamps": False,
        "min_chunk_ms": 600,
        "max_sil_ms": 350,
        "vad_thresh_mult": 2.5,
        "translator_provider": "deepl",
        "deepl_api_base": "https://api.deepl.com",
        "libre_api_base": "http://127.0.0.1:5000",
        "deepl_key": "",
        "libre_key": "",
    }
    assert vars(engine_config_from_settings({"low_power_mode": False})) == expected
    # Low power is itself the fallback.
    assert vars(engine_config_from_settings({})) == dict(expected, min_chunk_ms=900, max_sil_ms=450)


def test_a_config_can_be_printed_without_showing_a_key():
    config = config_for(deepl_key="deepl-secret:fx", libre_key="libre-secret")

    assert (config.deepl_key, config.libre_key) == ("deepl-secret:fx", "libre-secret")
    shown = repr(config) + str(config)
    assert "secret" not in shown
    assert "deepl_key" not in shown and "libre_key" not in shown
    assert "api-free.deepl.com" in shown  # the rest is there


# -------------------------------------------------------------- build_pipeline

class FakeSource:
    def frames(self):
        return iter(())

    def stop(self):
        pass


class FakeRecognizer:
    def accept(self, audio):
        return iter(())

    def flush(self):
        return iter(())


class FakeTranslator:
    def translate(self, text, context=""):
        return text


def test_build_pipeline_puts_the_given_parts_and_its_own_chunker_and_segmenter_together(caplog):
    source, recognizer = FakeSource(), FakeRecognizer()
    translator = MyMemoryClient(target_lang="ZH", source_lang="EN")
    clock = SimClock(timer=lambda: 0.0)
    sinks = [[].append, [].append]

    def on_finished():
        pass

    with caplog.at_level(logging.INFO, logger="livesubs.engine"):
        pipeline = build_pipeline(
            config_for(min_chunk_ms=1000, max_sil_ms=500, vad_thresh_mult=3.0),
            sinks,
            source=source,
            recognizer=recognizer,
            translator=translator,
            clock=clock,
            on_finished=on_finished,
        )

    assert type(pipeline) is Pipeline
    assert (pipeline.source, pipeline.recognizer, pipeline.translator) == (source, recognizer, translator)
    assert pipeline.sinks == sinks
    assert pipeline.clock is clock
    assert pipeline.on_finished is on_finished
    assert type(pipeline.segmenter) is WordGroupSegmenter
    chunker = pipeline.chunker
    assert type(chunker) is EnergyVadChunker
    assert (chunker.sr, chunker.frame_ms) == (16000, 20)
    assert (chunker.min_frames, chunker.max_sil_frames, chunker.thresh_mult) == (50, 25, 3.0)
    assert pipeline._chunk_q.maxsize == 200
    assert [(r.name, r.getMessage()) for r in caplog.records] == [
        ("livesubs.engine", "Engine ready: translator MyMemoryClient, EN -> ZH")
    ]


def test_the_engine_ready_line_copes_with_automatic_detection_and_with_a_translator_that_names_no_languages(caplog):
    def ready_line(translator):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="livesubs.engine"):
            build_pipeline(
                config_for(), [], source=FakeSource(), recognizer=FakeRecognizer(), translator=translator
            )
        (record,) = caplog.records
        return record.getMessage()

    automatic = MyMemoryClient(target_lang="ZH", source_lang="AUTO")
    assert ready_line(automatic) == "Engine ready: translator MyMemoryClient, auto -> ZH"
    assert ready_line(FakeTranslator()) == "Engine ready: translator FakeTranslator, auto -> -"


def test_an_injected_chunker_and_segmenter_are_used_as_given():
    chunker, segmenter = object(), object()

    pipeline = build_pipeline(
        config_for(),
        [],
        source=FakeSource(),
        chunker=chunker,
        recognizer=FakeRecognizer(),
        segmenter=segmenter,
        translator=FakeTranslator(),
    )

    assert pipeline.chunker is chunker
    assert pipeline.segmenter is segmenter
    assert type(pipeline.clock) is MonotonicClock  # the app's clock unless another is given
    assert pipeline.on_finished is None


def test_a_model_that_cannot_be_loaded_stops_build_pipeline(monkeypatch):
    def load_whisper(**kwargs):
        raise RuntimeError("model file is corrupt")

    built = []
    monkeypatch.setattr(engine, "load_whisper", load_whisper)
    monkeypatch.setattr(engine, "build_translator", lambda **kwargs: built.append(kwargs))

    with pytest.raises(RuntimeError, match="model file is corrupt"):
        build_pipeline(config_for(), [], source=FakeSource())

    assert built == []


def test_every_field_of_the_config_reaches_the_part_it_is_meant_for(monkeypatch):
    config = EngineConfig(
        source_lang="JA",
        target_lang="FR",
        model_name="small",
        device="cuda",
        compute_type="float16",
        cpu_threads=3,
        word_timestamps=True,
        min_chunk_ms=700,
        max_sil_ms=500,
        vad_thresh_mult=3.5,
        translator_provider="libretranslate",
        deepl_api_base="https://deepl.invalid",
        libre_api_base="http://libre.invalid",
        deepl_key="the-deepl-key",
        libre_key="the-libre-key",
    )
    recognizer, translator = FakeRecognizer(), FakeTranslator()
    recorded = {}

    def load_whisper(**kwargs):
        recorded["load_whisper"] = kwargs
        return recognizer

    def build_translator(**kwargs):
        recorded["build_translator"] = kwargs
        return translator

    monkeypatch.setattr(engine, "load_whisper", load_whisper)
    monkeypatch.setattr(engine, "build_translator", build_translator)

    pipeline = build_pipeline(config, [], source=FakeSource())

    assert recorded["load_whisper"] == {
        "model_name": "small",
        "source_lang": "JA",
        "device": "cuda",
        "compute_type": "float16",
        "cpu_threads": 3,
        "word_timestamps": True,
    }
    assert recorded["build_translator"] == {
        "provider": "libretranslate",
        "target_lang": "FR",
        "source_lang": "JA",
        "deepl_key": "the-deepl-key",
        "deepl_api_base": "https://deepl.invalid",
        "libre_api_base": "http://libre.invalid",
        "libre_key": "the-libre-key",
    }
    assert (pipeline.recognizer, pipeline.translator) == (recognizer, translator)
    chunker = pipeline.chunker
    assert (chunker.min_frames, chunker.max_sil_frames, chunker.thresh_mult) == (35, 25, 3.5)


def test_the_microphone_is_set_up_before_the_model_is_loaded(monkeypatch):
    order = []
    microphone = FakeSource()

    def microphone_source(clock):
        order.append(("microphone", clock))
        return microphone

    def load_whisper(**kwargs):
        order.append("model")
        return FakeRecognizer()

    def build_translator(**kwargs):
        order.append("translator")
        return FakeTranslator()

    monkeypatch.setattr(engine, "MicrophoneSource", microphone_source)
    monkeypatch.setattr(engine, "load_whisper", load_whisper)
    monkeypatch.setattr(engine, "build_translator", build_translator)

    pipeline = build_pipeline(config_for(), [])

    # The microphone stamps its frames on the clock the pipeline stamps its captions on.
    assert order == [("microphone", pipeline.clock), "model", "translator"]
    assert pipeline.source is microphone


def test_without_sounddevice_build_pipeline_fails_before_the_slow_model_load(monkeypatch):
    loaded = []
    monkeypatch.setattr(engine, "load_whisper", lambda **kwargs: loaded.append(kwargs))

    # No source given and no fake installed: the real MicrophoneSource tries to import sounddevice,
    # which the conftest fixture makes fail, as a machine without PortAudio does.
    with pytest.raises(ImportError):
        build_pipeline(config_for(), [])

    assert loaded == []
