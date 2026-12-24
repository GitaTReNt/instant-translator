"""The pipeline on recorded speech instead of synthetic noise: tests/data/classroom_en.wav.

What is in the clip, and where it comes from, is in tests/data/README.md. No model is used here; the CI job
`real-model` runs the same clip through a real Whisper model.
"""
import os

import pytest

from livesubs import bench
from livesubs.audio import read_pcm16
from livesubs.engine import engine_config_from_settings
from livesubs.events import FRAME_BYTES, FRAME_MS, SAMPLE_RATE
from livesubs.settings import DEFAULTS
from livesubs.vad import EnergyVadChunker

CLIP = os.path.join(os.path.dirname(__file__), "data", "classroom_en.wav")

# The three sentences, at their positions in the recording.
SCRIPT = {
    "cost_s": 0.5,
    "cost_rtf": 0.0,
    "segments": [
        {"start": 0.60, "end": 3.12, "text": " Good morning everyone, and welcome back."},
        {"start": 3.82, "end": 7.86, "text": " Today we will look at how plants turn sunlight into energy."},
        {"start": 8.56, "end": 12.46, "text": " Please open your notebook and write down the three main steps."},
    ],
}


def test_the_clip_is_read_without_a_decoder():
    pcm = read_pcm16(CLIP)  # 16 kHz 16-bit mono: faster-whisper, which the tests block, is not needed

    assert len(pcm) / 2 / SAMPLE_RATE == pytest.approx(13.16, abs=0.01)


def test_where_the_voice_detector_cuts_three_sentences_today():
    """A record of today's behaviour, not of the behaviour wanted.

    The first cut is right: 0.4 s after the first sentence. The detector then calibrates its noise floor
    again, this time on the second sentence, because it starts afresh after every chunk. It cuts in the middle
    of that sentence (7.04 s, before "energy") and joins the rest to the third. When the detector is fixed these
    numbers change, and that change is the point of having them here.
    """
    config = engine_config_from_settings(dict(DEFAULTS))  # what a fresh install runs: low power mode
    vad = EnergyVadChunker(SAMPLE_RATE, FRAME_MS, config.min_chunk_ms, config.max_sil_ms, config.vad_thresh_mult)
    pcm = read_pcm16(CLIP) + b"\x00\x00" * SAMPLE_RATE  # a second of silence closes the last utterance
    pcm += b"\x00" * (-len(pcm) % FRAME_BYTES)

    cuts = []
    for n, offset in enumerate(range(0, len(pcm), FRAME_BYTES), start=1):
        if vad.process(pcm[offset:offset + FRAME_BYTES]):
            cuts.append(n * FRAME_MS / 1000)

    assert cuts == pytest.approx([3.52, 7.04, 12.78], abs=0.1)


def test_the_bench_replays_the_clip_through_the_pipeline_the_app_runs():
    report = bench.run_bench(CLIP, dict(DEFAULTS), script=SCRIPT, timer=lambda: 0.0)

    rows = report["captions"]
    assert [row["src"] for row in rows] == [s["text"].strip() for s in SCRIPT["segments"]]
    assert [(row["start_s"], row["end_s"]) for row in rows] == [(0.6, 3.12), (3.82, 7.86), (8.56, 12.46)]
    # A sentence is recognized by the first chunk that holds all of it. The second sentence is cut in two by the
    # voice detector (see the test above), so it has to wait for the chunk that ends after the third.
    assert [row["audio_end_s"] for row in rows] == pytest.approx([3.52, 12.78, 12.78], abs=0.1)
    assert [row["src_at_s"] - row["audio_end_s"] for row in rows] == pytest.approx([0.5, 0.5, 0.5], abs=0.001)
    assert report["audio"]["duration_s"] == pytest.approx(13.16, abs=0.01)
    assert report["run"]["captioned_until_s"] == 12.46
    assert report["run"]["failed_chunks"] == 0
    assert report["run"]["dropped_chunks"] == 0
    assert report["summary"]["captions"] == 3
    assert report["summary"]["closed_by_flush"] == 0
    # The wait the detector causes: the second sentence ended at 7.86 s and its text is final at about 13.3 s.
    assert report["summary"]["after_last_word_s"]["max"] == pytest.approx(5.42, abs=0.1)
