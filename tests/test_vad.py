"""EnergyVadChunker: cutting the microphone stream into utterances.

These pin down the basic contract only. The chunker recalibrates its threshold
after every chunk, which is a known weakness, and it is due to be replaced; no
test here depends on that behaviour.
"""
import numpy as np

from livesubs.asr_engine import EnergyVadChunker

FRAME_MS = 20
FRAME_SAMPLES = 16000 * FRAME_MS // 1000
BYTES_PER_FRAME = FRAME_SAMPLES * 2


def frame(amplitude):
    rng = np.random.default_rng(int(amplitude * 1e6))
    samples = rng.normal(0, amplitude, FRAME_SAMPLES)
    return (np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes()


QUIET = frame(0.001)
LOUD = frame(0.1)


def feed(vad, sound, ms):
    """Feed `ms` of a sound; return (index of the frame that closed a chunk, chunk) or (None, None)."""
    for i in range(ms // FRAME_MS):
        out = vad.process(sound)
        if out:
            return i, out
    return None, None


def calibrated(**kwargs):
    vad = EnergyVadChunker(16000, FRAME_MS, **kwargs)
    assert feed(vad, QUIET, 1000) == (None, None)  # the first second sets the noise floor
    assert vad.energy_thresh is not None
    return vad


def test_nothing_is_emitted_during_silence():
    vad = calibrated()

    assert feed(vad, QUIET, 5000) == (None, None)


def test_speech_followed_by_a_pause_closes_a_chunk():
    vad = calibrated(min_chunk_ms=600, max_sil_ms=350)

    assert feed(vad, LOUD, 1000) == (None, None)  # still talking: nothing yet
    index, chunk = feed(vad, QUIET, 1000)

    assert index == 350 // FRAME_MS - 1  # closed as soon as the pause reached max_sil_ms
    # The chunk holds everything since the start, lead-in silence included.
    assert len(chunk) == (1000 + 1000 + 340) // FRAME_MS * BYTES_PER_FRAME


def test_a_blip_shorter_than_min_chunk_does_not_close_a_chunk():
    vad = calibrated(min_chunk_ms=600, max_sil_ms=350)

    assert feed(vad, LOUD, 200) == (None, None)
    assert feed(vad, QUIET, 2000) == (None, None)


def test_speech_that_never_pauses_is_cut_at_thirty_seconds():
    vad = calibrated()

    index, chunk = feed(vad, LOUD, 40_000)

    assert chunk is not None
    assert 29.0 <= len(chunk) / BYTES_PER_FRAME * FRAME_MS / 1000 <= 30.1


def test_state_is_cleared_after_a_chunk():
    vad = calibrated()
    feed(vad, LOUD, 1000)
    _, chunk = feed(vad, QUIET, 1000)
    assert chunk is not None

    assert vad.frames == [] and vad.voiced == 0 and vad.sil == 0
