"""MicrophoneSource against a stand-in for sounddevice, and WavFileSource on files written by the tests."""
import sys
import threading
import time
import types
import wave

import numpy as np
import pytest

from livesubs.audio import MicrophoneSource, WavFileSource, read_pcm16
from livesubs.clock import MonotonicClock, SimClock


def frozen_clock(at=0.0):
    """A simulated clock on which time passes only through sleep()."""
    clock = SimClock(timer=lambda: 0.0)
    clock.sleep(at)
    return clock


# ------------------------------------------------------------------ microphone

class FakeInputStream:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.entered = False
        self.closed = False

    def __enter__(self):
        self.entered = True
        return self

    def __exit__(self, *exc):
        self.closed = True


@pytest.fixture
def streams(monkeypatch):
    """Install a fake sounddevice module; return the list of streams that were opened through it."""
    opened = []

    def input_stream(**kwargs):
        stream = FakeInputStream(**kwargs)
        opened.append(stream)
        return stream

    fake = types.ModuleType("sounddevice")
    fake.InputStream = input_stream
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    return opened


def block(samples):
    """What PortAudio hands to the callback: float32, one column per channel."""
    return np.asarray(samples, dtype=np.float32).reshape(-1, 1)


def deliver(source, samples):
    source._audio_cb(block(samples), len(samples), None, None)


def test_the_stream_is_opened_with_the_same_arguments_as_before(streams):
    source = MicrophoneSource(frozen_clock())
    frames = source.frames()
    assert streams == []  # building the source and asking for frames does not touch the device yet

    deliver(source, np.zeros(320))
    next(frames)

    (stream,) = streams
    assert stream.kwargs == {
        "samplerate": 16000,
        "channels": 1,
        "dtype": "float32",
        "callback": source._audio_cb,
        "blocksize": 320,
    }
    assert stream.entered and not stream.closed
    frames.close()


def test_the_callback_clips_and_converts_to_pcm16(streams):
    source = MicrophoneSource(frozen_clock())

    deliver(source, [-2.0, -1.0, 0.0, 0.5])

    pcm16 = source._audio_q.get_nowait()
    assert list(np.frombuffer(pcm16, dtype=np.int16)) == [-32768, -32768, 0, 16384]


def test_a_new_block_is_dropped_when_the_queue_is_full(streams):
    source = MicrophoneSource(frozen_clock(), queue_frames=3)

    for value in (0.1, 0.2, 0.3, 0.4, 0.5):
        deliver(source, np.full(320, value))  # must not block or raise: this runs on PortAudio's thread

    kept = [np.frombuffer(source._audio_q.get_nowait(), dtype=np.int16)[0] for _ in range(3)]
    assert kept == [3276, 6553, 9830]  # the three oldest; 0.4 and 0.5 were thrown away
    assert source._audio_q.empty()


def test_the_default_queue_holds_4000_blocks(streams):
    assert MicrophoneSource(frozen_clock())._audio_q.maxsize == 4000


def test_blocks_of_any_size_are_recut_into_20_ms_frames(streams):
    source = MicrophoneSource(frozen_clock())
    samples = (np.arange(640) - 320) / 32768.0  # every sample distinct: -320 ... 319 as PCM16
    deliver(source, samples[:400])
    deliver(source, samples[400:])  # 240 samples

    frames = source.frames()
    first, second = next(frames), next(frames)
    frames.close()

    assert (len(first.pcm16), len(second.pcm16)) == (640, 640)
    # Nothing lost or reordered: the 80 samples left over from the first block lead the second frame.
    assert list(np.frombuffer(first.pcm16 + second.pcm16, dtype=np.int16)) == list(range(-320, 320))


def test_frames_are_stamped_with_the_clock_time_at_which_they_are_cut(streams):
    clock = frozen_clock(at=7.0)
    source = MicrophoneSource(clock)
    frames = source.frames()

    deliver(source, np.zeros(320))
    first = next(frames)
    clock.sleep(0.5)
    deliver(source, np.zeros(320))
    second = next(frames)
    frames.close()

    assert (first.end, second.end) == (7.0, 7.5)
    assert first.start == 7.0 - 0.02


def test_stop_ends_the_frames_and_closes_the_stream(streams):
    source = MicrophoneSource(frozen_clock())
    frames = source.frames()
    deliver(source, np.zeros(320))
    next(frames)
    (stream,) = streams
    assert not stream.closed

    source.stop()

    assert list(frames) == []
    assert stream.closed


def test_stop_is_noticed_while_waiting_for_audio(streams):
    source = MicrophoneSource(frozen_clock())
    stopper = threading.Timer(0.05, source.stop)
    stopper.start()

    # No block ever arrives: the loop wakes up by itself (every 0.3 s) and sees the flag.
    assert list(source.frames()) == []

    stopper.join()
    (stream,) = streams
    assert stream.entered and stream.closed


def test_building_a_microphone_source_fails_where_sounddevice_cannot_be_imported():
    # No fake installed: the conftest fixture makes the import fail, as a machine without PortAudio does.
    with pytest.raises(ImportError):
        MicrophoneSource(MonotonicClock())


# ------------------------------------------------------------------- wav files

def write_wav(path, samples, rate=16000, channels=1, width=2):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(width)
        w.setframerate(rate)
        w.writeframes(np.asarray(samples).tobytes())
    return str(path)


def ramp(n):
    return np.arange(1, n + 1, dtype=np.int16)


def test_wav_frames_are_640_bytes_stamped_from_the_moment_playback_starts(tmp_path):
    path = write_wav(tmp_path / "a.wav", ramp(960))  # 60 ms
    clock = frozen_clock(at=5.0)
    source = WavFileSource(path, clock, tail_silence_s=0.0)
    assert source.epoch is None  # reading the file is not the start of the timeline
    clock.sleep(2.0)

    frames = list(source.frames())

    assert source.epoch == 7.0
    assert [len(f.pcm16) for f in frames] == [640, 640, 640]
    assert [f.end for f in frames] == [7.0 + 1 * 20 / 1000, 7.0 + 2 * 20 / 1000, 7.0 + 3 * 20 / 1000]
    assert b"".join(f.pcm16 for f in frames) == ramp(960).tobytes()
    # A frame is not handed over before it has been "spoken": the clock was moved up to each stamp.
    assert clock.now() == pytest.approx(frames[-1].end)


def test_silence_is_appended_after_the_recording_and_left_out_of_its_duration(tmp_path):
    path = write_wav(tmp_path / "a.wav", ramp(640))  # 40 ms

    with_default_tail = WavFileSource(path, frozen_clock())
    short_tail = WavFileSource(path, frozen_clock(), tail_silence_s=0.04)

    assert with_default_tail.duration == short_tail.duration == 0.04
    assert len(list(with_default_tail.frames())) == 2 + 50  # one second by default
    frames = list(short_tail.frames())
    assert len(frames) == 4
    assert b"".join(f.pcm16 for f in frames[:2]) == ramp(640).tobytes()
    assert b"".join(f.pcm16 for f in frames[2:]) == b"\x00" * 1280


def test_the_last_frame_is_padded_with_silence(tmp_path):
    path = write_wav(tmp_path / "a.wav", ramp(400))  # 25 ms: one frame and a quarter

    source = WavFileSource(path, frozen_clock(), tail_silence_s=0.0)
    first, last = source.frames()

    assert source.duration == 0.025
    assert first.pcm16 + last.pcm16 == ramp(400).tobytes() + b"\x00" * (240 * 2)


def test_a_stereo_file_is_averaged_to_mono(tmp_path):
    left = np.array([1000, -32768, 32767, 0], dtype=np.int16)
    right = np.array([3000, -32768, 32767, -5], dtype=np.int16)
    path = write_wav(tmp_path / "stereo.wav", np.column_stack([left, right]), channels=2)

    mono = np.frombuffer(read_pcm16(path), dtype=np.int16)

    # Summed in a wider type, so two loud samples do not wrap around.
    assert list(mono) == [2000, -32768, 32767, -2]


def test_anything_but_16_khz_16_bit_wav_goes_to_the_decoder(tmp_path, monkeypatch):
    calls = []

    def decode_audio(path, sampling_rate):
        calls.append((path, sampling_rate))
        return np.array([-2.0, -1.0, 0.0, 0.5], dtype=np.float32)

    fake_audio = types.ModuleType("faster_whisper.audio")
    fake_audio.decode_audio = decode_audio
    fake = types.ModuleType("faster_whisper")
    fake.audio = fake_audio
    monkeypatch.setitem(sys.modules, "faster_whisper", fake)
    monkeypatch.setitem(sys.modules, "faster_whisper.audio", fake_audio)

    other_rate = write_wav(tmp_path / "44k.wav", ramp(441), rate=44100)
    eight_bit = write_wav(tmp_path / "8bit.wav", np.zeros(160, dtype=np.uint8), width=1)
    not_a_wav = tmp_path / "phone.m4a"
    not_a_wav.write_bytes(b"not RIFF data at all")

    for path in (other_rate, eight_bit, str(not_a_wav)):
        # Converted like microphone audio, clipping included.
        assert list(np.frombuffer(read_pcm16(path), dtype=np.int16)) == [-32768, -32768, 0, 16384]
    assert calls == [(other_rate, 16000), (eight_bit, 16000), (str(not_a_wav), 16000)]

    # A file in the pipeline's own format never reaches the decoder.
    read_pcm16(write_wav(tmp_path / "16k.wav", ramp(320)))
    assert len(calls) == 3


def test_a_missing_file_fails_when_the_source_is_built(tmp_path):
    with pytest.raises(FileNotFoundError):
        WavFileSource(str(tmp_path / "missing.wav"), frozen_clock())


def test_stop_ends_a_file_before_its_last_frame(tmp_path):
    path = write_wav(tmp_path / "a.wav", ramp(3200))  # ten frames
    source = WavFileSource(path, frozen_clock(), tail_silence_s=0.0)
    frames = source.frames()

    got = [next(frames), next(frames)]
    source.stop()
    got.extend(frames)

    assert len(got) == 2


def test_on_a_real_clock_a_file_plays_at_the_speed_it_was_recorded(tmp_path):
    path = write_wav(tmp_path / "a.wav", ramp(1600))  # five frames, 100 ms
    source = WavFileSource(path, MonotonicClock(), tail_silence_s=0.0)

    began = time.monotonic()
    frames = list(source.frames())
    took = time.monotonic() - began

    assert len(frames) == 5
    # A lower bound only: the last frame is due 0.1 s after the first sample, and a busy machine may be late.
    assert took >= 0.09
