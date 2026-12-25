"""MicrophoneSource against a stand-in for sounddevice, and WavFileSource on files written by the tests."""
import importlib
import struct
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

    deliver(source, [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0])

    pcm16 = source._audio_q.get_nowait()
    # The last two are the int16 wrap: +1.0 times 32768 is one more than an int16 holds, and the cast
    # turns it into the most negative value instead of 32767. That is what the app has always done.
    assert list(np.frombuffer(pcm16, dtype=np.int16)) == [-32768, -32768, 0, 16384, -32768, -32768]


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


@pytest.fixture(scope="class")  # wider than the scope of the conftest fixture, so this one is set up first
def loaded_before_the_test():
    """Stand-ins that are in sys.modules before the test begins, as after an import at the top of a test module."""
    names = ["sounddevice", "faster_whisper", "faster_whisper.audio", "faster_whisper.transcribe"]
    with pytest.MonkeyPatch.context() as patch:
        for name in names:
            patch.setitem(sys.modules, name, types.ModuleType(name))
        yield names


def test_a_library_loaded_before_the_test_is_blocked_with_its_submodules(loaded_before_the_test):
    # A submodule that is in sys.modules is found there without a look at its parent.
    for name in [*loaded_before_the_test, "faster_whisper.vad"]:  # the last one was never loaded
        with pytest.raises(ImportError):
            importlib.import_module(name)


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

    def decode(path):
        calls.append(path)
        return b"decoded"

    monkeypatch.setattr("livesubs.audio._decode_pcm16", decode)

    other_rate = write_wav(tmp_path / "44k.wav", ramp(441), rate=44100)
    eight_bit = write_wav(tmp_path / "8bit.wav", np.zeros(160, dtype=np.uint8), width=1)
    not_a_wav = tmp_path / "phone.m4a"
    not_a_wav.write_bytes(b"not RIFF data at all")
    # The wave module reports these two with EOFError, not wave.Error.
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    cut_short = tmp_path / "cut.wav"
    cut_short.write_bytes(b"RIFF\x24\x00")  # ends inside the first header

    files = [other_rate, eight_bit, str(not_a_wav), str(empty), str(cut_short)]
    for path in files:
        assert read_pcm16(path) == b"decoded"
    assert calls == files

    # A file in the pipeline's own format never reaches the decoder.
    read_pcm16(write_wav(tmp_path / "16k.wav", ramp(320)))
    assert len(calls) == 5


# The tests from here to the end of this section run the real decoder (PyAV), as the bench does.

def swell(rate, pitch, seconds=0.5):
    """A tone that swells and dies away, sampled at `rate`: the same sound whatever the rate."""
    t = np.arange(int(rate * seconds)) / rate
    return (12000 * np.sin(np.pi * t / seconds) * np.sin(2 * np.pi * pitch * t)).astype(np.int16)


def likeness(a, b):
    """Correlation of two signals over the length they share: 1.0 for the same sound at any volume."""
    n = min(len(a), len(b))
    return np.corrcoef(a[:n].astype(float), b[:n].astype(float))[0, 1]


def test_a_wav_at_another_rate_is_resampled_to_16_khz(tmp_path):
    path = write_wav(tmp_path / "8k.wav", swell(8000, pitch=300), rate=8000)

    mono = np.frombuffer(read_pcm16(path), dtype=np.int16)

    expected = swell(16000, pitch=300)
    assert abs(len(mono) - len(expected)) <= 4  # half a second is half a second
    assert likeness(mono, expected) > 0.99
    assert abs(int(np.abs(mono).max()) - 12000) < 600  # and as loud as it was


def test_a_stereo_file_at_another_rate_is_resampled_and_mixed_to_mono(tmp_path):
    left, right = swell(44100, pitch=300), swell(44100, pitch=1100)
    path = write_wav(tmp_path / "44k-stereo.wav", np.column_stack([left, right]), rate=44100, channels=2)

    mono = np.frombuffer(read_pcm16(path), dtype=np.int16)

    expected = (swell(16000, pitch=300).astype(np.int32) + swell(16000, pitch=1100)) // 2
    assert abs(len(mono) - len(expected)) <= 4
    assert likeness(mono, expected) > 0.99  # either channel alone gives 0.71
    assert abs(int(np.abs(mono).max()) - int(np.abs(expected).max())) < 600


def test_a_tag_that_is_not_utf_8_does_not_make_a_recording_unreadable(tmp_path):
    samples = swell(8000, pitch=300).astype("<i2").tobytes()
    title = b"caf\xe9 \xff\xfe\x00"  # Latin-1 and worse, as old recorders write it
    info = b"INFO" + b"INAM" + struct.pack("<I", len(title)) + title
    body = (
        b"WAVE"
        + b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 16000, 2, 16)
        + b"LIST" + struct.pack("<I", len(info)) + info
        + b"data" + struct.pack("<I", len(samples)) + samples
    )
    path = tmp_path / "tagged.wav"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)

    mono = np.frombuffer(read_pcm16(str(path)), dtype=np.int16)

    assert likeness(mono, swell(16000, pitch=300)) > 0.99


def test_a_file_without_sound_in_it_is_refused(tmp_path):
    picture = tmp_path / "photo.ppm"
    picture.write_bytes(b"P6\n1 1\n255\n\x00\x00\x00")  # one black pixel: a file FFmpeg opens, with no audio in it
    with pytest.raises(ValueError, match="no audio stream in .*photo.ppm"):
        read_pcm16(str(picture))

    for name, content in (("notes.wav", b"not RIFF data at all"), ("empty.wav", b"")):
        unreadable = tmp_path / name
        unreadable.write_bytes(content)
        with pytest.raises(ValueError, match="Invalid data"):  # PyAV's InvalidDataError is a ValueError
            WavFileSource(str(unreadable), frozen_clock())


def write_mp2(path, samples, rate=16000):
    """An MPEG audio file, as lecture recorders write them. The encoder is part of FFmpeg itself."""
    import av

    with av.open(str(path), "w") as out:
        stream = out.add_stream("mp2", rate=rate, layout="mono")
        for at in range(0, len(samples) - 1151, 1152):  # the format's frames hold 1152 samples each
            frame = av.AudioFrame.from_ndarray(samples[at:at + 1152].reshape(1, -1), format="s16", layout="mono")
            frame.sample_rate = rate
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    return path


def said_about_the_file(caplog):
    return [record.getMessage() for record in caplog.records if record.name == "livesubs.audio"]


def test_junk_after_the_last_frame_does_not_cost_the_recording(tmp_path, caplog):
    clean = write_mp2(tmp_path / "clean.mp2", swell(16000, pitch=300, seconds=2.0))
    whole = read_pcm16(str(clean))
    assert len(whole) // 2 >= 27 * 1152  # 27 full frames of the two seconds
    assert said_about_the_file(caplog) == []  # nothing to say about a file that is sound

    padded = tmp_path / "padded.mp2"
    padded.write_bytes(clean.read_bytes() + b"\x00" * 1024)  # as a recorder or an interrupted copy leaves it

    assert read_pcm16(str(padded)) == whole
    (warning,) = said_about_the_file(caplog)
    assert warning.startswith(f"Left out 1 damaged piece(s) of {padded}: ")


def test_a_damaged_stretch_is_left_out_and_the_rest_is_read(tmp_path, caplog):
    clean = write_mp2(tmp_path / "clean.mp2", swell(16000, pitch=300, seconds=2.0))
    whole = read_pcm16(str(clean))
    data = clean.read_bytes()
    middle = len(data) // 2
    damaged = tmp_path / "damaged.mp2"
    damaged.write_bytes(data[:middle] + b"\xff" * 3000 + data[middle + 3000:])  # two of its 27 frames, and more

    pcm = read_pcm16(str(damaged))

    assert len(whole) * 0.8 < len(pcm) < len(whole)  # most of it, and not all of it
    (warning,) = said_about_the_file(caplog)
    assert "damaged piece(s) of" in warning and str(damaged) in warning
    assert warning.endswith(f"{len(pcm) / 2 / 16000:.2f} s of sound could be read")


def write_encoded(path, codec, samples, rate=16000):
    """The samples in a format that FFmpeg's own encoder for `codec` writes, in the container the name asks for."""
    import av

    with av.open(str(path), "w") as out:
        stream = out.add_stream(codec, rate=rate, layout="mono")
        whole = av.AudioFrame.from_ndarray(samples.reshape(1, -1), format="s16", layout="mono")
        whole.sample_rate = rate
        pieces = av.AudioResampler(format=stream.codec_context.format, layout="mono", rate=rate,
                                   frame_size=stream.codec_context.frame_size or None)
        for frame in pieces.resample(whole) + pieces.resample(None):
            out.mux(stream.encode(frame))
        out.mux(stream.encode(None))
    return path


def test_damage_that_ffmpeg_reports_in_other_ways_is_left_out_too(tmp_path, caplog):
    # In a phone's m4a, the packets after a damaged one fail with errors of other kinds than the first.
    clean = write_encoded(tmp_path / "clean.m4a", "aac", swell(16000, pitch=300, seconds=4.0))
    whole = read_pcm16(str(clean))
    data = clean.read_bytes()
    middle = len(data) // 2
    damaged = tmp_path / "damaged.m4a"
    damaged.write_bytes(data[:middle] + b"\xff" * 3000 + data[middle + 3000:])

    pcm = read_pcm16(str(damaged))

    assert len(whole) * 0.5 < len(pcm) < len(whole)
    (warning,) = said_about_the_file(caplog)
    assert "damaged piece(s) of" in warning and str(damaged) in warning


def test_a_file_that_cannot_be_read_past_some_point_keeps_what_came_before(tmp_path, caplog):
    # Here it is not a packet that is refused: the file's own structure ends in junk.
    clean = write_encoded(tmp_path / "clean.wv", "wavpack", swell(16000, pitch=300, seconds=2.0))
    whole = read_pcm16(str(clean))
    assert said_about_the_file(caplog) == []
    padded = tmp_path / "padded.wv"
    padded.write_bytes(clean.read_bytes() + b"\x00" * 1024)

    assert read_pcm16(str(padded)) == whole
    (warning,) = said_about_the_file(caplog)
    assert warning.startswith(f"Left out 1 damaged piece(s) of {padded}: ")


def test_a_file_in_which_nothing_can_be_decoded_is_refused(tmp_path, monkeypatch):
    class FFmpegError(Exception):
        pass

    class Refusing:
        def decode(self, packet=None):
            raise FFmpegError("Invalid data found when processing input")

    class Container:
        streams = types.SimpleNamespace(audio=[types.SimpleNamespace(codec_context=Refusing())])

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def demux(self, stream):
            return iter([Refusing(), Refusing()])

    class Resampler:
        def __init__(self, **kwargs):
            pass

        def resample(self, frame):
            return []

    stand_in = types.SimpleNamespace(
        open=lambda path, **kwargs: Container(),
        AudioResampler=Resampler,
        error=types.SimpleNamespace(FFmpegError=FFmpegError),
    )
    monkeypatch.setitem(sys.modules, "av", stand_in)
    path = tmp_path / "ruined.mp3"
    path.write_bytes(b"")

    with pytest.raises(ValueError, match="no sound could be decoded from .*ruined.mp3.: Invalid data found"):
        read_pcm16(str(path))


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
