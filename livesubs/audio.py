"""Where the audio comes from: the microphone, or a sound file replayed on a clock."""
from __future__ import annotations

import logging
import queue
import threading
import wave
from collections.abc import Iterator

import numpy as np

from livesubs.events import FRAME_BYTES, FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE, AudioChunk
from livesubs.interfaces import Clock

log = logging.getLogger(__name__)


def _float_to_pcm16(samples: np.ndarray) -> bytes:
    return (np.clip(samples, -1.0, 1.0) * 32768.0).astype(np.int16).tobytes()


class MicrophoneSource:
    """The default input device, as 20 ms frames stamped with the time they were read."""

    def __init__(self, clock: Clock, queue_frames: int = 4000) -> None:
        # Imported here, on the thread that builds the pipeline: importing
        # sounddevice starts PortAudio, which fails where there is no audio
        # system (a CI runner), and nothing else in the package needs it.
        import sounddevice

        self._sd = sounddevice
        self._clock = clock
        self._audio_q: queue.Queue[bytes] = queue.Queue(maxsize=queue_frames)
        self._stopped = threading.Event()

    def _audio_cb(self, indata, frames, time_info, status):
        pcm16 = _float_to_pcm16(indata[:, 0])
        try:
            self._audio_q.put_nowait(pcm16)
        except queue.Full:
            # Drop frames rather than blocking the audio callback thread.
            pass

    def frames(self) -> Iterator[AudioChunk]:
        with self._sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="float32",
            callback=self._audio_cb,
            blocksize=FRAME_SAMPLES,
        ):
            buf = b""
            while not self._stopped.is_set():
                try:
                    blk = self._audio_q.get(timeout=0.3)
                except queue.Empty:
                    continue
                buf += blk
                while len(buf) >= FRAME_BYTES:
                    frame = buf[:FRAME_BYTES]
                    buf = buf[FRAME_BYTES:]
                    yield AudioChunk(frame, end=self._clock.now())

    def stop(self) -> None:
        self._stopped.set()


def read_pcm16(path: str) -> bytes:
    """A sound file as 16 kHz mono PCM16. A 16 kHz 16-bit WAV needs no decoder."""
    try:
        with wave.open(path, "rb") as w:
            if w.getframerate() == SAMPLE_RATE and w.getsampwidth() == 2 and w.getcomptype() == "NONE":
                data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
                channels = w.getnchannels()
                if channels > 1:
                    data = data.reshape(-1, channels).astype(np.int32).mean(axis=1).astype(np.int16)
                return data.tobytes()
    except (wave.Error, EOFError):
        pass
    return _decode_pcm16(path)


def _decode_pcm16(path: str) -> bytes:
    """Anything else (other rates, mp3, m4a from a phone), decoded and resampled by FFmpeg through PyAV."""
    # Imported here, not at import time: PyAV brings the FFmpeg libraries with it, and only this branch needs them.
    import av

    try:
        # A title or artist tag that is not UTF-8 must not make a recording unreadable.
        container = av.open(path, metadata_errors="ignore")
    except TypeError:
        container = av.open(path)  # PyAV 19 dropped the argument and always tolerates such tags
    with container:
        if not container.streams.audio:
            raise ValueError(f"no audio stream in {path!r}")
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        stream = container.streams.audio[0]
        packets = container.demux(stream)
        frames = []
        damaged = 0
        reading = True
        while reading:
            # Junk after the last frame, or a stretch of a download that went wrong: FFmpeg turns such a piece
            # down with one error or another, and the rest is still a recording.
            try:
                packet = next(packets, None)
            except av.error.FFmpegError as e:
                damaged, why = damaged + 1, e
                packet = None  # the file itself cannot be read past this point
            reading = packet is not None
            try:
                # At the end, None hands over what the decoder was still holding.
                decoded = packet.decode() if reading else stream.codec_context.decode(None)
            except av.error.FFmpegError as e:
                if reading:  # at the end it only says that nothing was held back
                    damaged, why = damaged + 1, e
                continue
            for frame in decoded:
                frames.extend(resampler.resample(frame))
        frames.extend(resampler.resample(None))  # the samples the resampler was still holding back
    pcm = b"".join(frame.to_ndarray().tobytes() for frame in frames)
    if damaged:
        if not pcm:
            raise ValueError(f"no sound could be decoded from {path!r}: {why}")
        log.warning("Left out %d damaged piece(s) of %s: %.2f s of sound could be read",
                    damaged, path, len(pcm) / 2 / SAMPLE_RATE)
    return pcm


class WavFileSource:
    """A recording, delivered frame by frame as if it were being spoken now.

    Frame n is stamped epoch + n * 20 ms, and is not handed over before the
    clock has reached that time: clock.sleep() waits on a real clock and
    jumps on a simulated one.
    """

    def __init__(self, path: str, clock: Clock, tail_silence_s: float = 1.0) -> None:
        pcm = read_pcm16(path)
        self.duration = len(pcm) / 2 / SAMPLE_RATE  # seconds of the recording itself, without the tail
        # The chunker closes an utterance only after a pause, and a recording can end mid-sentence.
        pcm += b"\x00\x00" * int(tail_silence_s * SAMPLE_RATE)
        pcm += b"\x00" * (-len(pcm) % FRAME_BYTES)
        self._pcm = pcm
        self._clock = clock
        self._stopped = threading.Event()
        self.epoch: float | None = None  # clock time of the first sample; set when frames() starts

    def frames(self) -> Iterator[AudioChunk]:
        self.epoch = self._clock.now()
        for n, offset in enumerate(range(0, len(self._pcm), FRAME_BYTES), start=1):
            end = self.epoch + n * FRAME_MS / 1000  # from the frame number: no accumulating error
            self._clock.sleep(end - self._clock.now())  # this frame cannot be heard before it has been spoken
            if self._stopped.is_set():
                return
            yield AudioChunk(self._pcm[offset:offset + FRAME_BYTES], end=end)

    def stop(self) -> None:
        self._stopped.set()
