import numpy as np


class EnergyVadChunker:
    def __init__(self, sr=16000, frame_ms=20, min_chunk_ms=600, max_sil_ms=350, thresh_mult=2.5):
        self.sr = sr
        self.frame_ms = frame_ms
        self.frame_len = sr * frame_ms // 1000
        self.min_frames = max(1, min_chunk_ms // frame_ms)
        self.max_sil_frames = max(1, max_sil_ms // frame_ms)
        self.thresh_mult = thresh_mult
        self.calibrating_frames = max(1, int(1000 / frame_ms))  # ~1s
        self.reset()

    def reset(self):
        self.frames = []
        self.voiced = 0
        self.sil = 0
        self.energy_thresh = None
        self._calib = []

    @staticmethod
    def _rms(f32: np.ndarray) -> float:
        return float(np.sqrt(np.mean(np.square(f32), dtype=np.float32)))

    def _is_voiced(self, f32: np.ndarray) -> bool:
        e = self._rms(f32)
        if self.energy_thresh is None:
            self._calib.append(e)
            if len(self._calib) >= self.calibrating_frames:
                base = np.median(np.asarray(self._calib, dtype=np.float32))
                self.energy_thresh = max(1e-4, float(base) * self.thresh_mult)
            return False
        return e > self.energy_thresh

    def process(self, pcm16: bytes):
        f32 = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        voiced = self._is_voiced(f32)
        self.frames.append(pcm16)
        if voiced:
            self.voiced += 1
            self.sil = 0
        else:
            self.sil += 1
        if self.energy_thresh is None:
            return None
        if self.voiced >= self.min_frames and self.sil >= self.max_sil_frames:
            data = b"".join(self.frames)
            self.reset()
            return data
        if len(self.frames) > int(30000 / self.frame_ms):
            data = b"".join(self.frames)
            self.reset()
            return data
        return None
