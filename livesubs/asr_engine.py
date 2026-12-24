import logging
import os
import queue
import threading
import time

import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

from livesubs.translators import _norm_lang, _to_iso2, build_translator
from livesubs.vad import EnergyVadChunker

log = logging.getLogger(__name__)


class AsrEngine(threading.Thread):
    """
    Runs mic capture + VAD chunking + Whisper + translation backend.
    Pushes dict items into output_q:
      {"src": str, "tgt": str, "start": float, "end": float}
    start/end are monotonic seconds.
    """

    def __init__(
        self,
        output_q: "queue.Queue",
        deepl_key: str,
        source_lang: str,
        target_lang: str,
        model_name="base.en",
        device="cpu",
        compute_type="int8",
        cpu_threads=0,
        word_timestamps=True,
        min_chunk_ms=600,
        max_sil_ms=350,
        vad_thresh_mult=2.5,
        api_base="https://api.deepl.com",
        translator_provider="deepl",
        libre_api_base="http://127.0.0.1:5000",
        libre_key="",
    ):
        super().__init__(daemon=True, name="asr-engine")
        self.output_q = output_q
        self.sr = 16000
        self.frame_ms = 20
        self.frame_len = self.sr * self.frame_ms // 1000
        self.vad = EnergyVadChunker(self.sr, self.frame_ms, min_chunk_ms, max_sil_ms, vad_thresh_mult)
        self._stop = threading.Event()
        self.audio_q = queue.Queue(maxsize=4000)
        self.chunk_q = queue.Queue(maxsize=200)
        src_norm = _norm_lang(source_lang, for_target=False)
        whisper_lang = _to_iso2(src_norm)
        self.whisper_lang = whisper_lang or None
        # English-only models cannot transcribe non-English source speech.
        if self.whisper_lang and self.whisper_lang != "en" and str(model_name).endswith(".en"):
            model_name = str(model_name).replace(".en", "")

        model_kwargs = {"device": device, "compute_type": compute_type, "num_workers": 1}
        if str(device).lower() == "cpu":
            threads = int(cpu_threads or 0)
            if threads <= 0:
                threads = max(1, min(4, (os.cpu_count() or 4) // 2))
            model_kwargs["cpu_threads"] = threads
        log.info(
            "Loading Whisper model %s (%s) for language %s, word timestamps %s",
            model_name,
            ", ".join(f"{k}={v}" for k, v in model_kwargs.items()),
            self.whisper_lang or "auto",
            "on" if word_timestamps else "off",
        )
        self.model = WhisperModel(model_name, **model_kwargs)
        self.word_timestamps = bool(word_timestamps)
        # Warm up Whisper to avoid first chunk latency.
        warmup_kwargs = {"beam_size": 1}
        if self.whisper_lang:
            warmup_kwargs["language"] = self.whisper_lang
        list(self.model.transcribe(np.zeros(self.sr, dtype=np.float32), **warmup_kwargs))
        self.translator = build_translator(
            provider=translator_provider,
            target_lang=target_lang,
            source_lang=source_lang,
            deepl_key=deepl_key,
            deepl_api_base=api_base,
            libre_api_base=libre_api_base,
            libre_key=libre_key,
        )
        log.info(
            "Engine ready: translator %s, %s -> %s",
            type(self.translator).__name__,
            self.translator.src or "auto",
            self.translator.lang,
        )

    def stop(self):
        self._stop.set()

    def _audio_cb(self, indata, frames, time_info, status):
        pcm16 = (np.clip(indata[:, 0], -1.0, 1.0) * 32768.0).astype(np.int16).tobytes()
        try:
            self.audio_q.put_nowait(pcm16)
        except queue.Full:
            # Drop frames rather than blocking the audio callback thread.
            pass

    def _push_chunk(self, chunk: bytes, start_mono: float, end_mono: float):
        try:
            self.chunk_q.put_nowait((chunk, start_mono, end_mono))
        except queue.Full:
            try:
                self.chunk_q.get_nowait()
            except queue.Empty:
                pass
            try:
                self.chunk_q.put_nowait((chunk, start_mono, end_mono))
            except queue.Full:
                pass

    def _audio_loop(self):
        with sd.InputStream(
            samplerate=self.sr,
            channels=1,
            dtype="float32",
            callback=self._audio_cb,
            blocksize=self.frame_len,
        ):
            bsize = self.frame_len * 2
            buf = b""
            while not self._stop.is_set():
                try:
                    blk = self.audio_q.get(timeout=0.3)
                except queue.Empty:
                    continue
                buf += blk
                while len(buf) >= bsize:
                    frame = buf[:bsize]
                    buf = buf[bsize:]
                    done = self.vad.process(frame)
                    if done:
                        dur = len(done) / 2 / self.sr
                        end_mono = time.monotonic()
                        start_mono = end_mono - dur
                        self._push_chunk(done, start_mono, end_mono)

    def _translate_loop(self):
        while not self._stop.is_set() or not self.chunk_q.empty():
            try:
                pcm16, start_mono, end_mono = self.chunk_q.get(timeout=0.3)
            except queue.Empty:
                continue
            try:
                self._handle_chunk(pcm16, start_mono, end_mono)
            except Exception:
                log.exception("Could not transcribe an audio chunk of %.1f s", end_mono - start_mono)
                continue

    def _handle_chunk(self, pcm16: bytes, start_mono: float, end_mono: float):
        """
        Convert one VAD chunk into short captions:
        - use word timestamps when available
        - otherwise fallback to segment timestamps
        """
        audio = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768.0
        transcribe_kwargs = {
            "beam_size": 1,
            "vad_filter": False,
            "condition_on_previous_text": False,
            "word_timestamps": self.word_timestamps,
        }
        if self.whisper_lang:
            transcribe_kwargs["language"] = self.whisper_lang
        segments, info = self.model.transcribe(audio, **transcribe_kwargs)

        max_words = 8
        max_gap_s = 0.5
        punc_breaks = {".", "!", "?", ",", ";", ":", "。", "！", "？", "，", "；", "："}

        def flush_group(group):
            if not group:
                return
            text = "".join(w.word for w in group).strip()
            text = " ".join(text.split())
            gstart = group[0].start or 0.0
            gend = group[-1].end or gstart
            abs_start = start_mono + float(gstart)
            abs_end = start_mono + float(gend)
            if text:
                tgt = self.translator.translate(text)
                self.output_q.put({"src": text, "tgt": tgt, "start": abs_start, "end": abs_end})
            group.clear()

        # `segments` is a one-shot generator that decodes as it is consumed, so
        # every segment has to be fully handled in this single pass. Looping
        # over it a second time yields nothing.
        for seg in segments:
            words = getattr(seg, "words", None) or []
            if words:
                group = []
                prev_end = None
                for w in words:
                    token = (w.word or "").strip()
                    group.append(w)
                    end_with_punc = token in punc_breaks or (token and token[-1] in punc_breaks)
                    reach_limit = len(group) >= max_words
                    gap_break = (prev_end is not None) and ((w.start or 0.0) - prev_end > max_gap_s)
                    if end_with_punc or reach_limit or gap_break:
                        flush_group(group)
                    prev_end = w.end or w.start or prev_end
                flush_group(group)
            else:
                # No word timings (the default): one caption per segment.
                txt = (seg.text or "").strip()
                if not txt:
                    continue
                seg_start = float(getattr(seg, "start", 0.0) or 0.0)
                seg_end = float(getattr(seg, "end", seg_start))
                abs_start = start_mono + seg_start
                abs_end = start_mono + seg_end
                tgt = self.translator.translate(txt)
                self.output_q.put({"src": txt, "tgt": tgt, "start": abs_start, "end": abs_end})

    def run(self):
        t_audio = threading.Thread(target=self._audio_loop, daemon=True, name="audio-capture")
        t_translate = threading.Thread(target=self._translate_loop, daemon=True, name="transcribe")
        t_audio.start()
        t_translate.start()
        while not self._stop.is_set():
            time.sleep(0.1)
        t_audio.join(timeout=1.0)
        t_translate.join(timeout=1.0)
