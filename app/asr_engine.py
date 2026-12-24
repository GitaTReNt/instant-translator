import logging
import os
import queue
import threading
import time
from collections import OrderedDict

import numpy as np
import requests
import sounddevice as sd
from faster_whisper import WhisperModel

log = logging.getLogger(__name__)


def _describe_error(exc: Exception) -> str:
    """Short reason for a failed HTTP call, safe to write to the log.

    The exception's own message is deliberately not used: requests puts the
    full URL in it, and for GET-based services that URL contains the caption
    text being translated.
    """
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status is not None:
        return f"HTTP {status}"
    return type(exc).__name__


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


def _norm_lang(code: str, *, for_target: bool = True) -> str:
    if not code:
        return "ZH" if for_target else "EN"
    c = code.strip().upper()
    if c in {"AUTO", "AUTO-DETECT", "AUTODETECT"}:
        return "" if not for_target else "ZH"
    common_aliases = {
        "CN": "ZH",
        "ZH-CN": "ZH",
        "ZH-HANS": "ZH",
        "ZH-HANT": "ZH",
    }
    c = common_aliases.get(c, c)
    if for_target and c == "EN":
        # DeepL target language does not accept bare EN.
        return "EN-US"
    if not for_target and c in {"EN-US", "EN-GB"}:
        # DeepL source language uses EN.
        return "EN"
    return c


def _to_iso2(code: str) -> str:
    return (code or "").split("-")[0].lower()


class BaseTranslator:
    def __init__(self, target_lang: str = "ZH", source_lang: str = "EN"):
        self.lang = _norm_lang(target_lang, for_target=True)
        self.src = _norm_lang(source_lang, for_target=False)
        self._session = requests.Session()
        self._cache = OrderedDict()
        self._cache_limit = 512

    def _cache_get(self, text: str):
        if text in self._cache:
            val = self._cache.pop(text)
            self._cache[text] = val
            return val
        return None

    def _cache_put(self, text: str, value: str):
        if not text:
            return
        self._cache[text] = value
        if len(self._cache) > self._cache_limit:
            self._cache.popitem(last=False)

    @staticmethod
    def _norm_for_compare(text: str) -> str:
        return "".join(ch.lower() for ch in (text or "") if ch.isalnum())

    def _looks_untranslated(self, src_text: str, out_text: str) -> bool:
        src_code = _to_iso2(self.src) or "en"
        tgt_code = _to_iso2(self.lang) or "en"
        if src_code == tgt_code:
            return False
        a = self._norm_for_compare(src_text)
        b = self._norm_for_compare(out_text)
        if not a or not b:
            return False
        return a == b

    def translate(self, text: str) -> str:
        raise NotImplementedError


class MyMemoryClient(BaseTranslator):
    def translate(self, text: str) -> str:
        txt = (text or "").strip()
        if not txt:
            return ""
        cached = self._cache_get(txt)
        if cached is not None:
            return cached

        try:
            src = _to_iso2(self.src) or "en"
            tgt = _to_iso2(self.lang) or "zh"
            if tgt == "zh":
                tgt = "zh-CN"
            r = self._session.get(
                "https://api.mymemory.translated.net/get",
                params={"q": txt, "langpair": f"{src}|{tgt}"},
                timeout=4,
            )
            r.raise_for_status()
            js = r.json()
            out = (js.get("responseData") or {}).get("translatedText", "")
            if isinstance(out, str) and out.strip() and not self._looks_untranslated(txt, out):
                self._cache_put(txt, out)
                return out
            log.debug("MyMemory returned no usable translation")
        except Exception as e:
            log.warning("MyMemory request failed: %s", _describe_error(e))
        out = f"[no-translation] {txt}"
        self._cache_put(txt, out)
        return out


# What the DeepL status codes that users actually hit mean.
_DEEPL_STATUS_HINTS = {
    "HTTP 403": "the API key was rejected; check the key in Preferences",
    "HTTP 429": "too many requests; DeepL is rate limiting this key",
    "HTTP 456": "the character quota for this key is used up",
}


class DeepLClient(BaseTranslator):
    def __init__(
        self,
        auth_key: str,
        api_base: str = "https://api.deepl.com",
        target_lang: str = "ZH",
        source_lang: str = "EN",
        fallback_to_mymemory: bool = False,
    ):
        super().__init__(target_lang=target_lang, source_lang=source_lang)
        self.key = (auth_key or "").strip()
        self.base = api_base.rstrip("/")
        self.fallback = MyMemoryClient(target_lang=target_lang, source_lang=source_lang) if fallback_to_mymemory else None
        if not self.key:
            log.warning("DeepL is selected but no API key is set")

    def translate(self, text: str) -> str:
        txt = (text or "").strip()
        if not txt:
            return ""
        cached = self._cache_get(txt)
        if cached is not None:
            return cached

        if self.key:
            try:
                data = {
                    "text": txt,
                    "target_lang": self.lang,
                    "split_sentences": "0",
                    "preserve_formatting": "1",
                }
                if self.src:
                    data["source_lang"] = self.src
                # DeepL only accepts the key in this header. Sending it as an
                # `auth_key` form field, as this client used to, now gets HTTP 403.
                headers = {"Authorization": f"DeepL-Auth-Key {self.key}"}
                r = self._session.post(f"{self.base}/v2/translate", data=data, headers=headers, timeout=6)
                r.raise_for_status()
                js = r.json()
                out = js["translations"][0]["text"]
                if isinstance(out, str) and out.strip() and not self._looks_untranslated(txt, out):
                    self._cache_put(txt, out)
                    return out
                log.debug("DeepL returned no usable translation")
            except Exception as e:
                reason = _describe_error(e)
                hint = _DEEPL_STATUS_HINTS.get(reason)
                log.warning("DeepL request failed: %s%s", reason, f" ({hint})" if hint else "")

        if self.fallback:
            out = self.fallback.translate(txt)
        else:
            out = f"[no-translation] {txt}"
        self._cache_put(txt, out)
        return out


class LibreTranslateClient(BaseTranslator):
    def __init__(
        self,
        api_base: str = "http://127.0.0.1:5000",
        api_key: str = "",
        target_lang: str = "ZH",
        source_lang: str = "EN",
        fallback_to_mymemory: bool = True,
    ):
        super().__init__(target_lang=target_lang, source_lang=source_lang)
        self.base = (api_base or "http://127.0.0.1:5000").rstrip("/")
        self.key = (api_key or "").strip()
        self.fallback = MyMemoryClient(target_lang=target_lang, source_lang=source_lang) if fallback_to_mymemory else None

    def translate(self, text: str) -> str:
        txt = (text or "").strip()
        if not txt:
            return ""
        cached = self._cache_get(txt)
        if cached is not None:
            return cached

        try:
            payload = {
                "q": txt,
                "source": _to_iso2(self.src) or "auto",
                "target": _to_iso2(self.lang) or "zh",
                "format": "text",
            }
            if self.key:
                payload["api_key"] = self.key
            r = self._session.post(f"{self.base}/translate", json=payload, timeout=5)
            r.raise_for_status()
            js = r.json()
            out = js.get("translatedText", "")
            if isinstance(out, str) and out.strip() and not self._looks_untranslated(txt, out):
                self._cache_put(txt, out)
                return out
            log.debug("LibreTranslate returned no usable translation")
        except Exception as e:
            log.warning("LibreTranslate request failed: %s", _describe_error(e))

        if self.fallback:
            out = self.fallback.translate(txt)
        else:
            out = f"[no-translation] {txt}"
        self._cache_put(txt, out)
        return out


def build_translator(
    provider: str,
    target_lang: str,
    source_lang: str,
    deepl_key: str,
    deepl_api_base: str,
    libre_api_base: str,
    libre_key: str,
):
    p = (provider or "deepl").strip().lower()
    if p == "mymemory":
        return MyMemoryClient(target_lang=target_lang, source_lang=source_lang)
    if p == "libretranslate":
        return LibreTranslateClient(
            api_base=libre_api_base,
            api_key=libre_key,
            target_lang=target_lang,
            source_lang=source_lang,
            fallback_to_mymemory=True,
        )
    return DeepLClient(
        auth_key=deepl_key,
        api_base=deepl_api_base,
        target_lang=target_lang,
        source_lang=source_lang,
        fallback_to_mymemory=False,
    )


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
