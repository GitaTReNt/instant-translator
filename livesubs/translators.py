import logging
from collections import OrderedDict

import requests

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
