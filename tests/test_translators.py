"""The three translation clients, driven through a fake HTTP session."""
import logging

import pytest
import requests

from livesubs import translators
from livesubs.translators import DeepLClient, LibreTranslateClient, MyMemoryClient, build_translator

KEY = "0123abcd-secret-key:fx"
SPOKEN = "The mitochondria is the powerhouse of the cell"


def deepl(session, **kwargs):
    client = DeepLClient(auth_key=KEY, api_base="https://api-free.deepl.com", **kwargs)
    client._session = session
    return client


def deepl_ok(fake_response, text="你好，世界"):
    return fake_response({"translations": [{"detected_source_language": "EN", "text": text}]})


# ---------------------------------------------------------------- DeepL

def test_deepl_sends_the_key_in_the_authorization_header(fake_session, fake_response):
    session = fake_session(deepl_ok(fake_response))

    assert deepl(session).translate("Hello, world") == "你好，世界"

    (call,) = session.calls
    assert call["method"] == "POST"
    assert call["url"] == "https://api-free.deepl.com/v2/translate"
    assert call["headers"] == {"Authorization": f"DeepL-Auth-Key {KEY}"}
    # DeepL answers 403 to a key sent in the body; it must not come back.
    assert "auth_key" not in call["data"]
    assert KEY not in str(call["data"])
    assert call["data"]["text"] == "Hello, world"
    assert call["data"]["target_lang"] == "ZH"
    assert call["data"]["source_lang"] == "EN"


def test_deepl_leaves_out_the_source_language_for_auto_detect(fake_session, fake_response):
    session = fake_session(deepl_ok(fake_response))

    deepl(session, source_lang="AUTO").translate("Hello")

    assert "source_lang" not in session.calls[0]["data"]


def test_deepl_asks_for_american_english_when_the_target_is_plain_en(fake_session, fake_response):
    session = fake_session(deepl_ok(fake_response, "Hello"))

    deepl(session, source_lang="ZH", target_lang="EN").translate("你好")

    assert session.calls[0]["data"]["target_lang"] == "EN-US"


def test_deepl_rejected_key_is_reported_without_leaking_key_or_speech(fake_session, fake_response, caplog):
    session = fake_session(fake_response(status=403))

    with caplog.at_level(logging.DEBUG, logger="livesubs.translators"):
        out = deepl(session).translate(SPOKEN)

    assert out == f"[no-translation] {SPOKEN}"
    assert "DeepL request failed: HTTP 403" in caplog.text
    assert "API key was rejected" in caplog.text
    assert KEY not in caplog.text
    assert SPOKEN not in caplog.text


def test_deepl_network_failure_is_reported_by_error_type(fake_session, caplog):
    session = fake_session(requests.ConnectionError(f"Max retries exceeded with url: /v2/translate?q={SPOKEN}"))

    with caplog.at_level(logging.DEBUG, logger="livesubs.translators"):
        out = deepl(session).translate(SPOKEN)

    assert out == f"[no-translation] {SPOKEN}"
    assert "DeepL request failed: ConnectionError" in caplog.text
    assert SPOKEN not in caplog.text


def test_deepl_repeated_text_is_served_from_the_cache(fake_session, fake_response):
    session = fake_session(deepl_ok(fake_response))
    client = deepl(session)

    assert client.translate("Hello") == client.translate("Hello") == "你好，世界"

    assert len(session.calls) == 1


def test_deepl_output_that_merely_echoes_the_input_counts_as_untranslated(fake_session, fake_response):
    session = fake_session(deepl_ok(fake_response, "Hello, world!"))

    assert deepl(session).translate("hello world") == "[no-translation] hello world"


def test_deepl_without_a_key_makes_no_request(fake_session, caplog):
    session = fake_session()
    with caplog.at_level(logging.WARNING, logger="livesubs.translators"):
        client = DeepLClient(auth_key="  ")
    client._session = session

    assert client.translate("Hello") == "[no-translation] Hello"
    assert session.calls == []
    assert "no API key is set" in caplog.text


def test_empty_text_is_not_sent_anywhere(fake_session):
    session = fake_session()

    assert deepl(session).translate("   ") == ""
    assert session.calls == []


# ------------------------------------------------------- LibreTranslate

def libre(session, fallback_session=None, **kwargs):
    client = LibreTranslateClient(api_base="http://127.0.0.1:5000/", **kwargs)
    client._session = session
    if client.fallback is not None:
        client.fallback._session = fallback_session
    return client


def test_libretranslate_posts_json_with_two_letter_codes(fake_session, fake_response):
    session = fake_session(fake_response({"translatedText": "你好"}))

    assert libre(session, fallback_to_mymemory=False).translate("Hello") == "你好"

    (call,) = session.calls
    assert call["url"] == "http://127.0.0.1:5000/translate"
    assert call["json"] == {"q": "Hello", "source": "en", "target": "zh", "format": "text"}


def test_libretranslate_includes_the_api_key_only_when_one_is_set(fake_session, fake_response):
    session = fake_session(fake_response({"translatedText": "你好"}))

    libre(session, api_key="abc", fallback_to_mymemory=False).translate("Hello")

    assert session.calls[0]["json"]["api_key"] == "abc"


def test_libretranslate_uses_auto_as_the_source_when_detecting(fake_session, fake_response):
    session = fake_session(fake_response({"translatedText": "你好"}))

    libre(session, source_lang="AUTO", fallback_to_mymemory=False).translate("Hello")

    assert session.calls[0]["json"]["source"] == "auto"


def test_libretranslate_falls_back_to_mymemory_when_the_server_is_down(fake_session, fake_response, caplog):
    session = fake_session(requests.ConnectionError("connection refused"))
    fallback = fake_session(fake_response({"responseData": {"translatedText": "你好"}}))

    with caplog.at_level(logging.WARNING, logger="livesubs.translators"):
        out = libre(session, fallback).translate("Hello")

    assert out == "你好"
    assert len(fallback.calls) == 1
    assert "LibreTranslate request failed: ConnectionError" in caplog.text


def test_libretranslate_without_fallback_marks_the_line_untranslated(fake_session, fake_response):
    session = fake_session(fake_response(status=500))

    assert libre(session, fallback_to_mymemory=False).translate("Hello") == "[no-translation] Hello"


# ------------------------------------------------------------- MyMemory

def mymemory(session, **kwargs):
    client = MyMemoryClient(**kwargs)
    client._session = session
    return client


def test_mymemory_asks_for_simplified_chinese(fake_session, fake_response):
    session = fake_session(fake_response({"responseData": {"translatedText": "你好"}}))

    assert mymemory(session).translate("Hello") == "你好"

    (call,) = session.calls
    assert call["method"] == "GET"
    assert call["params"] == {"q": "Hello", "langpair": "en|zh-CN"}


def test_mymemory_failure_does_not_put_the_spoken_text_in_the_log(fake_session, caplog):
    # requests puts the full URL, query string included, in its error message.
    session = fake_session(requests.ConnectionError(f"Max retries exceeded with url: /get?q={SPOKEN}"))

    with caplog.at_level(logging.DEBUG, logger="livesubs.translators"):
        out = mymemory(session).translate(SPOKEN)

    assert out == f"[no-translation] {SPOKEN}"
    assert "MyMemory request failed: ConnectionError" in caplog.text
    assert SPOKEN not in caplog.text


def test_mymemory_rate_limit_is_reported_by_status(fake_session, fake_response, caplog):
    session = fake_session(fake_response(status=429))

    with caplog.at_level(logging.WARNING, logger="livesubs.translators"):
        mymemory(session).translate("Hello")

    assert "MyMemory request failed: HTTP 429" in caplog.text


# -------------------------------------------------------------- factory

@pytest.mark.parametrize("provider, expected", [
    ("deepl", DeepLClient),
    ("DeepL ", DeepLClient),
    ("libretranslate", LibreTranslateClient),
    ("mymemory", MyMemoryClient),
    ("", DeepLClient),
    ("something-else", DeepLClient),
])
def test_build_translator_picks_the_client(provider, expected):
    client = build_translator(
        provider=provider, target_lang="ZH", source_lang="EN", deepl_key=KEY,
        deepl_api_base="https://api.deepl.com", libre_api_base="http://127.0.0.1:5000", libre_key="",
    )
    assert type(client) is expected


def test_only_libretranslate_gets_the_mymemory_fallback():
    kwargs = dict(target_lang="ZH", source_lang="EN", deepl_key=KEY, deepl_api_base="https://api.deepl.com",
                  libre_api_base="http://127.0.0.1:5000", libre_key="")
    assert build_translator(provider="deepl", **kwargs).fallback is None
    assert isinstance(build_translator(provider="libretranslate", **kwargs).fallback, MyMemoryClient)


# ------------------------------------------------------- language codes

@pytest.mark.parametrize("code, expected", [
    ("ZH", "ZH"), ("zh-cn", "ZH"), ("CN", "ZH"), ("ZH-HANS", "ZH"),
    ("EN", "EN-US"), ("EN-GB", "EN-GB"), ("ja", "JA"),
    ("", "ZH"), (None, "ZH"), ("AUTO", "ZH"),
])
def test_target_language_codes(code, expected):
    assert translators._norm_lang(code, for_target=True) == expected


@pytest.mark.parametrize("code, expected", [
    ("EN", "EN"), ("EN-US", "EN"), ("en-gb", "EN"), ("ZH-CN", "ZH"),
    ("AUTO", ""), ("auto-detect", ""), ("", "EN"), (None, "EN"),
])
def test_source_language_codes(code, expected):
    assert translators._norm_lang(code, for_target=False) == expected


@pytest.mark.parametrize("code, expected", [("EN-US", "en"), ("ZH", "zh"), ("", ""), (None, "")])
def test_two_letter_code(code, expected):
    assert translators._to_iso2(code) == expected
