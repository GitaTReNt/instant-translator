import json
import logging
import os
import platform

log = logging.getLogger(__name__)

APP_NAME = "GuiLiveSubs"

def app_support_dir() -> str:
    sys = platform.system()
    if sys == "Darwin":
        base = os.path.expanduser("~/Library/Application Support")
    elif sys == "Windows":
        base = os.getenv("APPDATA", os.path.expanduser("~"))
    else:
        base = os.getenv("XDG_CONFIG_HOME", os.path.expanduser("~/.config"))
    d = os.path.join(base, APP_NAME)
    os.makedirs(d, exist_ok=True)
    return d

SETTINGS_PATH = os.path.join(app_support_dir(), "settings.json")

DEFAULTS = {
    "deepl_key": "",
    "translator_provider": "deepl",
    "libre_api_base": "http://127.0.0.1:5000",
    "libre_key": "",
    "libre_autostart": False,
    "libre_launch_cmd": "",
    "libre_startup_timeout_sec": 25,
    "source_lang": "EN",
    "target_lang": "ZH",
    "show_source": True,
    "model_name": "tiny.en",
    "device": "cpu",
    "compute_type": "int8",
    "cpu_threads": 2,
    "word_timestamps": False,
    "low_power_mode": True,
    "min_chunk_ms": 600,
    "max_sil_ms": 350,
    "vad_thresh_mult": 2.5,
    "max_lines": 10,
    "font_size_src": 18,
    "font_size_tgt": 22,
    "save_txt": False,
    "save_txt_path": "",
    "save_srt": False,
    "save_srt_path": ""
}

def load_settings():
    try:
        with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        data = {}  # first run
    except Exception as e:
        log.warning("Could not read %s (%s); using default settings", SETTINGS_PATH, type(e).__name__)
        data = {}
    if not isinstance(data, dict):
        log.warning("%s does not hold a settings object; using default settings", SETTINGS_PATH)
        data = {}
    out = DEFAULTS.copy()
    out.update(data)
    return out

def save_settings(d: dict):
    data = DEFAULTS.copy()
    data.update(d or {})
    with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return data
