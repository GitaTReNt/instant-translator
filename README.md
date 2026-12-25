# LiveSubs (Windows / macOS)
Real-time Caption GUI: Whisper (faster-whisper) + selectable translator (DeepL / LibreTranslate / MyMemory), floating window with scrolling display (English top, translation bottom), optional saving to TXT/SRT.

## 1) install（conda）
```bash
conda env create -f environment.yml
conda activate guisubs
```

or pip：
```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell
# .venv\Scripts\Activate.ps1
python -m pip install --upgrade pip   # an editable install of this project needs pip 21.3 or newer
pip install -e .
```

## 2) run
```bash
livesubs
```
or `python -m livesubs`, which does the same and also works from a clone that only has the dependencies installed.

Upgrading from an older checkout: run `pip install -e .` once; `python app/main.py` no longer exists.

 GuiLiveSubs → Preferences… Select translator, set source/target language, then configure key/endpoint and save path;
 Start → Begin; 
 Toggle Overlay → Show/Hide floating subtitles.

Startup mode:
```bash
# use saved settings
livesubs --mode default

# local app mode (switch to LibreTranslate + auto-start local service)
livesubs --mode local

# cloud mode (switch to DeepL)
livesubs --mode cloud

# write debug-level detail to the log
livesubs --debug
```

## 3) options
- Device: CPU/auto/cuda (Windows users requiring GPU must first install CUDA 12.x + cuDNN 9, then set Device to cuda)
- Whisper: tiny.en (default, cooler), or base.en/small.en (higher quality but hotter)
- Source/Target: supports selecting source language and target language independently
- Performance:
  - Low power mode (recommended on laptops, reduces heat)
  - CPU threads limit
  - Optional word timestamps (better timing, higher CPU)
- Translator:
  - DeepL (cloud, best quality, requires DeepL API key)
  - LibreTranslate (supports local/self-hosted service, fastest when deployed locally)
  - MyMemory (free fallback, lower quality and less stable)
- Local app mode (for LibreTranslate):
  - Enable `App 启动模式：自动拉起本地 LibreTranslate` in Preferences
  - Optional custom launch command (default will try both `python -m libretranslate ...` and `libretranslate ...`)
  - Install local service package if needed: `pip install libretranslate`
- Scrolling display: Adjustable maximum lines and font size
- Save: Check TXT/SRT and select file path

## 4) logs
If captions or translations stop appearing, look at `livesubs.log`, which sits next to `settings.json`:
- Windows: `%APPDATA%\GuiLiveSubs\`
- macOS: `~/Library/Application Support/GuiLiveSubs/`
- Linux: `~/.config/GuiLiveSubs/`

Translation failures are logged by error type and HTTP status only (for example `DeepL request failed: HTTP 403`), so the log does not record what was said or your API key. The file rotates at 1 MB.

## 5) development
```bash
pip install -e ".[dev]"
pytest
ruff check .
```
The tests need no microphone, display, Whisper model or network access. On Linux, `sounddevice` needs the PortAudio library (`sudo apt-get install libportaudio2`) to capture audio; without it the app still starts and reports the problem when Start is pressed, and the tests run without it.

## 6) measuring latency
`livesubs-bench` replays a recording through the pipeline the app runs, with the file in place of the microphone, and reports how far behind the speech each caption would have appeared:
```bash
livesubs-bench lecture.wav --json before.json
```
For each caption, `spoken` is when its words were said, `heard` when the last audio it needed had arrived, `first` and `final` when text for it first appeared and when that text was final, `lag` the average age of its speech when text covering it appeared, and `+transl` the extra wait for the translation, all in seconds from the start of the recording. The summary under the rows gives the same lags over the whole recording (`speech -> text covering it` is the one to compare) and splits the wait after the last word into waiting for more audio, recognition and translation.

- Recording: a 16 kHz 16-bit WAV is read directly, anything else (m4a or mp3 from a phone, a WAV at another rate) is decoded and resampled by FFmpeg, which comes with the PyAV package. Start the recording with a second of room noise: the voice detector calibrates on the first second, as it does when the app starts. Speech the detector lost shows in the footer (`speech captioned up to 2.5 s of 4.7 s`).
- Settings: the defaults of a fresh install, not your saved ones, so two runs measure the same configuration. `--set model_name=base.en --set low_power_mode=false` changes a setting; `--saved-settings` starts from yours.
- Translation: none by default, so a run spends no API quota. `--translate-cost 0.4` shows what a translation call of 0.4 s per caption costs, without a key or the network; `--translate` uses the configured translator. With LibreTranslate the service has to be running already: the bench does not start it, and stops with a message if it does not answer.
- Clock: simulated by default. It runs at real speed while the pipeline computes and jumps over the waiting for speech, so a run takes as long as the computing does. `--realtime` plays the file at real speed through the threaded pipeline, as the app runs it, as a cross-check.
- Numbers compare between runs on one machine, not between machines.
- To try it without a recording of your own: `livesubs-bench tests/data/classroom_en.wav` runs a 13 s clip of synthetic speech that comes with the repository (`tests/data/README.md` says what is in it). The first run downloads the Whisper model, as the app does.
- The table and the JSON report contain the caption text; `--no-text` leaves it out. `livesubs-bench --help` lists the other options.
