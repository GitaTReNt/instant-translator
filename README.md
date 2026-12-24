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
The tests need no microphone, display, Whisper model or network access. On Linux, `sounddevice` needs the PortAudio library (`sudo apt-get install libportaudio2`) to run the app; the tests run without it.
