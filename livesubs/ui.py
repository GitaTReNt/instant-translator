# app/ui.py
from PyQt6.QtCore import Qt, QTimer, QRect
from PyQt6.QtGui import (
    QAction, QFont, QKeySequence, QShortcut, QColor,
    QCursor, QGuiApplication, QTextCursor
)
from PyQt6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QLabel, QMenuBar, QDialog,
    QFormLayout, QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox,
    QDialogButtonBox, QCheckBox, QFileDialog, QMessageBox, QTextBrowser,
    QPushButton, QHBoxLayout, QFrame, QToolButton, QGraphicsDropShadowEffect
)
import logging
import queue
import time

from livesubs.settings import load_settings, save_settings
from livesubs.asr_engine import AsrEngine
from livesubs.local_translator_service import LocalTranslatorService
from livesubs.srt_writer import TxtWriter, SrtWriter

log = logging.getLogger(__name__)

# ----------- 语言列表 -----------
LANGS = [
    ("ZH", "中文 (ZH)"),
    ("JA", "日本語 (JA)"),
    ("ES", "Español (ES)"),
    ("FR", "Français (FR)"),
    ("DE", "Deutsch (DE)"),
    ("KO", "한국어 (KO)"),
    ("EN-US", "English (US)"),
    ("EN-GB", "English (UK)")
]

SRC_LANGS = [
    ("AUTO", "Auto detect"),
    ("EN", "English"),
    ("ZH", "中文"),
    ("JA", "日本語"),
    ("ES", "Español"),
    ("FR", "Français"),
    ("DE", "Deutsch"),
    ("KO", "한국어"),
]

WHISPER_MODELS = [
    ("tiny.en", "tiny.en (fast)"),
    ("base.en", "base.en (balanced)"),
    ("small.en", "small.en (accurate)"),
    ("tiny", "tiny (multilingual fast)"),
    ("base", "base (multilingual balanced)"),
    ("small", "small (multilingual accurate)"),
]

TRANSLATORS = [
    ("deepl", "DeepL (cloud)"),
    ("libretranslate", "LibreTranslate (local/self-hosted)"),
    ("mymemory", "MyMemory (free)")
]

# ----------- 统一样式（深色、圆角、按钮）-----------
STYLE = """
QMainWindow { background-color: #0f172a; }
#HeroCard { background-color: rgba(255,255,255,0.06);
  border: 1px solid rgba(255,255,255,0.08); border-radius: 18px; }
QLabel#Title   { color: #e2e8f0; font-size: 26px; font-weight: 700; }
QLabel#Subtitle{ color: #94a3b8; font-size: 14px; }
QLabel#Summary { color: #a1a1aa; font-size: 12px; }
QToolButton { background-color: #1e293b; color: #e2e8f0;
  border: 1px solid rgba(255,255,255,0.10); border-radius: 12px;
  padding: 10px 16px; font-size: 15px; }
QToolButton:hover  { background-color: #334155; }
QToolButton:pressed{ background-color: #0ea5e9; color: #0b1020; }
QTextBrowser { background: transparent; color: white; border: 0; }
"""

# ================= Overlay（悬浮字幕窗口） =================
class Overlay(QWidget):
    BORDER = 8  # 边缘热区，支持拖拽改大小

    def __init__(self, max_lines=10, font_src=18, font_tgt=22):
        super().__init__()
        self.setWindowTitle("GuiLiveSubs Overlay")
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint |
            Qt.WindowType.Tool |
            Qt.WindowType.WindowStaysOnTopHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

        # 外层容器（带圆角背景）
        root = QFrame(self)
        root.setObjectName("overlayRoot")
        root.setStyleSheet("""
            QFrame#overlayRoot { background: rgba(10,16,28,0.92); border-radius: 14px; }
            QTextBrowser { background: transparent; color: #ffffff; border: 0; }
        """)
        lay0 = QVBoxLayout(self)
        lay0.setContentsMargins(0,0,0,0)
        lay0.addWidget(root)

        # 内部布局：上英文，下中文
        lay = QVBoxLayout(root)
        lay.setContentsMargins(16,12,16,12)
        lay.setSpacing(8)

        self.src_view = QTextBrowser(root)
        self.src_view.setFont(QFont("Segoe UI", font_src))
        self.src_view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        self.tgt_view = QTextBrowser(root)
        self.tgt_view.setFont(QFont("Segoe UI", font_tgt))
        self.tgt_view.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        lay.addWidget(self.src_view, 1)
        lay.addWidget(self.tgt_view, 1)
        lay.setStretch(0, 1)
        lay.setStretch(1, 1)
        # 保证目标框一定可见
        self.tgt_view.setMinimumHeight(40)
        self.tgt_view.setVisible(True)

        self.max_lines = int(max_lines)
        self._moving = False
        self._resizing = False
        self._resize_edges = (False, False, False, False)

    # ---------- 控制源文可见性 & 字体 ----------
    def set_show_source(self, show: bool):
        self.src_view.setVisible(bool(show))

    def set_fonts(self, font_src_size: int, font_tgt_size: int):
        self.src_view.setFont(QFont("Segoe UI", int(font_src_size)))
        self.tgt_view.setFont(QFont("Segoe UI", int(font_tgt_size)))

    # ---------- 文本追加 ----------
    def _append_text(self, view: QTextBrowser, text: str):
        if text is None:
            return
        txt = str(text).rstrip("\n")
        cur = view.textCursor()
        cur.movePosition(QTextCursor.MoveOperation.End)
        if view.toPlainText() and not view.toPlainText().endswith("\n"):
            cur.insertText("\n")
        cur.insertText(txt)
        cur.insertText("\n")
        view.setTextCursor(cur)

        # 控制最大行数（简单保守：超出就重写尾部 N 行）
        lines = view.toPlainText().splitlines()
        if len(lines) > self.max_lines:
            lines = lines[-self.max_lines:]
            view.setPlainText("\n".join(lines))

    def append(self, src: str, tgt: str):
        # 英文（可为空；是否显示由 set_show_source 控制）
        if src:
            self._append_text(self.src_view, src)
        # 中文：就算空也给一个占位，避免“看起来只有英文”
        if tgt is None or not str(tgt).strip():
            tgt = "[translating failed or empty]"
        self._append_text(self.tgt_view, tgt)

    def clear(self):
        self.src_view.clear()
        self.tgt_view.clear()

    # ---------- 自适应位置大小 ----------
    def resize_relative(self, w_ratio: float = 0.75, h_ratio: float = 0.10, bottom_margin: int = 20):
        screen = QGuiApplication.primaryScreen().availableGeometry()
        w = int(screen.width() * w_ratio)
        h = int(screen.height() * h_ratio)
        x = screen.x() + (screen.width() - w) // 2
        y = screen.y() + screen.height() - h - bottom_margin
        self.setGeometry(x, y, w, h)

    # ---------- 可拖拽移动/改大小 ----------
    def _hit_edges(self, pos):
        r = self.rect()
        L = abs(pos.x() - r.left())   <= self.BORDER
        R = abs(pos.x() - r.right())  <= self.BORDER
        T = abs(pos.y() - r.top())    <= self.BORDER
        B = abs(pos.y() - r.bottom()) <= self.BORDER
        return L, R, T, B

    def mousePressEvent(self, e):
        self._drag_origin_global = e.globalPosition().toPoint()
        self._origin_geom = self.geometry()
        L,R,T,B = self._hit_edges(e.position().toPoint())
        self._resizing = any([L,R,T,B])
        self._resize_edges = (L,R,T,B)
        self._moving = not self._resizing
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        pos = e.position().toPoint()
        L,R,T,B = self._hit_edges(pos)

        if self._resizing:
            delta = e.globalPosition().toPoint() - self._drag_origin_global
            g = QRect(self._origin_geom)
            if self._resize_edges[0]: g.setLeft(g.left() + delta.x())
            if self._resize_edges[1]: g.setRight(g.right() + delta.x())
            if self._resize_edges[2]: g.setTop(g.top() + delta.y())
            if self._resize_edges[3]: g.setBottom(g.bottom() + delta.y())
            g.setWidth(max(g.width(), 600))
            g.setHeight(max(g.height(), 180))
            self.setGeometry(g)
        elif self._moving:
            delta = e.globalPosition().toPoint() - self._drag_origin_global
            self.move(self._origin_geom.topLeft() + delta)
        else:
            if (L and T) or (R and B):
                QCursor.setShape(Qt.CursorShape.SizeFDiagCursor)
            elif (R and T) or (L and B):
                QCursor.setShape(Qt.CursorShape.SizeBDiagCursor)
            elif L or R:
                QCursor.setShape(Qt.CursorShape.SizeHorCursor)
            elif T or B:
                QCursor.setShape(Qt.CursorShape.SizeVerCursor)
            else:
                QCursor.setShape(Qt.CursorShape.ArrowCursor)
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        self._resizing = False
        self._moving = False
        super().mouseReleaseEvent(e)

# ================= 偏好设置对话框 =================
class Prefs(QDialog):
    def __init__(self, data):
        super().__init__()
        self.setWindowTitle("Preferences")
        self.data = data.copy()
        form = QFormLayout(self)

        self.cb_translator = QComboBox()
        for code, label in TRANSLATORS:
            self.cb_translator.addItem(label, code)
        tr = self.data.get("translator_provider", "deepl")
        tr_idx = next((i for i, (c, _) in enumerate(TRANSLATORS) if c == tr), 0)
        self.cb_translator.setCurrentIndex(tr_idx)
        form.addRow("Translator:", self.cb_translator)

        self.ed_key = QLineEdit(self.data.get("deepl_key",""))
        self.ed_key.setEchoMode(QLineEdit.EchoMode.Password)
        form.addRow("DeepL API Key:", self.ed_key)

        self.ed_libre_base = QLineEdit(self.data.get("libre_api_base", "http://127.0.0.1:5000"))
        form.addRow("LibreTranslate URL:", self.ed_libre_base)

        self.ed_libre_key = QLineEdit(self.data.get("libre_key",""))
        self.ed_libre_key.setEchoMode(QLineEdit.EchoMode.Password)
        form.addRow("Libre API Key (optional):", self.ed_libre_key)

        self.chk_libre_autostart = QCheckBox("App 启动模式：自动拉起本地 LibreTranslate")
        self.chk_libre_autostart.setChecked(bool(self.data.get("libre_autostart", False)))
        form.addRow(self.chk_libre_autostart)

        self.ed_libre_cmd = QLineEdit(self.data.get("libre_launch_cmd", ""))
        self.ed_libre_cmd.setPlaceholderText("默认: python -m libretranslate --host 127.0.0.1 --port 5000")
        form.addRow("Libre 启动命令:", self.ed_libre_cmd)

        self.sp_libre_timeout = QSpinBox()
        self.sp_libre_timeout.setRange(3, 180)
        self.sp_libre_timeout.setValue(int(self.data.get("libre_startup_timeout_sec", 25)))
        form.addRow("本地服务启动超时(s):", self.sp_libre_timeout)

        self.cb_src_lang = QComboBox()
        for code, label in SRC_LANGS:
            self.cb_src_lang.addItem(label, code)
        src_idx = next((i for i, (c, _) in enumerate(SRC_LANGS) if c == self.data.get("source_lang", "EN")), 1)
        self.cb_src_lang.setCurrentIndex(src_idx)
        form.addRow("Source Language:", self.cb_src_lang)

        self.cb_lang = QComboBox()
        for code,label in LANGS: self.cb_lang.addItem(label, code)
        idx = next((i for i,(c,_) in enumerate(LANGS) if c == self.data.get("target_lang", "ZH")), 0)
        self.cb_lang.setCurrentIndex(idx)
        form.addRow("Target Language:", self.cb_lang)

        self.cb_model = QComboBox()
        for code, label in WHISPER_MODELS:
            self.cb_model.addItem(label, code)
        model_val = self.data.get("model_name", "tiny.en")
        model_idx = next((i for i, (c, _) in enumerate(WHISPER_MODELS) if c == model_val), 0)
        self.cb_model.setCurrentIndex(model_idx)
        form.addRow("Whisper Model:", self.cb_model)

        self.sp_src = QSpinBox(); self.sp_src.setRange(10, 64); self.sp_src.setValue(int(self.data.get("font_size_src",18)))
        self.sp_tgt = QSpinBox(); self.sp_tgt.setRange(10, 72); self.sp_tgt.setValue(int(self.data.get("font_size_tgt",22)))
        form.addRow("Font size (source):", self.sp_src)
        form.addRow("Font size (target):", self.sp_tgt)

        self.sp_lines = QSpinBox(); self.sp_lines.setRange(1, 100); self.sp_lines.setValue(int(self.data.get("max_lines",10)))
        form.addRow("Max lines (rolling):", self.sp_lines)

        self.chk_show_src = QCheckBox("Show source (English) line")
        self.chk_show_src.setChecked(bool(self.data.get("show_source", True)))
        form.addRow(self.chk_show_src)

        # Saving
        self.chk_txt = QCheckBox("Save translation to TXT"); self.chk_txt.setChecked(bool(self.data.get("save_txt", False)))
        self.ed_txt = QLineEdit(self.data.get("save_txt_path",""))
        self.btn_txt = QPushButton("Browse…")
        self.btn_txt.clicked.connect(lambda: self._pick_path(self.ed_txt, "Text Files (*.txt);;All Files (*)"))
        row1 = QHBoxLayout(); row1.addWidget(self.chk_txt); row1.addWidget(self.ed_txt); row1.addWidget(self.btn_txt); form.addRow(row1)

        self.chk_srt = QCheckBox("Save captions to SRT"); self.chk_srt.setChecked(bool(self.data.get("save_srt", False)))
        self.ed_srt = QLineEdit(self.data.get("save_srt_path",""))
        self.btn_srt = QPushButton("Browse…")
        self.btn_srt.clicked.connect(lambda: self._pick_path(self.ed_srt, "SubRip (*.srt);;All Files (*)"))
        row2 = QHBoxLayout(); row2.addWidget(self.chk_srt); row2.addWidget(self.ed_srt); row2.addWidget(self.btn_srt); form.addRow(row2)

        # Advanced
        self.cb_device = QComboBox(); [self.cb_device.addItem(d, d) for d in ["cpu","cuda","auto"]]
        dv = self.data.get("device","cpu")
        self.cb_device.setCurrentIndex(["cpu","cuda","auto"].index(dv) if dv in ["cpu","cuda","auto"] else 0)
        form.addRow("Device:", self.cb_device)

        self.cb_compute = QComboBox(); [self.cb_compute.addItem(c, c) for c in ["int8","float32","float16"]]
        cv = self.data.get("compute_type","int8")
        self.cb_compute.setCurrentIndex(["int8","float32","float16"].index(cv) if cv in ["int8","float32","float16"] else 0)
        form.addRow("Compute Type:", self.cb_compute)

        self.sp_cpu_threads = QSpinBox()
        self.sp_cpu_threads.setRange(0, 16)
        self.sp_cpu_threads.setValue(int(self.data.get("cpu_threads", 2)))
        form.addRow("CPU Threads (0=auto):", self.sp_cpu_threads)

        self.chk_word_ts = QCheckBox("Word timestamps (more accurate, more CPU)")
        self.chk_word_ts.setChecked(bool(self.data.get("word_timestamps", False)))
        form.addRow(self.chk_word_ts)

        self.chk_low_power = QCheckBox("Low power mode (recommended on laptop)")
        self.chk_low_power.setChecked(bool(self.data.get("low_power_mode", True)))
        form.addRow(self.chk_low_power)

        self.sp_min = QSpinBox(); self.sp_min.setRange(200, 3000); self.sp_min.setValue(int(self.data.get("min_chunk_ms",600)))
        self.sp_sil = QSpinBox(); self.sp_sil.setRange(100, 2000); self.sp_sil.setValue(int(self.data.get("max_sil_ms",350)))
        self.sp_vad = QDoubleSpinBox(); self.sp_vad.setRange(1.0, 8.0); self.sp_vad.setSingleStep(0.1); self.sp_vad.setValue(float(self.data.get("vad_thresh_mult",2.5)))
        form.addRow("Min chunk (ms):", self.sp_min)
        form.addRow("Max silence (ms):", self.sp_sil)
        form.addRow("VAD threshold ×:", self.sp_vad)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        form.addRow(btns)
        self.cb_translator.currentIndexChanged.connect(self._on_translator_changed)
        self.chk_low_power.toggled.connect(self._on_low_power_changed)
        self._on_translator_changed()
        self._on_low_power_changed(self.chk_low_power.isChecked())

    def _on_translator_changed(self):
        provider = self.cb_translator.currentData()
        use_deepl = provider == "deepl"
        use_libre = provider == "libretranslate"
        self.ed_key.setEnabled(use_deepl)
        self.ed_libre_base.setEnabled(use_libre)
        self.ed_libre_key.setEnabled(use_libre)
        self.chk_libre_autostart.setEnabled(use_libre)
        self.ed_libre_cmd.setEnabled(use_libre)
        self.sp_libre_timeout.setEnabled(use_libre)

    def _on_low_power_changed(self, enabled: bool):
        self.chk_word_ts.setEnabled(not bool(enabled))

    def _pick_path(self, line: QLineEdit, filter_str: str):
        path,_ = QFileDialog.getSaveFileName(self, "Choose File", "", filter_str)
        if path: line.setText(path)

    def values(self):
        return dict(
            translator_provider=self.cb_translator.currentData(),
            deepl_key=self.ed_key.text().strip(),
            libre_api_base=self.ed_libre_base.text().strip(),
            libre_key=self.ed_libre_key.text().strip(),
            libre_autostart=bool(self.chk_libre_autostart.isChecked()),
            libre_launch_cmd=self.ed_libre_cmd.text().strip(),
            libre_startup_timeout_sec=int(self.sp_libre_timeout.value()),
            source_lang=self.cb_src_lang.currentData(),
            target_lang=self.cb_lang.currentData(),
            model_name=self.cb_model.currentData(),
            font_size_src=int(self.sp_src.value()),
            font_size_tgt=int(self.sp_tgt.value()),
            max_lines=int(self.sp_lines.value()),
            show_source=bool(self.chk_show_src.isChecked()),
            save_txt=bool(self.chk_txt.isChecked()),
            save_txt_path=self.ed_txt.text().strip(),
            save_srt=bool(self.chk_srt.isChecked()),
            save_srt_path=self.ed_srt.text().strip(),
            device=self.cb_device.currentData(),
            compute_type=self.cb_compute.currentData(),
            cpu_threads=int(self.sp_cpu_threads.value()),
            word_timestamps=bool(self.chk_word_ts.isChecked()),
            low_power_mode=bool(self.chk_low_power.isChecked()),
            min_chunk_ms=int(self.sp_min.value()),
            max_sil_ms=int(self.sp_sil.value()),
            vad_thresh_mult=float(self.sp_vad.value())
        )

# ================= 主窗口：英雄卡片 + 大按钮 + 摘要 =================
class MainWindow(QMainWindow):
    def __init__(self, startup_mode: str | None = None):
        super().__init__()
        self.setWindowTitle("GuiLiveSubs")
        self.resize(980, 560)
        self.setStyleSheet(STYLE)

        self.data = load_settings()
        if startup_mode == "local":
            self.data["translator_provider"] = "libretranslate"
            self.data["libre_autostart"] = True
        elif startup_mode == "cloud":
            self.data["translator_provider"] = "deepl"
            self.data["libre_autostart"] = False
        self.output_q = queue.Queue()
        self.engine = None
        self.local_translator = None

        # 悬浮字幕
        self.overlay = Overlay(
            self.data.get("max_lines",10),
            self.data.get("font_size_src",18),
            self.data.get("font_size_tgt",22)
        )
        self.overlay.set_show_source(self.data.get("show_source",True))

        # 菜单
        bar = QMenuBar(self); self.setMenuBar(bar)
        m = bar.addMenu("GuiLiveSubs")
        act_prefs = QAction("Preferences…", self); act_prefs.triggered.connect(self.show_prefs); m.addAction(act_prefs)
        m.addSeparator()
        self.act_start = QAction("Start", self); self.act_start.triggered.connect(self.start); m.addAction(self.act_start)
        self.act_stop  = QAction("Stop", self);  self.act_stop.triggered.connect(self.stop);  m.addAction(self.act_stop)
        m.addSeparator()
        act_overlay = QAction("Toggle Overlay", self); act_overlay.triggered.connect(self.toggle_overlay); m.addAction(act_overlay)

        # 快捷键
        QShortcut(QKeySequence("Ctrl+P"), self, activated=self.show_prefs)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self.toggle_overlay)
        QShortcut(QKeySequence("Ctrl+Shift+S"), self, activated=self.start)
        QShortcut(QKeySequence("Ctrl+Shift+X"), self, activated=self.stop)

        # —— 中心“英雄卡片”UI ——
        central = QWidget(); root = QVBoxLayout(central)
        root.setContentsMargins(28, 28, 28, 28); root.setSpacing(18)

        hero = QFrame(objectName="HeroCard")
        hero_lay = QVBoxLayout(hero); hero_lay.setContentsMargins(28, 24, 28, 24); hero_lay.setSpacing(16)

        # 阴影
        shadow = QGraphicsDropShadowEffect(self)
        shadow.setBlurRadius(40); shadow.setOffset(0, 18); shadow.setColor(QColor(0,0,0,140))
        hero.setGraphicsEffect(shadow)

        # 标题与副标题
        title = QLabel("GuiLiveSubs", objectName="Title")
        subtitle = QLabel(
            "Real-time captions and translation. Whisper + selectable translator. "
            "Floating overlay • Word-accurate SRT • Low-latency VAD",
            objectName="Subtitle"
        )
        subtitle.setWordWrap(True)

        # 大按钮区
        btn_row = QHBoxLayout(); btn_row.setSpacing(12)
        def big_button(text: str, tip: str):
            b = QToolButton()
            b.setText(text); b.setToolTip(tip)
            b.setMinimumHeight(44); b.setMinimumWidth(140)
            return b
        self.btn_start = big_button("▶ Start", "Start recognition & translation  (Ctrl+Shift+S)")
        self.btn_stop  = big_button("■ Stop",  "Stop  (Ctrl+Shift+X)")
        self.btn_overlay = big_button("▣ Overlay", "Show/Hide floating captions  (Ctrl+O)")
        self.btn_prefs   = big_button("⚙ Preferences", "Open preferences  (Ctrl+P)")
        self.btn_start.clicked.connect(self.start)
        self.btn_stop.clicked.connect(self.stop)
        self.btn_overlay.clicked.connect(self.toggle_overlay)
        self.btn_prefs.clicked.connect(self.show_prefs)
        btn_row.addWidget(self.btn_start)
        btn_row.addWidget(self.btn_stop)
        btn_row.addStretch(1)
        btn_row.addWidget(self.btn_overlay)
        btn_row.addWidget(self.btn_prefs)

        # 摘要信息
        self.lbl_summary = QLabel(objectName="Summary")
        self.lbl_summary.setWordWrap(True)
        self._refresh_summary_text()

        hero_lay.addWidget(title)
        hero_lay.addWidget(subtitle)
        hero_lay.addLayout(btn_row)
        hero_lay.addWidget(self.lbl_summary)

        root.addWidget(hero)
        self.setCentralWidget(central)

        # 状态栏+队列轮询
        self.txt_writer = None
        self.srt_writer = None
        self.timer = QTimer(self); self.timer.setInterval(120)
        self.timer.timeout.connect(self._drain); self.timer.start()

        # 初始按钮状态
        self._update_controls(running=False)

    # —— 交互逻辑 ——
    def _update_controls(self, running: bool):
        self.btn_start.setEnabled(not running); self.act_start.setEnabled(not running)
        self.btn_stop.setEnabled(running);      self.act_stop.setEnabled(running)

    def _refresh_summary_text(self):
        d = self.data
        provider = d.get("translator_provider", "deepl")
        src_lang = d.get("source_lang", "EN")
        parts = [
            f"Translator: {provider}",
            f"Lang: {src_lang} -> {d.get('target_lang','ZH')}",
            f"Model: {d.get('model_name','tiny.en')}",
            f"Device: {d.get('device','cpu')}/{d.get('compute_type','int8')}",
            f"CPU threads: {d.get('cpu_threads', 2)}",
            f"Chunk: {d.get('min_chunk_ms',600)}ms · Silence {d.get('max_sil_ms',350)}ms · VAD×{d.get('vad_thresh_mult',2.5)}",
            ("Save: TXT " + d.get('save_txt_path','')) if d.get('save_txt') else "Save: TXT off",
            ("SRT " + d.get('save_srt_path','')) if d.get('save_srt') else "SRT off",
            ("Source line: ON" if d.get('show_source', True) else "Source line: OFF"),
            ("Low power: ON" if d.get("low_power_mode", True) else "Low power: OFF"),
        ]
        if provider == "libretranslate":
            parts.append("Local app mode: ON" if d.get("libre_autostart", False) else "Local app mode: OFF")
        self.lbl_summary.setText(" · ".join(parts))

    def show_prefs(self):
        dlg = Prefs(self.data)
        if dlg.exec():
            self.data = save_settings(dlg.values())
            self.overlay.set_show_source(self.data.get("show_source", True))
            self.overlay.set_fonts(self.data.get("font_size_src", 18), self.data.get("font_size_tgt", 22))
            self._refresh_summary_text()
            self.statusBar().showMessage("Preferences saved", 2000)

    def _close_writers(self):
        if self.txt_writer:
            self.txt_writer.close()
            self.txt_writer = None
        if self.srt_writer:
            self.srt_writer.close()
            self.srt_writer = None

    def _clear_output_queue(self):
        while True:
            try:
                self.output_q.get_nowait()
            except queue.Empty:
                break

    def _stop_local_translator(self):
        if self.local_translator:
            self.local_translator.stop()
            self.local_translator = None

    def _ensure_local_translator(self):
        if self.local_translator:
            if self.local_translator.healthcheck():
                return True
            self._stop_local_translator()

        svc = LocalTranslatorService(
            base_url=self.data.get("libre_api_base", "http://127.0.0.1:5000"),
            launch_cmd=self.data.get("libre_launch_cmd", ""),
            startup_timeout_sec=int(self.data.get("libre_startup_timeout_sec", 25)),
        )

        if svc.healthcheck():
            self.local_translator = svc
            return True

        if not self.data.get("libre_autostart", False):
            QMessageBox.warning(
                self,
                "LibreTranslate Unreachable",
                "当前 LibreTranslate 服务不可达。\n"
                "请先手动启动本地服务，或在 Preferences 里开启“App 启动模式”。",
            )
            return False

        self.statusBar().showMessage("正在启动本地翻译服务…", 5000)
        ok, msg = svc.ensure_running()
        if not ok:
            QMessageBox.critical(
                self,
                "Local Translator Start Failed",
                "本地翻译服务启动失败：\n"
                f"{msg}\n\n"
                "你可以安装后重试：pip install libretranslate",
            )
            return False

        self.local_translator = svc
        return True

    def start(self):
        if self.engine:
            return
        provider = self.data.get("translator_provider", "deepl")
        if provider == "deepl" and not self.data.get("deepl_key"):
            QMessageBox.warning(self, "Missing API Key", "请在 Preferences 里填写 DeepL API Key")
            return
        if self.data.get("save_txt") and not self.data.get("save_txt_path"):
            QMessageBox.warning(self, "Missing TXT Path", "已启用 TXT 保存，但未设置保存路径。")
            return
        if self.data.get("save_srt") and not self.data.get("save_srt_path"):
            QMessageBox.warning(self, "Missing SRT Path", "已启用 SRT 保存，但未设置保存路径。")
            return
        if provider == "libretranslate":
            if not self._ensure_local_translator():
                return
        else:
            self._stop_local_translator()

        self._clear_output_queue()
        self.overlay.clear()

        try:
            if self.data.get("save_txt"):
                self.txt_writer = TxtWriter(self.data["save_txt_path"])
                self.txt_writer.open()
            else:
                self.txt_writer = None

            if self.data.get("save_srt"):
                self.srt_writer = SrtWriter(self.data["save_srt_path"], session_start_monotonic=time.monotonic())
                self.srt_writer.open()
            else:
                self.srt_writer = None
        except Exception as e:
            log.exception("Could not open the TXT/SRT output file")
            self._close_writers()
            QMessageBox.critical(self, "Save Error", f"无法打开保存文件：\n{e}")
            return

        try:
            source_lang = self.data.get("source_lang", "EN")
            model_name = self.data.get("model_name", "tiny.en")
            min_chunk_ms = int(self.data.get("min_chunk_ms", 600))
            max_sil_ms = int(self.data.get("max_sil_ms", 350))
            cpu_threads = int(self.data.get("cpu_threads", 2))
            word_timestamps = bool(self.data.get("word_timestamps", False))
            low_power_mode = bool(self.data.get("low_power_mode", True))
            if low_power_mode:
                if model_name in {"base.en", "base"}:
                    model_name = "tiny.en" if model_name.endswith(".en") else "tiny"
                min_chunk_ms = max(min_chunk_ms, 900)
                max_sil_ms = max(max_sil_ms, 450)
                word_timestamps = False
                if cpu_threads <= 0:
                    cpu_threads = 2
            if source_lang == "AUTO" and model_name.endswith(".en"):
                model_name = model_name.replace(".en", "")

            self.engine = AsrEngine(
                output_q=self.output_q,
                deepl_key=self.data.get("deepl_key", ""),
                source_lang=source_lang,
                target_lang=self.data.get("target_lang", "ZH"),
                model_name=model_name,
                device=self.data.get("device", "cpu"),
                compute_type=self.data.get("compute_type", "int8"),
                cpu_threads=cpu_threads,
                word_timestamps=word_timestamps,
                min_chunk_ms=min_chunk_ms,
                max_sil_ms=max_sil_ms,
                vad_thresh_mult=float(self.data.get("vad_thresh_mult", 2.5)),
                api_base="https://api-free.deepl.com" if self.data.get("deepl_key", "").endswith(":fx") else "https://api.deepl.com",
                translator_provider=provider,
                libre_api_base=self.data.get("libre_api_base", "http://127.0.0.1:5000"),
                libre_key=self.data.get("libre_key", ""),
            )
            self.engine.start()
        except Exception as e:
            log.exception("The recognition engine failed to start")
            self.engine = None
            self._close_writers()
            self._stop_local_translator()
            QMessageBox.critical(self, "Engine Error", f"启动失败：\n{e}")
            return
        self.overlay.resize_relative(0.75, 0.10)  # 75%×10% 自适应
        self.overlay.show()
        self._update_controls(running=True)
        self.statusBar().showMessage("Running…", 3000)
        log.info("Capture started")

    def stop(self):
        if self.engine:
            self.engine.stop()
            self.engine = None
            log.info("Capture stopped")
        self._close_writers()
        self._update_controls(running=False)
        self.statusBar().showMessage("Stopped.", 2000)

    def toggle_overlay(self):
        if self.overlay.isVisible():
            self.overlay.hide()
        else:
            self.overlay.resize_relative(0.75, 0.10)
            self.overlay.show()

    def _drain(self):
        # 从引擎队列取出识别/翻译结果并显示，写入 TXT/SRT
        while True:
            try:
                item = self.output_q.get_nowait()
            except queue.Empty:
                break

            try:
                st = float(item.get("start", 0.0) or 0.0)
                et = float(item.get("end", st) or st)
                raw_src = item.get("src", "")
                raw_tgt = item.get("tgt", None)
                show_src = self.data.get("show_source", True)
                src_line = raw_src if show_src else ""
                tgt_line = raw_tgt
                src_cmp = str(raw_src).strip().lower()
                tgt_cmp = str(raw_tgt).strip().lower() if raw_tgt is not None else ""
                target_iso = str(self.data.get("target_lang", "ZH")).upper()
                if src_cmp and tgt_cmp and src_cmp == tgt_cmp and target_iso not in {"EN", "EN-US", "EN-GB"}:
                    tgt_line = f"[untranslated] {raw_tgt}"
                self.overlay.append(src_line, tgt_line)

                tgt_for_save = "" if raw_tgt is None else str(raw_tgt)
                if self.txt_writer:
                    # Save full source text regardless of display preference.
                    self.txt_writer.write_line(raw_src, tgt_for_save)
                if self.srt_writer:
                    self.srt_writer.write_caption(st, et, raw_src, tgt_for_save)
            except Exception as e:
                log.exception("Could not display or save a caption")
                self.statusBar().showMessage(f"Output error: {e}", 3000)

    def closeEvent(self, e):
        self.stop()
        self._stop_local_translator()
        super().closeEvent(e)
