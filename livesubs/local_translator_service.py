import logging
import os
import shlex
import subprocess
import sys
import time
from urllib.parse import urlparse

import requests

log = logging.getLogger(__name__)


class LocalTranslatorService:
    """
    Manages an optional local LibreTranslate server process.
    """

    def __init__(self, base_url: str, launch_cmd: str = "", startup_timeout_sec: int = 25):
        self.base_url = (base_url or "http://127.0.0.1:5000").rstrip("/")
        self.launch_cmd = (launch_cmd or "").strip()
        self.startup_timeout_sec = int(max(3, startup_timeout_sec))
        self.proc = None
        self.started_by_app = False

    def _host_port(self):
        raw = self.base_url
        if "://" not in raw:
            raw = f"http://{raw}"
        p = urlparse(raw)
        host = p.hostname or "127.0.0.1"
        port = p.port or (443 if (p.scheme or "").lower() == "https" else 80)
        return host, port

    def _build_cmd(self):
        if self.launch_cmd:
            return [shlex.split(self.launch_cmd)]
        host, port = self._host_port()
        return [
            [sys.executable, "-m", "libretranslate", "--host", host, "--port", str(port)],
            ["libretranslate", "--host", host, "--port", str(port)],
        ]

    def is_running(self) -> bool:
        return bool(self.proc and self.proc.poll() is None)

    def healthcheck(self, timeout_sec: float = 1.5) -> bool:
        base = self.base_url
        try:
            r = requests.get(f"{base}/languages", timeout=timeout_sec)
            if r.status_code == 200:
                js = r.json()
                if isinstance(js, list):
                    return True
        except Exception as e:
            # Expected while the service is down or still starting.
            log.debug("LibreTranslate /languages probe failed: %s", type(e).__name__)
        try:
            r = requests.get(f"{base}/", timeout=timeout_sec)
            if r.status_code == 200 and "libretranslate" in (r.text or "").lower():
                return True
        except Exception as e:
            log.debug("LibreTranslate home page probe failed: %s", type(e).__name__)
        return False

    def start(self):
        if self.is_running():
            return True, "already-started"
        last_error = "未找到可用启动命令"
        for cmd in self._build_cmd():
            try:
                kwargs = {}
                if os.name == "nt":
                    kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
                self.proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    **kwargs,
                )
                self.started_by_app = True
                # Only the program name is logged: a custom launch command may carry an API key.
                log.info("Started local LibreTranslate with %s (pid %s)", cmd[0], self.proc.pid)
                return True, "started"
            except FileNotFoundError:
                last_error = f"启动命令不存在：{cmd[0]}"
                log.info("LibreTranslate launch command not found: %s", cmd[0])
                continue
            except Exception as e:
                last_error = f"无法启动本地翻译服务：{e}"
                log.warning("Could not launch LibreTranslate with %s: %s", cmd[0], type(e).__name__)
                continue
        return False, last_error

    def wait_ready(self):
        deadline = time.time() + self.startup_timeout_sec
        while time.time() < deadline:
            if self.healthcheck(timeout_sec=1.0):
                return True
            if self.proc and self.proc.poll() is not None:
                log.warning("Local LibreTranslate exited during startup with code %s", self.proc.returncode)
                return False
            time.sleep(0.4)
        log.warning("Local LibreTranslate did not answer within %s s", self.startup_timeout_sec)
        return False

    def ensure_running(self):
        if self.healthcheck():
            return True, "service-available"
        ok, msg = self.start()
        if not ok:
            return False, msg
        if self.wait_ready():
            return True, "service-started"
        return False, "本地翻译服务启动超时（请检查 libretranslate 是否已安装，并确认端口可用）"

    def stop(self):
        if not self.started_by_app:
            self.proc = None
            return
        p = self.proc
        self.proc = None
        self.started_by_app = False
        if not p or p.poll() is not None:
            return
        try:
            p.terminate()
            p.wait(timeout=3)
            log.info("Stopped local LibreTranslate")
        except Exception:
            log.warning("Local LibreTranslate did not stop when asked; killing it")
            try:
                p.kill()
            except Exception:
                log.exception("Could not kill local LibreTranslate (pid %s)", p.pid)
