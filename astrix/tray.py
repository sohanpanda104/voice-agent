"""A tray icon that runs Astrix in the background.

    venv-voice\\Scripts\\pythonw.exe -m astrix.tray      (or double-click "Start Astrix.bat")

Menu: Open Astrix, Restart, Open logs, Start with Windows, Quit. Quit shuts the server
down cleanly, which also unloads the LLM from the GPU.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from astrix.config import ROOT, settings

LOG_DIR = ROOT / "logs"
URL = f"http://127.0.0.1:{settings.port}/"
STARTUP_FILE = Path(os.environ.get("APPDATA", "")) / "Microsoft/Windows/Start Menu/Programs/Startup/Astrix.vbs"


def server_is_up(timeout: float = 1.0) -> bool:
    try:
        with urllib.request.urlopen(URL + "api/info", timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


class ServerProcess:
    def __init__(self):
        self.process: subprocess.Popen | None = None

    def start(self) -> None:
        if server_is_up() or (self.process and self.process.poll() is None):
            return
        LOG_DIR.mkdir(exist_ok=True)
        log = open(LOG_DIR / "astrix.log", "a", encoding="utf-8")
        python = Path(sys.executable).with_name("python.exe")  # pythonw has no console for signals
        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        self.process = subprocess.Popen(
            [str(python if python.exists() else sys.executable), "-m", "astrix.server"],
            cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, creationflags=flags,
            env={**os.environ, "HF_HUB_DISABLE_SYMLINKS_WARNING": "1", "PYTHONIOENCODING": "utf-8"},
        )

    def wait_until_ready(self, seconds: float = 240) -> bool:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if server_is_up():
                return True
            if self.process and self.process.poll() is not None:
                return False
            time.sleep(1)
        return False

    def stop(self) -> None:
        """Ask for a clean shutdown (frees the GPU); force it only if that stalls."""
        if not self.process or self.process.poll() is not None:
            return
        try:
            request = urllib.request.Request(URL + "api/shutdown", data=b"", method="POST")
            urllib.request.urlopen(request, timeout=30)
            self.process.wait(timeout=30)
        except Exception:
            try:
                if sys.platform == "win32":
                    self.process.send_signal(signal.CTRL_BREAK_EVENT)
                else:
                    self.process.terminate()
                self.process.wait(timeout=10)
            except Exception:
                self.process.kill()
                _unload_llm()
        except Exception:
            self.process.kill()
            _unload_llm()
        self.process = None


def _unload_llm() -> None:
    import json

    try:
        base = settings.llm_base_url.removesuffix("/").removesuffix("/v1")
        body = json.dumps({"model": settings.llm_model, "keep_alive": "0"}).encode()
        urllib.request.urlopen(urllib.request.Request(base + "/api/generate", data=body,
                                                      headers={"Content-Type": "application/json"}), timeout=10)
    except Exception:
        pass


def starts_with_windows() -> bool:
    return STARTUP_FILE.exists()


def set_start_with_windows(enabled: bool) -> None:
    if not enabled:
        STARTUP_FILE.unlink(missing_ok=True)
        return
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    STARTUP_FILE.parent.mkdir(parents=True, exist_ok=True)
    STARTUP_FILE.write_text(
        'Set shell = CreateObject("WScript.Shell")\r\n'
        f'shell.CurrentDirectory = "{ROOT}"\r\n'
        f'shell.Run """{pythonw}"" -m astrix.tray", 0, False\r\n',
        encoding="utf-8",
    )


def icon_image(size: int = 64):
    from PIL import Image, ImageDraw

    image = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((2, 2, size - 2, size - 2), fill=(139, 124, 255, 255))
    draw.ellipse((size * 0.22, size * 0.18, size * 0.5, size * 0.42), fill=(214, 207, 255, 255))
    return image


def main() -> None:
    import pystray

    server = ServerProcess()

    def open_page(*_):
        webbrowser.open(URL)

    def restart(*_):
        server.stop()
        server.start()
        threading.Thread(target=lambda: server.wait_until_ready() and None, daemon=True).start()

    def open_logs(*_):
        LOG_DIR.mkdir(exist_ok=True)
        os.startfile(LOG_DIR)  # noqa: S606 - opens the folder in Explorer

    def toggle_startup(_icon, _item):
        set_start_with_windows(not starts_with_windows())

    def quit_all(icon, _item):
        icon.title = "Astrix is shutting down…"
        server.stop()
        icon.stop()

    icon = pystray.Icon(
        "astrix", icon_image(), "Astrix is starting…",
        menu=pystray.Menu(
            pystray.MenuItem("Open Astrix", open_page, default=True),
            pystray.MenuItem("Restart", restart),
            pystray.MenuItem("Open logs", open_logs),
            pystray.MenuItem("Start with Windows", toggle_startup, checked=lambda _item: starts_with_windows()),
            pystray.Menu.SEPARATOR,
            pystray.MenuItem("Quit", quit_all),
        ),
    )

    def boot():
        server.start()
        if server.wait_until_ready():
            icon.title = "Astrix: click to open"
            open_page()
        else:
            icon.title = "Astrix could not start; see Open logs"

    threading.Thread(target=boot, daemon=True).start()
    icon.run()


if __name__ == "__main__":
    main()
