"""Minimal launcher GUI for simulation.py: webcam / video file / stop.

No business logic here — just starts/stops the simulation.py subprocess.
"""
import logging
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SIMULATION_PATH = Path(__file__).parent / "simulation.py"
VIDEO_FILETYPES = [("Video files", "*.mp4 *.avi *.mov"), ("All files", "*.*")]


class LauncherApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("EmoRobot")
        self.process: subprocess.Popen | None = None

        self.status_label = tk.Label(root, text="Очікування", width=30)
        self.status_label.pack(padx=20, pady=(15, 10))

        self.webcam_button = tk.Button(root, text="Запустити з вебкамери", width=25, command=self.start_webcam)
        self.webcam_button.pack(padx=20, pady=5)

        self.video_button = tk.Button(
            root, text="Відтворити відео з галереї", width=25, command=self.start_video_file
        )
        self.video_button.pack(padx=20, pady=5)

        self.stop_button = tk.Button(root, text="Стоп", width=25, command=self.stop, state=tk.DISABLED)
        self.stop_button.pack(padx=20, pady=(5, 15))

        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

    def start_webcam(self) -> None:
        self._start_simulation("webcam")

    def start_video_file(self) -> None:
        video_path = filedialog.askopenfilename(title="Виберіть відео", filetypes=VIDEO_FILETYPES)
        if not video_path:
            return
        self._start_simulation(video_path)

    def _start_simulation(self, source: str) -> None:
        if self.process is not None:
            logger.info("Simulation already running, ignoring start request")
            return

        logger.info("Starting simulation.py --source %s", source)
        self.process = subprocess.Popen([sys.executable, str(SIMULATION_PATH), "--source", source])

        self.status_label.config(text="Запущено")
        self.webcam_button.config(state=tk.DISABLED)
        self.video_button.config(state=tk.DISABLED)
        self.stop_button.config(state=tk.NORMAL)
        self._poll_process()

    def _poll_process(self) -> None:
        if self.process is None:
            return
        if self.process.poll() is not None:
            self._on_process_ended()
            return
        self.root.after(500, self._poll_process)

    def _on_process_ended(self) -> None:
        self.process = None
        self.status_label.config(text="Очікування")
        self.webcam_button.config(state=tk.NORMAL)
        self.video_button.config(state=tk.NORMAL)
        self.stop_button.config(state=tk.DISABLED)

    def stop(self) -> None:
        if self.process is None:
            return
        logger.info("Stopping simulation.py")
        self.process.terminate()
        self.process = None
        self._on_process_ended()

    def on_close(self) -> None:
        self.stop()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    LauncherApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
