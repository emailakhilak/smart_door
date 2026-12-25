"""Speaks on a background thread so the video never freezes."""
import queue
import sys
import threading


class Speaker:
    def __init__(self, enabled=True):
        self.enabled = enabled
        self.queue = queue.Queue(maxsize=3)
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def say(self, text):
        print(f"[VOICE] {text}")
        while True:
            try:
                self.queue.put_nowait(text)
                return
            except queue.Full:  # drop the oldest, stale message
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass

    def close(self):
        self.queue.put(None)
        self.thread.join(timeout=15)

    def _run(self):
        if self.enabled and sys.platform == "win32":
            import comtypes  # installed with pyttsx3; needed once per thread
            comtypes.CoInitialize()
        while (text := self.queue.get()) is not None:
            if not self.enabled:
                continue
            try:
                import pyttsx3
                engine = pyttsx3.init()
                engine.setProperty("rate", 150)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
                del engine
            except Exception as error:
                print(f"Voice error: {error}")
