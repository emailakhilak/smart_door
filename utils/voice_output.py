import pyttsx3
import threading

_lock = threading.Lock()

def speak(text):
    print(f"[VOICE] {text}")
    
    def _run():
        with _lock:
            try:
                engine = pyttsx3.init()
                engine.setProperty('rate', 140)
                engine.setProperty('volume', 1.0)
                engine.say(text)
                engine.runAndWait()
                engine.stop()
            except Exception as e:
                print(f"Voice error: {e}")
    
    t = threading.Thread(target=_run, daemon=True)
    t.start()
    t.join()  # Wait for speech to fully complete before returning