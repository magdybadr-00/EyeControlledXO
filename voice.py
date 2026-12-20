"""Optional offline voice commands. The game plays the same without them."""

import json
import queue
import shutil
import ssl
import sys
import threading
import urllib.request
import zipfile
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
MODEL_NAME = "vosk-model-small-en-us-0.15"
MODEL_DIR = PROJECT_DIR / MODEL_NAME
MODEL_URL = f"https://alphacephei.com/vosk/models/{MODEL_NAME}.zip"

# Every word must be heard at least this clearly, so background talk is ignored.
MIN_CONFIDENCE = 0.6

PHRASES = {
    "restart": "restart",
    "repeat": "restart",
    "play again": "restart",
    "new game": "restart",
    "pause": "pause",
    "resume": "resume",
    "continue": "resume",
    "center": "center",
    "quit": "quit",
    "exit": "quit",
    "easy": "easy",
    "medium": "medium",
    "hard": "hard",
    "head": "head",
    "head mode": "head",
    "eyes": "eyes",
    "eye mode": "eyes",
}


def command_from_result(result):
    """Turn a Vosk result into a command, or None if it is unclear or not a command."""
    words = result.get("result") or []
    if not words or min(word.get("conf", 0.0) for word in words) < MIN_CONFIDENCE:
        return None
    return PHRASES.get(" ".join(result.get("text", "").split()))


class VoiceCommands:
    """Listens on the default microphone in a background thread."""

    def __init__(self, enabled=True):
        self.commands = queue.Queue()
        self.stop_event = threading.Event()
        self.thread = None
        if enabled:
            self.thread = threading.Thread(target=self._listen, name="eye-xo-voice", daemon=True)
            self.thread.start()

    def poll(self):
        try:
            return self.commands.get_nowait()
        except queue.Empty:
            return None

    def close(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=2.0)

    def _listen(self):
        try:
            import sounddevice
            from vosk import KaldiRecognizer, Model, SetLogLevel
        except ImportError as error:
            print(f"Voice commands off: {error}")
            return
        if not MODEL_DIR.is_dir():
            print("Voice commands off: run 'python voice.py --download' once.")
            return

        SetLogLevel(-1)
        audio = queue.Queue()
        # Microphone, driver and model errors vary by platform; any of them only turns voice off.
        try:
            sample_rate = int(sounddevice.query_devices(kind="input")["default_samplerate"])
            recognizer = KaldiRecognizer(
                Model(str(MODEL_DIR)),
                sample_rate,
                json.dumps(list(PHRASES) + ["[unk]"])
            )
            recognizer.SetWords(True)
            with sounddevice.RawInputStream(
                samplerate=sample_rate,
                blocksize=sample_rate // 4,
                dtype="int16",
                channels=1,
                callback=lambda data, frames, timing, status: audio.put(bytes(data))
            ):
                print("Voice commands on: " + ", ".join(sorted(set(PHRASES))))
                while not self.stop_event.is_set():
                    try:
                        chunk = audio.get(timeout=0.2)
                    except queue.Empty:
                        continue
                    if recognizer.AcceptWaveform(chunk):
                        command = command_from_result(json.loads(recognizer.Result()))
                        if command is not None:
                            print(f"Voice command: {command}")
                            self.commands.put(command)
        except Exception as error:
            print(f"Voice commands off: {error}")


def download_model():
    if MODEL_DIR.is_dir():
        print(f"Voice model already installed in {MODEL_DIR}")
        return
    archive = PROJECT_DIR / f"{MODEL_NAME}.zip"
    print(f"Downloading {MODEL_URL} (about 40 MB)...")
    # python.org builds for macOS ship without certificates; certifi comes with vosk.
    import certifi
    context = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(MODEL_URL, context=context, timeout=60) as response, open(archive, "wb") as file:
        shutil.copyfileobj(response, file)
    with zipfile.ZipFile(archive) as model_zip:
        model_zip.extractall(PROJECT_DIR)
    archive.unlink()
    print(f"Voice model installed in {MODEL_DIR}")


if __name__ == "__main__":
    if "--download" in sys.argv:
        download_model()
    else:
        print("Usage: python voice.py --download")
