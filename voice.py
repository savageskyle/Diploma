"""Voice module: speaks emotion-reaction phrases via pyttsx3.

The installed SAPI5 voices on this machine (Microsoft David/Zira, en-US)
cannot produce any audio for Cyrillic text at all — not mispronunciation,
but complete silence, confirmed by direct testing. So phrases are kept in
English (data/phrases_en.json). If a Ukrainian/Russian SAPI5 voice is ever
installed, point PHRASES_PATH at a Ukrainian phrase file and re-enable the
language search below.
"""
import json
import logging
import random
import threading
from pathlib import Path

import pythoncom
import pyttsx3

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)
logging.getLogger("comtypes").setLevel(logging.WARNING)

PHRASES_PATH = Path(__file__).parent / "data" / "phrases_en.json"
VOLUME = 0.5
RATE = 165  # default is 200; ~18% slower for clearer delivery

with open(PHRASES_PATH, "r", encoding="utf-8") as f:
    _phrases: dict[str, list[str]] = json.load(f)

_last_phrase: str | None = None
_lock = threading.Lock()
# pyttsx3.init() returns a process-wide cached engine singleton, so two
# overlapping _speak() calls on different threads would share one engine
# and crash with "run loop already started" — this lock serializes speech.
_speak_lock = threading.Lock()
_warned_no_ukrainian_voice = False


def _find_ukrainian_voice_id(engine: pyttsx3.Engine) -> str | None:
    for voice in engine.getProperty("voices"):
        languages = getattr(voice, "languages", None) or []
        haystack = " ".join(str(x) for x in languages) + " " + (voice.id or "") + " " + (voice.name or "")
        haystack = haystack.lower()
        if "uk" in haystack or "ukrain" in haystack:
            return voice.id
    return None


def _create_engine() -> pyttsx3.Engine:
    global _warned_no_ukrainian_voice
    engine = pyttsx3.init()
    engine.setProperty("volume", VOLUME)
    engine.setProperty("rate", RATE)
    voice_id = _find_ukrainian_voice_id(engine)
    if voice_id is None:
        if not _warned_no_ukrainian_voice:
            logger.warning("Ukrainian voice not found, using default voice")
            _warned_no_ukrainian_voice = True
    else:
        engine.setProperty("voice", voice_id)
    return engine


def _speak(text: str) -> None:
    pythoncom.CoInitialize()
    try:
        with _speak_lock:
            engine = _create_engine()
            engine.say(text)
            engine.runAndWait()
            engine.stop()
    finally:
        pythoncom.CoUninitialize()


def say(emotion: str) -> None:
    """Pick a random phrase for the emotion (not repeating the last one) and speak it in a background thread."""
    global _last_phrase
    variants = _phrases.get(emotion)
    if not variants:
        logger.warning("No phrases found for emotion: %s", emotion)
        return

    with _lock:
        choices = [p for p in variants if p != _last_phrase] or variants
        phrase = random.choice(choices)
        _last_phrase = phrase

    logger.info("Speaking (%s): %s", emotion, phrase)
    threading.Thread(target=_speak, args=(phrase,), daemon=True).start()


if __name__ == "__main__":
    import time

    for _ in range(3):
        say("happy")
        time.sleep(4)
