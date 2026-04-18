"""
Text-to-Speech Module

Uses pyttsx3 for offline text-to-speech.
The assistant speaks responses back to users.
"""
import pyttsx3
import threading
import config

# Global TTS engine
_engine = None
_lock = threading.Lock()


def _get_engine():
    """Get a fresh TTS engine for the current thread."""
    engine = pyttsx3.init()
    engine.setProperty('rate', config.TTS_RATE)
    engine.setProperty('volume', config.TTS_VOLUME)
    
    # Try to select a female voice (for Cortana feel)
    voices = engine.getProperty('voices')
    for voice in voices:
        if "female" in voice.name.lower() or "zira" in voice.name.lower():
            engine.setProperty('voice', voice.id)
            break
    return engine


def speak(text):
    """
    Speak text aloud using TTS.
    
    Args:
        text: Text to speak
    """
    with _lock:
        try:
            engine = _get_engine()
            print(f"🔊 Cortana: {text}")
            engine.say(text)
            engine.runAndWait()
        except Exception as e:
            print(f"⚠️ TTS Error: {e}")
            print(f"🔊 Cortana (text only): {text}")


def speak_async(text):
    """
    Speak text in a separate thread (non-blocking).
    
    Args:
        text: Text to speak
    """
    thread = threading.Thread(target=speak, args=(text,), daemon=True)
    thread.start()
    return thread
