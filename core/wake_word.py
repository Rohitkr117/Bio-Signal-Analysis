"""
Wake Word Detection — Keyword Spotting with Fuzzy Matching

Uses Whisper to transcribe short audio chunks, then checks
for wake words ("hey cortana", etc.) using fuzzy string matching.
No external API keys required.
"""
import numpy as np
import sounddevice as sd
from rapidfuzz import fuzz
import config


def check_wake_word(text):
    """
    Check if transcribed text contains a wake word using fuzzy matching.
    
    Args:
        text: Transcribed text string
    
    Returns:
        (bool, str): (wake_word_detected, matched_wake_word)
    """
    text_lower = text.lower().strip()
    
    # Check each wake word
    for wake_word in config.WAKE_WORDS:
        # Check if wake word appears in the text
        # Use partial ratio for substring matching
        ratio = fuzz.partial_ratio(wake_word, text_lower)
        if ratio >= config.WAKE_WORD_THRESHOLD:
            return True, wake_word
    
    # Also check token-level matching (more robust)
    words = text_lower.split()
    for i in range(len(words)):
        for wake_word in config.WAKE_WORDS:
            wake_parts = wake_word.split()
            if i + len(wake_parts) <= len(words):
                segment = " ".join(words[i:i + len(wake_parts)])
                ratio = fuzz.ratio(segment, wake_word)
                if ratio >= config.WAKE_WORD_THRESHOLD:
                    return True, wake_word
    
    return False, ""


def extract_command_after_wake_word(text):
    """
    Extract the command portion after the wake word.
    
    Args:
        text: Full transcribed text including wake word
    
    Returns:
        str: Command text after the wake word
    """
    text_lower = text.lower().strip()
    
    # Try to find and remove wake word
    for wake_word in sorted(config.WAKE_WORDS, key=len, reverse=True):
        # Find best fuzzy match position
        wake_parts = wake_word.split()
        words = text_lower.split()
        original_words = text.strip().split()
        
        for i in range(len(words)):
            if i + len(wake_parts) <= len(words):
                segment = " ".join(words[i:i + len(wake_parts)])
                ratio = fuzz.ratio(segment, wake_word)
                if ratio >= config.WAKE_WORD_THRESHOLD:
                    # Return everything after the wake word
                    remaining = " ".join(original_words[i + len(wake_parts):])
                    return remaining.strip()
    
    return text.strip()


def record_chunk(duration=2.0, sr=config.SAMPLE_RATE):
    """
    Record a short audio chunk from the microphone.
    
    Args:
        duration: Recording duration in seconds
        sr: Sample rate
    
    Returns:
        numpy array of audio signal
    """
    audio = sd.rec(
        int(duration * sr),
        samplerate=sr,
        channels=config.CHANNELS,
        dtype='float32'
    )
    sd.wait()
    return audio.flatten()


def listen_for_wake_word(whisper_model, sr=config.SAMPLE_RATE, chunk_duration=2.5):
    """
    Continuously listen for wake word using faster-whisper + fuzzy matching.
    
    Args:
        whisper_model: Loaded faster-whisper WhisperModel
        sr: Sample rate
        chunk_duration: Duration of each listening chunk
    
    Returns:
        (str, numpy array): (command_text_after_wake_word, audio_chunk)
    """
    print(f"\n[MIC] Listening for wake word (say 'Hey {config.ASSISTANT_NAME}')...")
    
    while True:
        # Record chunk
        audio = record_chunk(duration=chunk_duration, sr=sr)
        
        # Check if there's meaningful audio (not just silence)
        rms = np.sqrt(np.mean(audio ** 2))
        if rms < config.SILENCE_THRESHOLD:
            continue
        
        # Transcribe with faster-whisper
        segments, info = whisper_model.transcribe(
            audio,
            language=config.WHISPER_LANGUAGE,
            beam_size=5,
            vad_filter=True
        )
        text = " ".join(segment.text for segment in segments).strip()
        
        # Whisper notoriously hallucinates "Thanks" on pure silence
        clean = text.lower().replace('.', '').replace(',', '').replace('!', '').strip()
        if not text or clean in ["thank you", "thanks", "thank you for watching", "thanks for watching", "you"]:
            continue
            
        print(f"[WAKE-MIC] Heard: '{text}'")
        
        # Check for wake word
        detected, matched = check_wake_word(text)
        if detected:
            print(f"[OK] Wake word detected: '{matched}' in '{text}'")
            command = extract_command_after_wake_word(text)
            return command, audio
