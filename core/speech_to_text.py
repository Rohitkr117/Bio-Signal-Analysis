"""
Speech-to-Text Module

Uses faster-whisper (CTranslate2 backend) for speech transcription.
Significantly faster and more memory-efficient than openai-whisper.
Records audio from microphone with voice activity detection.
"""
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel
import config

# Global Whisper model (loaded once)
_model = None


def load_model():
    """Load faster-whisper model (lazy initialization)."""
    global _model
    if _model is None:
        device = "cuda"
        compute_type = "float16"
        
        # Check CUDA availability
        try:
            import torch
            if not torch.cuda.is_available():
                device = "cpu"
                compute_type = "int8"
        except ImportError:
            device = "cpu"
            compute_type = "int8"
        
        print(f"[LOADING] Loading faster-whisper '{config.WHISPER_MODEL}' model on {device} ({compute_type})...")
        _model = WhisperModel(
            config.WHISPER_MODEL,
            device=device,
            compute_type=compute_type
        )
        print("[OK] Whisper model loaded.")
    return _model


def record_speech(max_duration=10, sr=config.SAMPLE_RATE):
    """
    Record speech from microphone with automatic silence detection.
    Stops when silence is detected for SILENCE_DURATION seconds.
    
    Args:
        max_duration: Maximum recording duration in seconds
        sr: Sample rate
    
    Returns:
        numpy array of recorded audio
    """
    print("[MIC] Recording... (speak now)")
    
    chunk_size = int(0.1 * sr)  # 100ms chunks
    max_chunks = int(max_duration * sr / chunk_size)
    
    audio_chunks = []
    silence_chunks = 0
    silence_limit = int(config.SILENCE_DURATION / 0.1)
    has_speech = False
    
    stream = sd.InputStream(
        samplerate=sr,
        channels=config.CHANNELS,
        dtype='float32',
        blocksize=chunk_size
    )
    
    with stream:
        for _ in range(max_chunks):
            chunk, overflowed = stream.read(chunk_size)
            chunk = chunk.flatten()
            audio_chunks.append(chunk)
            
            rms = np.sqrt(np.mean(chunk ** 2))
            
            if rms > config.SILENCE_THRESHOLD:
                has_speech = True
                silence_chunks = 0
            else:
                if has_speech:
                    silence_chunks += 1
            
            if has_speech and silence_chunks >= silence_limit:
                break
    
    audio = np.concatenate(audio_chunks)
    
    # Removed aggressive audio trim to prevent cutting off trailing words
    print(f"[DONE] Recorded {len(audio) / sr:.1f}s of audio")
    return audio


def transcribe(audio, sr=config.SAMPLE_RATE):
    """
    Transcribe audio using faster-whisper.
    
    Args:
        audio: numpy array of audio signal
        sr: Sample rate
    
    Returns:
        str: Transcribed text
    """
    model = load_model()
    
    # faster-whisper expects float32 audio
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    
    segments, info = model.transcribe(
        audio,
        language=config.WHISPER_LANGUAGE,
        beam_size=5,
        vad_filter=True
    )
    
    # Collect all segment texts
    text = " ".join(segment.text for segment in segments)
    return text.strip()


def transcribe_full(audio, sr=config.SAMPLE_RATE):
    """
    Full transcription with segment details.
    
    Args:
        audio: numpy array of audio signal
        sr: Sample rate
    
    Returns:
        dict with text, segments, and language info
    """
    model = load_model()
    
    if audio.dtype != np.float32:
        audio = audio.astype(np.float32)
    
    segments, info = model.transcribe(
        audio,
        language=config.WHISPER_LANGUAGE,
        beam_size=5,
        vad_filter=True
    )
    
    segment_list = []
    full_text_parts = []
    for segment in segments:
        segment_list.append({
            "start": segment.start,
            "end": segment.end,
            "text": segment.text
        })
        full_text_parts.append(segment.text)
    
    return {
        "text": " ".join(full_text_parts).strip(),
        "segments": segment_list,
        "language": info.language
    }
