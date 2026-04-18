"""
Noise Suppression Module

Uses the noisereduce library (spectral gating) for optional
noise reduction. Can be toggled on/off via config or UI.
"""
import numpy as np
import noisereduce as nr
import config


def suppress_noise(audio, sr=config.SAMPLE_RATE, stationary=True):
    """
    Apply spectral gating noise suppression to audio signal.
    
    Args:
        audio: numpy array of audio signal
        sr: Sample rate
        stationary: If True, assumes stationary noise (faster)
                    If False, uses non-stationary noise reduction
    
    Returns:
        numpy array of noise-suppressed audio
    """
    if not config.NOISE_SUPPRESSION_ENABLED:
        return audio
    
    # Apply noise reduction
    reduced = nr.reduce_noise(
        y=audio,
        sr=sr,
        stationary=stationary,
        prop_decrease=0.75,  # How much to reduce noise (0-1)
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH
    )
    
    return reduced


def get_spectrogram_data(audio, sr=config.SAMPLE_RATE):
    """
    Generate spectrogram data for visualization (before/after comparison).
    
    Args:
        audio: numpy array of audio signal
        sr: Sample rate
    
    Returns:
        dict with spectrogram data for plotting
    """
    import librosa
    
    # Compute spectrogram
    S = librosa.feature.melspectrogram(
        y=audio, sr=sr,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    
    return {
        "spectrogram": S_db.tolist(),
        "sr": sr,
        "hop_length": config.HOP_LENGTH
    }


def compare_with_without(audio, sr=config.SAMPLE_RATE):
    """
    Generate comparison data between original and noise-suppressed audio.
    
    Args:
        audio: numpy array of audio signal
        sr: Sample rate
    
    Returns:
        dict with original and suppressed spectrograms + stats
    """
    # Force noise suppression for comparison (regardless of toggle)
    suppressed = nr.reduce_noise(
        y=audio,
        sr=sr,
        stationary=True,
        prop_decrease=0.75,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH
    )
    
    original_rms = float(np.sqrt(np.mean(audio ** 2)))
    suppressed_rms = float(np.sqrt(np.mean(suppressed ** 2)))
    noise_reduction_db = 20 * np.log10(suppressed_rms / original_rms) if original_rms > 0 else 0
    
    return {
        "original_spectrogram": get_spectrogram_data(audio, sr),
        "suppressed_spectrogram": get_spectrogram_data(suppressed, sr),
        "original_rms": original_rms,
        "suppressed_rms": suppressed_rms,
        "noise_reduction_db": float(noise_reduction_db),
        "suppressed_audio": suppressed
    }
