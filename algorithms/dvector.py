"""
d-vector (GE2E) Speaker Identification Algorithm

Uses Resemblyzer's pre-trained encoder to extract d-vector
speaker embeddings and compares using cosine similarity.
Based on Google's Generalized End-to-End Loss approach.
"""
import time
import os
import numpy as np
from scipy.spatial.distance import cosine
import config

# Global encoder (loaded once)
_encoder = None


def _get_encoder():
    """Lazy-load the Resemblyzer voice encoder."""
    global _encoder
    if _encoder is None:
        from resemblyzer import VoiceEncoder
        _encoder = VoiceEncoder(device="cuda" if _check_cuda() else "cpu")
    return _encoder


def _check_cuda():
    """Check if CUDA is available."""
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def extract_embedding(audio, sr=config.SAMPLE_RATE):
    """
    Extract d-vector speaker embedding from audio.
    
    Args:
        audio: numpy array of audio signal
        sr: Sample rate
    
    Returns:
        numpy array of shape (256,) — speaker embedding
    """
    from resemblyzer import preprocess_wav
    
    encoder = _get_encoder()
    
    # Preprocess: normalize, trim silence
    processed = preprocess_wav(audio, source_sr=sr)
    
    # Extract embedding
    embedding = encoder.embed_utterance(processed)
    
    return embedding


def enroll(speaker_name, audio_samples, sr=config.SAMPLE_RATE):
    """
    Enroll a speaker by computing and storing mean embedding.
    
    Args:
        speaker_name: Name/ID of the speaker
        audio_samples: List of numpy arrays (audio signals)
        sr: Sample rate
    
    Returns:
        Path to saved embedding
    """
    embeddings = []
    for audio in audio_samples:
        emb = extract_embedding(audio, sr)
        embeddings.append(emb)
    
    # Compute mean embedding
    mean_embedding = np.mean(embeddings, axis=0)
    
    # Normalize
    mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)
    
    # Save
    emb_path = os.path.join(config.PROFILES_DIR, f"dvector_{speaker_name}.npy")
    np.save(emb_path, mean_embedding)
    
    return emb_path


def identify(audio, registered_speakers, sr=config.SAMPLE_RATE):
    """
    Identify speaker by comparing d-vector against enrolled speakers.
    
    Args:
        audio: numpy array of audio signal
        registered_speakers: List of speaker names
        sr: Sample rate
    
    Returns:
        dict with: speaker, score, time_taken, all_scores
    """
    start_time = time.time()
    
    # Extract embedding for input audio
    input_embedding = extract_embedding(audio, sr)
    input_embedding = input_embedding / np.linalg.norm(input_embedding)
    
    scores = {}
    for speaker in registered_speakers:
        emb_path = os.path.join(config.PROFILES_DIR, f"dvector_{speaker}.npy")
        if not os.path.exists(emb_path):
            continue
        
        stored_embedding = np.load(emb_path)
        # Cosine similarity (1 - cosine distance)
        similarity = 1 - cosine(input_embedding, stored_embedding)
        scores[speaker] = float(similarity)
    
    time_taken = time.time() - start_time
    
    if not scores:
        return {
            "algorithm": "d-vector (GE2E)",
            "speaker": "Unknown",
            "score": 0.0,
            "time_taken": time_taken,
            "all_scores": {}
        }
    
    # Highest similarity wins
    best_speaker = max(scores, key=scores.get)
    best_score = scores[best_speaker]
    
    # Check threshold
    if best_score < config.DVECTOR_THRESHOLD:
        best_speaker = "Unknown"
    
    # Normalize scores to 0-1 range
    normalized_scores = {k: max(0, v) for k, v in scores.items()}
    
    return {
        "algorithm": "d-vector (GE2E)",
        "speaker": best_speaker,
        "score": best_score,
        "confidence": best_score,
        "time_taken": time_taken,
        "all_scores": scores,
        "normalized_scores": normalized_scores
    }
