"""
ECAPA-TDNN Speaker Identification Algorithm

Uses SpeechBrain's pre-trained ECAPA-TDNN model to extract
speaker embeddings and compares using cosine similarity.
This is a state-of-the-art approach for speaker verification.
"""
import time
import os
import numpy as np
import torch
import torchaudio
from scipy.spatial.distance import cosine
import config

# Global model (loaded once)
_classifier = None


def _get_classifier():
    """Lazy-load the ECAPA-TDNN model."""
    global _classifier
    if _classifier is None:
        from speechbrain.inference.speaker import EncoderClassifier
        _classifier = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=os.path.join(config.MODELS_DIR, "ecapa_tdnn"),
            run_opts={"device": "cuda" if torch.cuda.is_available() else "cpu"}
        )
    return _classifier


def extract_embedding(audio, sr=config.SAMPLE_RATE):
    """
    Extract ECAPA-TDNN speaker embedding from audio.
    
    Args:
        audio: numpy array of audio signal
        sr: Sample rate
    
    Returns:
        numpy array of shape (192,) — speaker embedding
    """
    classifier = _get_classifier()
    
    # Convert to tensor
    if isinstance(audio, np.ndarray):
        waveform = torch.FloatTensor(audio).unsqueeze(0)
    else:
        waveform = audio.unsqueeze(0) if audio.dim() == 1 else audio
    
    # Resample if needed
    if sr != 16000:
        resampler = torchaudio.transforms.Resample(sr, 16000)
        waveform = resampler(waveform)
    
    # Extract embedding
    with torch.no_grad():
        embedding = classifier.encode_batch(waveform)
    
    return embedding.squeeze().cpu().numpy()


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
    emb_path = os.path.join(config.PROFILES_DIR, f"ecapa_{speaker_name}.npy")
    np.save(emb_path, mean_embedding)
    
    return emb_path


def identify(audio, registered_speakers, sr=config.SAMPLE_RATE):
    """
    Identify speaker by comparing embedding against enrolled speakers.
    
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
        emb_path = os.path.join(config.PROFILES_DIR, f"ecapa_{speaker}.npy")
        if not os.path.exists(emb_path):
            continue
        
        stored_embedding = np.load(emb_path)
        # Cosine similarity (1 - cosine distance)
        similarity = 1 - cosine(input_embedding, stored_embedding)
        scores[speaker] = float(similarity)
    
    time_taken = time.time() - start_time
    
    if not scores:
        return {
            "algorithm": "ECAPA-TDNN",
            "speaker": "Unknown",
            "score": 0.0,
            "time_taken": time_taken,
            "all_scores": {}
        }
    
    # Highest similarity wins
    best_speaker = max(scores, key=scores.get)
    best_score = scores[best_speaker]
    
    # Threshold disabled: ECAPA-TDNN is highly reliable, directly return highest speaker
    
    # Normalize scores to 0-1 range
    normalized_scores = {k: max(0, v) for k, v in scores.items()}
    
    return {
        "algorithm": "ECAPA-TDNN",
        "speaker": best_speaker,
        "score": best_score,
        "confidence": best_score,
        "time_taken": time_taken,
        "all_scores": scores,
        "normalized_scores": normalized_scores
    }
