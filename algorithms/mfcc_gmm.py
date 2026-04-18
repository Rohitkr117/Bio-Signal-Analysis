"""
MFCC + GMM Speaker Identification Algorithm

Extracts Mel-Frequency Cepstral Coefficients (MFCCs) from audio,
then trains a Gaussian Mixture Model (GMM) per speaker.
Identification uses log-likelihood scoring.
"""
import time
import os
import pickle
import numpy as np
import librosa
from sklearn.mixture import GaussianMixture
import config


def extract_features(audio, sr=config.SAMPLE_RATE):
    """Extract MFCC features with deltas from audio signal."""
    # Extract MFCCs
    mfccs = librosa.feature.mfcc(
        y=audio, sr=sr,
        n_mfcc=config.N_MFCC,
        n_fft=config.N_FFT,
        hop_length=config.HOP_LENGTH
    )
    # Compute delta and delta-delta
    delta = librosa.feature.delta(mfccs)
    delta2 = librosa.feature.delta(mfccs, order=2)
    # Stack all features: (n_features, n_frames) -> (n_frames, n_features)
    features = np.vstack([mfccs, delta, delta2]).T
    
    # Apply Cepstral Mean and Variance Normalization (CMVN)
    # This prevents the algorithms from grouping by "absolute volume" or "room acoustics"
    features = (features - np.mean(features, axis=0)) / (np.std(features, axis=0) + 1e-8)
    
    return features


def train(speaker_name, audio_samples, sr=config.SAMPLE_RATE):
    """
    Train a GMM for a speaker given multiple audio samples.
    
    Args:
        speaker_name: Name/ID of the speaker
        audio_samples: List of numpy arrays (audio signals)
        sr: Sample rate
    
    Returns:
        Path to saved model
    """
    all_features = []
    for audio in audio_samples:
        features = extract_features(audio, sr)
        all_features.append(features)
    
    # Concatenate all features
    all_features = np.vstack(all_features)
    
    # Train GMM
    gmm = GaussianMixture(
        n_components=min(config.GMM_N_COMPONENTS, len(all_features) // 10),
        covariance_type='diag',
        max_iter=config.GMM_MAX_ITER,
        random_state=42
    )
    gmm.fit(all_features)
    
    # Save model
    model_path = os.path.join(config.PROFILES_DIR, f"gmm_{speaker_name}.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(gmm, f)
    
    return model_path


def identify(audio, registered_speakers, sr=config.SAMPLE_RATE):
    """
    Identify speaker from audio using trained GMM models.
    
    Args:
        audio: numpy array of audio signal
        registered_speakers: List of speaker names
        sr: Sample rate
    
    Returns:
        dict with: speaker, score, time_taken, all_scores
    """
    start_time = time.time()
    
    features = extract_features(audio, sr)
    
    scores = {}
    for speaker in registered_speakers:
        model_path = os.path.join(config.PROFILES_DIR, f"gmm_{speaker}.pkl")
        if not os.path.exists(model_path):
            continue
        
        with open(model_path, 'rb') as f:
            gmm = pickle.load(f)
        
        # Average log-likelihood per frame
        log_likelihood = gmm.score(features)
        scores[speaker] = log_likelihood
    
    time_taken = time.time() - start_time
    
    if not scores:
        return {
            "algorithm": "MFCC + GMM",
            "speaker": "Unknown",
            "score": 0.0,
            "time_taken": time_taken,
            "all_scores": {}
        }
    
    # Highest log-likelihood wins
    best_speaker = max(scores, key=scores.get)
    
    # Normalize log-likelihoods to probabilities using Softmax
    max_log = max(scores.values())
    exp_scores = {k: np.exp(v - max_log) for k, v in scores.items()}
    sum_exp = sum(exp_scores.values())
    normalized_scores = {k: v / sum_exp for k, v in exp_scores.items()}
    
    return {
        "algorithm": "MFCC + GMM",
        "speaker": best_speaker,
        "score": normalized_scores[best_speaker],
        "confidence": normalized_scores[best_speaker],
        "time_taken": time_taken,
        "all_scores": scores,
        "normalized_scores": normalized_scores
    }
