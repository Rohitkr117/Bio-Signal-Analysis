"""
MFCC + SVM Speaker Identification Algorithm

Extracts MFCC features, aggregates to utterance-level statistics,
and trains an SVM classifier for speaker identification.
"""
import time
import os
import pickle
import numpy as np
import librosa
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import config


def extract_features(audio, sr=config.SAMPLE_RATE):
    """Extract MFCC features with deltas from audio, aggregate to utterance-level."""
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
    
    # Stack features
    all_features = np.vstack([mfccs, delta, delta2])  # (n_features, n_frames)
    
    # Apply Cepstral Mean and Variance Normalization (CMVN) along frames
    all_features = (all_features - np.mean(all_features, axis=1, keepdims=True)) / (np.std(all_features, axis=1, keepdims=True) + 1e-8)
    
    # Aggregate: mean + std across frames → utterance-level vector
    mean = np.mean(all_features, axis=1)
    std = np.std(all_features, axis=1)
    utterance_features = np.concatenate([mean, std])
    
    return utterance_features


def train(speakers_data, sr=config.SAMPLE_RATE):
    """
    Train SVM classifier for all speakers.
    
    Args:
        speakers_data: Dict of {speaker_name: [audio_samples]}
        sr: Sample rate
    
    Returns:
        Path to saved model
    """
    X = []
    y = []
    
    for speaker_name, audio_samples in speakers_data.items():
        for audio in audio_samples:
            features = extract_features(audio, sr)
            X.append(features)
            y.append(speaker_name)
    
    X = np.array(X)
    y = np.array(y)
    
    # Create pipeline with scaler + SVM
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('svm', SVC(
            kernel=config.SVM_KERNEL,
            C=config.SVM_C,
            probability=True,
            random_state=42
        ))
    ])
    
    pipeline.fit(X, y)
    
    # Save model
    model_path = os.path.join(config.PROFILES_DIR, "svm_model.pkl")
    with open(model_path, 'wb') as f:
        pickle.dump(pipeline, f)
    
    return model_path


def identify(audio, registered_speakers, sr=config.SAMPLE_RATE):
    """
    Identify speaker from audio using trained SVM model.
    
    Args:
        audio: numpy array of audio signal
        registered_speakers: List of speaker names
        sr: Sample rate
    
    Returns:
        dict with: speaker, score, time_taken, all_scores
    """
    start_time = time.time()
    
    model_path = os.path.join(config.PROFILES_DIR, "svm_model.pkl")
    if not os.path.exists(model_path):
        return {
            "algorithm": "MFCC + SVM",
            "speaker": "Unknown",
            "score": 0.0,
            "time_taken": time.time() - start_time,
            "all_scores": {}
        }
    
    with open(model_path, 'rb') as f:
        pipeline = pickle.load(f)
    
    features = extract_features(audio, sr).reshape(1, -1)
    
    # Predict with probabilities
    prediction = pipeline.predict(features)[0]
    probabilities = pipeline.predict_proba(features)[0]
    classes = pipeline.classes_
    
    scores = {cls: float(prob) for cls, prob in zip(classes, probabilities)}
    
    time_taken = time.time() - start_time
    
    return {
        "algorithm": "MFCC + SVM",
        "speaker": prediction,
        "score": scores.get(prediction, 0.0),
        "confidence": scores.get(prediction, 0.0),
        "time_taken": time_taken,
        "all_scores": scores,
        "normalized_scores": scores  # Already 0-1 (probabilities)
    }
