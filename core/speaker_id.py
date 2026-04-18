"""
Speaker Identification Orchestrator

Manages enrollment and identification across all 4 algorithms.
Provides comparative analysis data.
"""
import os
import json
import time
import numpy as np
import soundfile as sf
import config
from algorithms import mfcc_gmm, mfcc_svm, ecapa_tdnn, dvector


# In-memory speaker registry
_speakers_registry = {}
_identification_history = []


def _load_registry():
    """Load speaker registry from disk."""
    global _speakers_registry
    registry_path = os.path.join(config.PROFILES_DIR, "registry.json")
    if os.path.exists(registry_path):
        with open(registry_path, 'r') as f:
            _speakers_registry = json.load(f)
    return _speakers_registry


def _save_registry():
    """Save speaker registry to disk."""
    registry_path = os.path.join(config.PROFILES_DIR, "registry.json")
    with open(registry_path, 'w') as f:
        json.dump(_speakers_registry, f, indent=2)


def _load_history():
    """Load identification history from disk."""
    global _identification_history
    history_path = os.path.join(config.PROFILES_DIR, "history.json")
    if os.path.exists(history_path):
        with open(history_path, 'r') as f:
            _identification_history = json.load(f)
    return _identification_history


def _save_history():
    """Save identification history to disk."""
    history_path = os.path.join(config.PROFILES_DIR, "history.json")
    with open(history_path, 'w') as f:
        json.dump(_identification_history, f, indent=2)


def get_registered_speakers():
    """Get list of registered speaker names."""
    _load_registry()
    return list(_speakers_registry.keys())


def get_speaker_info(speaker_name):
    """Get info for a specific speaker."""
    _load_registry()
    return _speakers_registry.get(speaker_name)


def enroll_speaker(speaker_name, audio_samples, email=None, sr=config.SAMPLE_RATE):
    """
    Enroll a speaker across all 4 algorithms.
    
    Args:
        speaker_name: Name of the speaker
        audio_samples: List of numpy arrays (audio signals)
        email: Optional Gmail address for calendar integration
        sr: Sample rate
    
    Returns:
        dict with enrollment status per algorithm
    """
    _load_registry()
    
    results = {}
    
    # Save audio samples for reference
    speaker_dir = os.path.join(config.RECORDINGS_DIR, speaker_name)
    os.makedirs(speaker_dir, exist_ok=True)
    for i, audio in enumerate(audio_samples):
        sf.write(
            os.path.join(speaker_dir, f"sample_{i}.wav"),
            audio, sr
        )
    
    # 1. Train MFCC + GMM
    try:
        mfcc_gmm.train(speaker_name, audio_samples, sr)
        results["MFCC + GMM"] = "success"
    except Exception as e:
        results["MFCC + GMM"] = f"error: {str(e)}"
    
    # 2. Train MFCC + SVM (needs all speakers' data)
    try:
        # Load all speakers' audio for SVM (needs all classes)
        all_speakers_data = {}
        for name in list(_speakers_registry.keys()) + [speaker_name]:
            s_dir = os.path.join(config.RECORDINGS_DIR, name)
            if os.path.exists(s_dir):
                samples = []
                for fname in sorted(os.listdir(s_dir)):
                    if fname.endswith('.wav'):
                        audio_data, _ = sf.read(os.path.join(s_dir, fname))
                        samples.append(audio_data.astype(np.float32))
                if samples:
                    all_speakers_data[name] = samples
        
        if len(all_speakers_data) >= 2:
            mfcc_svm.train(all_speakers_data, sr)
            results["MFCC + SVM"] = "success"
        else:
            results["MFCC + SVM"] = "pending (need ≥2 speakers)"
    except Exception as e:
        results["MFCC + SVM"] = f"error: {str(e)}"
    
    # 3. Enroll ECAPA-TDNN
    try:
        ecapa_tdnn.enroll(speaker_name, audio_samples, sr)
        results["ECAPA-TDNN"] = "success"
    except Exception as e:
        results["ECAPA-TDNN"] = f"error: {str(e)}"
    
    # 4. Enroll d-vector
    try:
        dvector.enroll(speaker_name, audio_samples, sr)
        results["d-vector (GE2E)"] = "success"
    except Exception as e:
        results["d-vector (GE2E)"] = f"error: {str(e)}"
    
    # Update registry
    _speakers_registry[speaker_name] = {
        "name": speaker_name,
        "email": email,
        "enrolled_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "num_samples": len(audio_samples),
        "enrollment_results": results
    }
    _save_registry()
    
    return results


def retrain_speaker(speaker_name):
    """
    Retrain models for an existing speaker from their saved audio files.
    Useful if a network error interrupted the ECAPA-TDNN HuggingFace sync.
    """
    _load_registry()
    if speaker_name not in _speakers_registry:
        return {"error": "Speaker not found in registry"}
        
    speaker_info = _speakers_registry[speaker_name]
    email = speaker_info.get("email", "")
    
    # Load audio files
    s_dir = os.path.join(config.RECORDINGS_DIR, speaker_name)
    if not os.path.exists(s_dir):
        return {"error": "Audio recordings not found"}
        
    audio_samples = []
    for fname in sorted(os.listdir(s_dir)):
        if fname.endswith('.wav'):
            audio, _ = sf.read(os.path.join(s_dir, fname))
            audio_samples.append(audio.astype(np.float32))
            
    if not audio_samples:
        return {"error": "No audio files found"}
        
    # Re-run enrollment
    return enroll_speaker(speaker_name, audio_samples, email=email)


def delete_speaker(speaker_name):
    """
    Delete a registered speaker and all associated files/models.
    
    Args:
        speaker_name: Name of the speaker to delete
    
    Returns:
        bool: True if deleted, False if not found
    """
    _load_registry()
    if speaker_name not in _speakers_registry:
        return False
        
    import shutil
    
    # 1. Delete recordings folder
    speaker_dir = os.path.join(config.RECORDINGS_DIR, speaker_name)
    if os.path.exists(speaker_dir):
        shutil.rmtree(speaker_dir)
        
    # 2. Delete individual model profiles
    profiles_to_remove = [
        os.path.join(config.PROFILES_DIR, f"gmm_{speaker_name}.pkl"),
        os.path.join(config.PROFILES_DIR, f"ecapa_{speaker_name}.npy"),
        os.path.join(config.PROFILES_DIR, f"dvector_{speaker_name}.npy")
    ]
    for path in profiles_to_remove:
        if os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass
                
    # 3. Handle Google Calendar tokens if linked
    token_path = os.path.join(config.TOKENS_DIR, f"{speaker_name}_token.json")
    if os.path.exists(token_path):
        try:
            os.remove(token_path)
        except OSError:
            pass
            
    # 4. Remove from registry
    del _speakers_registry[speaker_name]
    _save_registry()
    
    # 5. Retrain SVM if there are still >= 2 speakers, else delete STM model
    if len(_speakers_registry) >= 2:
        try:
            all_speakers_data = {}
            for name in list(_speakers_registry.keys()):
                s_dir = os.path.join(config.RECORDINGS_DIR, name)
                if os.path.exists(s_dir):
                    samples = []
                    for fname in sorted(os.listdir(s_dir)):
                        if fname.endswith('.wav'):
                            audio_data, _ = sf.read(os.path.join(s_dir, fname))
                            samples.append(audio_data.astype(np.float32))
                    if samples:
                        all_speakers_data[name] = samples
            
            mfcc_svm.train(all_speakers_data, config.SAMPLE_RATE)
        except Exception:
            pass # Keep going even if SVM fail recalibrates
    else:
        # Delete SVM model because it needs >= 2 classes
        svm_path = os.path.join(config.PROFILES_DIR, "svm_model.pkl")
        if os.path.exists(svm_path):
            try:
                os.remove(svm_path)
            except OSError:
                pass
                
    return True


def identify_speaker(audio, sr=config.SAMPLE_RATE):
    """
    Identify speaker using all 4 algorithms and return comparative results.
    
    Args:
        audio: numpy array of audio signal
        sr: Sample rate
    
    Returns:
        dict with:
            - best_speaker: consensus speaker name
            - algorithm_results: list of per-algorithm results
            - consensus: how many algorithms agree
    """
    _load_registry()
    registered = list(_speakers_registry.keys())
    
    if not registered:
        return {
            "best_speaker": "Unknown",
            "algorithm_results": [],
            "consensus": 0
        }
    
    results = []
    
    # Run all 4 algorithms
    # 1. MFCC + GMM
    try:
        gmm_result = mfcc_gmm.identify(audio, registered, sr)
        results.append(gmm_result)
    except Exception as e:
        results.append({
            "algorithm": "MFCC + GMM",
            "speaker": "Error",
            "score": 0.0,
            "confidence": 0.0,
            "time_taken": 0.0,
            "error": str(e)
        })
    
    # 2. MFCC + SVM
    try:
        svm_result = mfcc_svm.identify(audio, registered, sr)
        results.append(svm_result)
    except Exception as e:
        results.append({
            "algorithm": "MFCC + SVM",
            "speaker": "Error",
            "score": 0.0,
            "confidence": 0.0,
            "time_taken": 0.0,
            "error": str(e)
        })
    
    # 3. ECAPA-TDNN
    try:
        ecapa_result = ecapa_tdnn.identify(audio, registered, sr)
        results.append(ecapa_result)
    except Exception as e:
        results.append({
            "algorithm": "ECAPA-TDNN",
            "speaker": "Error",
            "score": 0.0,
            "confidence": 0.0,
            "time_taken": 0.0,
            "error": str(e)
        })
    
    # 4. d-vector
    try:
        dvector_result = dvector.identify(audio, registered, sr)
        results.append(dvector_result)
    except Exception as e:
        results.append({
            "algorithm": "d-vector (GE2E)",
            "speaker": "Error",
            "score": 0.0,
            "confidence": 0.0,
            "time_taken": 0.0,
            "error": str(e)
        })
    
    # Determine consensus (weighted voting)
    # Deep learning models get 2 votes, traditional get 1 vote
    votes = {}
    weights = {
        "MFCC + GMM": 1,
        "MFCC + SVM": 1,
        "ECAPA-TDNN": 3,
        "d-vector (GE2E)": 2
    }
    
    for r in results:
        speaker = r.get("speaker", "Unknown")
        algo = r.get("algorithm", "")
        if speaker != "Error":
            votes[speaker] = votes.get(speaker, 0) + weights.get(algo, 1)
            
    if votes:
        best_speaker = max(votes, key=votes.get)
        max_votes = votes[best_speaker]
        # Tie-breaker: if Unknown has the same or more votes than the top speaker's count
        if "Unknown" in votes and votes["Unknown"] >= max_votes:
            best_speaker = "Unknown"
        consensus = votes[best_speaker]
    else:
        best_speaker = "Unknown"
        consensus = 0
    
    # Record history entry
    history_entry = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "identified_speaker": best_speaker,
        "consensus": consensus,
        "total_algorithms": sum(weights.values()),
        "algorithm_results": [
            {
                "algorithm": r.get("algorithm"),
                "speaker": r.get("speaker"),
                "score": r.get("score", 0),
                "confidence": r.get("confidence", 0),
                "time_taken": r.get("time_taken", 0)
            }
            for r in results
        ]
    }
    
    _load_history()
    _identification_history.append(history_entry)
    _save_history()
    
    return {
        "best_speaker": best_speaker,
        "algorithm_results": results,
        "consensus": consensus,
        "total_algorithms": sum(weights.values()),
        "votes": votes
    }


def get_analysis_data():
    """
    Get comparative analysis data for the dashboard.
    
    Returns:
        dict with charts data, accuracy stats, timing comparisons
    """
    _load_history()
    
    if not _identification_history:
        return {
            "total_identifications": 0,
            "algorithm_accuracy": {},
            "algorithm_timing": {},
            "history": []
        }
    
    # Per-algorithm stats
    algo_names = ["MFCC + GMM", "MFCC + SVM", "ECAPA-TDNN", "d-vector (GE2E)"]
    accuracy = {a: {"correct": 0, "total": 0} for a in algo_names}
    timing = {a: [] for a in algo_names}
    
    for entry in _identification_history:
        consensus_speaker = entry.get("identified_speaker", "Unknown")
        for algo_result in entry.get("algorithm_results", []):
            algo = algo_result.get("algorithm")
            if algo in accuracy:
                accuracy[algo]["total"] += 1
                if algo_result.get("speaker") == consensus_speaker:
                    accuracy[algo]["correct"] += 1
                timing[algo].append(algo_result.get("time_taken", 0))
    
    # Compute percentages
    accuracy_pct = {}
    for algo, stats in accuracy.items():
        if stats["total"] > 0:
            accuracy_pct[algo] = round(stats["correct"] / stats["total"] * 100, 1)
        else:
            accuracy_pct[algo] = 0
    
    # Average timing
    avg_timing = {}
    for algo, times in timing.items():
        if times:
            avg_timing[algo] = round(sum(times) / len(times) * 1000, 1)  # ms
        else:
            avg_timing[algo] = 0
    
    return {
        "total_identifications": len(_identification_history),
        "algorithm_accuracy": accuracy_pct,
        "algorithm_timing": avg_timing,
        "history": _identification_history[-50:]  # Last 50 entries
    }
