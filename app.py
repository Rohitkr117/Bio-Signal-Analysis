"""
Cortana Voice Assistant — Flask Application

Main entry point that serves the web dashboard and manages the
voice assistant pipeline via WebSocket (Socket.IO).
"""
import os
import io
import json
import threading
import time
import tempfile
import numpy as np
import soundfile as sf
from flask import Flask, render_template, request, jsonify, redirect, url_for
from flask_socketio import SocketIO, emit

import config
from core import speaker_id, calendar_service, noise_suppression
from core.tts import speak

# ─── Flask App Setup ─────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.urandom(24)
socketio = SocketIO(app, cors_allowed_origins="*", async_mode='threading')

# Track assistant state
assistant_state = {
    "active": False,
    "thread": None
}


# ─── Helper Functions ────────────────────────────────────────
def get_speakers_with_status():
    """Get all registered speakers with their calendar status."""
    speakers = []
    registry = speaker_id.get_registered_speakers()
    for name in registry:
        info = speaker_id.get_speaker_info(name)
        if info:
            speakers.append({
                "name": info["name"],
                "email": info.get("email", ""),
                "enrolled_at": info.get("enrolled_at", ""),
                "calendar_linked": calendar_service.is_authenticated(name) if info.get("email") else False
            })
    return speakers


def convert_webm_to_wav(webm_data):
    """Convert WebM/OGG audio blob from browser to WAV numpy array.
    Uses PyAV (already installed) which bundles FFmpeg internally — no PATH needed.
    """
    # Write to temp file
    with tempfile.NamedTemporaryFile(suffix='.webm', delete=False, dir=config.BASE_DIR) as f:
        f.write(webm_data)
        webm_path = f.name
    
    try:
        import av
        
        container = av.open(webm_path)
        audio_stream = container.streams.audio[0]
        
        # Process with PyAV resampler to correctly output mono float32 at our target rate
        resampler = av.AudioResampler(
            format='flt',          # 32-bit float
            layout='mono',         # 1 channel
            rate=config.SAMPLE_RATE
        )
        
        # Decode and resample frames
        frames = []
        for frame in container.decode(audio_stream):
            frame.pts = None
            for r_frame in resampler.resample(frame):
                frames.append(r_frame.to_ndarray())
                
        # Flush the resampler
        for r_frame in resampler.resample(None):
            frames.append(r_frame.to_ndarray())
            
        container.close()
        
        # Cleanup temp file
        try:
            os.remove(webm_path)
        except OSError:
            pass
            
        if not frames:
            raise ValueError("No audio decoded.")
            
        # Audio frames from 'flt' format are of shape (1, num_samples)
        audio = np.concatenate(frames, axis=1).flatten().astype(np.float32)
        return audio
        
    except Exception as e:
        print(f"PyAV Error, attempting soundfile fallback: {e}")
        # Fallback: try soundfile directly
        try:
            audio, sr = sf.read(webm_path, dtype='float32')
            if audio.ndim > 1:
                audio = audio.mean(axis=1) # mix to mono
            if sr != config.SAMPLE_RATE:
                import librosa
                audio = librosa.resample(audio, orig_sr=sr, target_sr=config.SAMPLE_RATE)
            return audio
        except Exception:
            raise RuntimeError(f"Could not convert audio: {str(e)}")
    finally:
        if os.path.exists(webm_path):
            try:
                os.unlink(webm_path)
            except OSError:
                pass


# ─── Page Routes ─────────────────────────────────────────────
@app.route('/')
def index():
    """Home page."""
    speakers = get_speakers_with_status()
    return render_template('index.html', speakers=speakers)


@app.route('/register')
def register():
    """Voice registration page."""
    return render_template('register.html')


@app.route('/assistant')
def assistant():
    """Live assistant page."""
    speakers = get_speakers_with_status()
    return render_template(
        'assistant.html',
        speakers=speakers,
        noise_enabled=config.NOISE_SUPPRESSION_ENABLED
    )


@app.route('/analysis')
def analysis():
    """Comparative analysis page."""
    return render_template('analysis.html')


# ─── API Routes ──────────────────────────────────────────────
@app.route('/api/enroll', methods=['POST'])
def api_enroll():
    """
    Enroll a new speaker.
    Accepts multipart form data with name, email, and audio samples.
    """
    name = request.form.get('name', '').strip()
    email = request.form.get('email', '').strip() or None
    
    if not name:
        return jsonify({"success": False, "error": "Name is required."}), 400
    
    # Collect audio samples
    audio_samples = []
    for key in sorted(request.files.keys()):
        if key.startswith('sample_'):
            file = request.files[key]
            try:
                audio_data = convert_webm_to_wav(file.read())
                audio_samples.append(audio_data)
            except Exception as e:
                return jsonify({
                    "success": False,
                    "error": f"Failed to process audio sample: {str(e)}"
                }), 400
    
    if len(audio_samples) < 3:
        return jsonify({
            "success": False,
            "error": f"Need at least 3 audio samples, got {len(audio_samples)}."
        }), 400
    
    # Enroll across all algorithms
    try:
        results = speaker_id.enroll_speaker(name, audio_samples, email)
        return jsonify({
            "success": True,
            "name": name,
            "email": email,
            "results": results
        })
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/auth_calendar/<speaker_name>')
def api_auth_calendar(speaker_name):
    """Start Google Calendar OAuth flow for a speaker."""
    try:
        success = calendar_service.authenticate_user(speaker_name)
        if success:
            return redirect(url_for('assistant'))
        else:
            return jsonify({"success": False, "error": "Authentication failed."}), 500
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500


@app.route('/api/speakers', methods=['GET'])
def api_speakers():
    """Get list of registered speakers."""
    return jsonify(get_speakers_with_status())


@app.route('/api/speakers/<speaker_name>', methods=['DELETE'])
def api_delete_speaker(speaker_name):
    """Delete a completely enrolled speaker."""
    success = speaker_id.delete_speaker(speaker_name)
    if success:
        return jsonify({"success": True, "message": f"{speaker_name} deleted."})
    else:
        return jsonify({"success": False, "error": "Speaker not found."}), 404


@app.route('/api/speakers/<speaker_name>/retrain', methods=['POST'])
def api_retrain_speaker(speaker_name):
    """Retrain a speaker from saved disk audio."""
    result = speaker_id.retrain_speaker(speaker_name)
    if "error" in result:
        return jsonify({"success": False, "error": result["error"]}), 400
    return jsonify({"success": True, "results": result, "message": f"{speaker_name} retraining complete."})


@app.route('/api/analysis', methods=['GET'])
def api_analysis():
    """Get comparative analysis data."""
    data = speaker_id.get_analysis_data()
    return jsonify(data)


@app.route('/api/toggle_noise', methods=['POST'])
def api_toggle_noise():
    """Toggle noise suppression on/off."""
    data = request.json or {}
    config.NOISE_SUPPRESSION_ENABLED = data.get('enabled', False)
    return jsonify({"enabled": config.NOISE_SUPPRESSION_ENABLED})


# ─── Socket.IO Events ───────────────────────────────────────
@socketio.on('start_assistant')
def handle_start_assistant():
    """Start the voice assistant loop in a background thread."""
    if assistant_state["active"]:
        emit('log', {"message": "Assistant is already running.", "type": "info"})
        return
    
    assistant_state["active"] = True
    assistant_state["thread"] = threading.Thread(
        target=assistant_loop,
        args=(request.sid,),
        daemon=True
    )
    assistant_state["thread"].start()
    emit('log', {"message": "Assistant started. Listening for wake word...", "type": "success"})


@socketio.on('stop_assistant')
def handle_stop_assistant():
    """Stop the voice assistant loop."""
    assistant_state["active"] = False
    emit('log', {"message": "Assistant stopped.", "type": "info"})
    emit('status', {"status": "Idle", "detail": "Assistant stopped."})


def assistant_loop(sid):
    """
    Main assistant loop that runs in a background thread.
    1. Listen for wake word
    2. Record command
    3. Identify speaker
    4. Transcribe speech
    5. Parse intent
    6. Take action
    """
    from core import speech_to_text, intent_parser
    
    # Load Whisper model
    socketio.emit('status', {
        "status": "Loading...",
        "detail": "Loading Whisper model (first time may take a minute)..."
    }, room=sid)
    socketio.emit('log', {
        "message": "Loading Whisper model...",
        "type": "info"
    }, room=sid)
    
    whisper_model = speech_to_text.load_model()
    
    socketio.emit('log', {
        "message": "Whisper model loaded. Ready!",
        "type": "success"
    }, room=sid)
    
    while assistant_state["active"]:
        try:
            # Step 1: Listen for wake word
            socketio.emit('status', {
                "status": "Listening...",
                "detail": f'Say "Hey {config.ASSISTANT_NAME}" to begin'
            }, room=sid)
            
            from core.wake_word import listen_for_wake_word
            command_text, wake_audio = listen_for_wake_word(
                whisper_model,
                chunk_duration=3.0
            )
            
            if not assistant_state["active"]:
                break
            
            socketio.emit('log', {
                "message": f"Wake word detected!",
                "type": "success"
            }, room=sid)
            
            # Step 2: Record the command (if not already captured with wake word)
            if command_text and len(command_text.split()) > 2:
                # Command was captured with the wake word
                command_audio = wake_audio
                socketio.emit('log', {
                    "message": f"Command captured with wake word: '{command_text}'",
                    "type": "highlight"
                }, room=sid)
            else:
                # Need to record separately
                socketio.emit('status', {
                    "status": "Recording...",
                    "detail": "Speak your command now..."
                }, room=sid)
                socketio.emit('log', {
                    "message": "Listening for your command...",
                    "type": "info"
                }, room=sid)
                
                # Emit UI beep/log without triggering Python TTS to prevent echo
                socketio.emit('speak', {"text": ""}, room=sid) # Trigger browser silent event
                
                command_audio = speech_to_text.record_speech(max_duration=15)
                
                # Transcribe
                result = speech_to_text.transcribe_full(command_audio)
                command_text = result["text"]
                
                socketio.emit('log', {
                    "message": f"Transcribed: '{command_text}'",
                    "type": "highlight"
                }, room=sid)
            
            # Step 3: Apply noise suppression (if enabled)
            if config.NOISE_SUPPRESSION_ENABLED:
                socketio.emit('log', {
                    "message": "Applying noise suppression...",
                    "type": "info"
                }, room=sid)
                command_audio = noise_suppression.suppress_noise(command_audio)
            
            # Step 4: Identify speaker
            socketio.emit('status', {
                "status": "Identifying speaker...",
                "detail": "Running 4 algorithms..."
            }, room=sid)
            
            id_result = speaker_id.identify_speaker(command_audio)
            speaker_name = id_result["best_speaker"]
            
            socketio.emit('log', {
                "message": f"Speaker identified: {speaker_name} ({id_result['consensus']}/{id_result['total_algorithms']} agree)",
                "type": "speaker"
            }, room=sid)
            
            # Send identification results to UI
            socketio.emit('identification', {
                "best_speaker": id_result["best_speaker"],
                "consensus": id_result["consensus"],
                "total_algorithms": id_result["total_algorithms"],
                "algorithm_results": [
                    {
                        "algorithm": r.get("algorithm", ""),
                        "speaker": r.get("speaker", "Unknown"),
                        "confidence": r.get("confidence", 0),
                        "time_taken": r.get("time_taken", 0)
                    }
                    for r in id_result.get("algorithm_results", [])
                ]
            }, room=sid)
            
            # Step 5: Parse intent
            socketio.emit('status', {
                "status": "Processing...",
                "detail": f"Understanding {speaker_name}'s request..."
            }, room=sid)
            
            intent = intent_parser.parse_intent(command_text, speaker_name)
            
            socketio.emit('log', {
                "message": f"Intent: {intent['intent']}",
                "type": "info"
            }, room=sid)
            
            # Step 6: Take action
            if intent["intent"] == "reminder":
                # Check if speaker has calendar linked
                speaker_info = speaker_id.get_speaker_info(speaker_name)
                if speaker_info and speaker_info.get("email") and calendar_service.is_authenticated(speaker_name):
                    # Create calendar event
                    cal_result = calendar_service.create_reminder(
                        speaker_name,
                        intent["parameters"]["task"],
                        intent["parameters"]["datetime"]
                    )
                    
                    if cal_result["success"]:
                        response = intent["response"] + " It's been added to your Google Calendar!"
                        socketio.emit('log', {
                            "message": f"✅ Calendar event created: {cal_result.get('event_link', '')}",
                            "type": "success"
                        }, room=sid)
                    else:
                        response = intent["response"] + f" But I couldn't add it to your calendar: {cal_result.get('error', 'Unknown error')}"
                        socketio.emit('log', {
                            "message": f"⚠ Calendar error: {cal_result.get('error', '')}",
                            "type": "error"
                        }, room=sid)
                else:
                    response = intent["response"] + " Note: No Google Calendar is linked for you, so this reminder is only logged here."
                    socketio.emit('log', {
                        "message": "📝 Reminder logged (no calendar linked)",
                        "type": "info"
                    }, room=sid)
            else:
                response = intent["response"]
            
            # Speak the response
            socketio.emit('response', {"text": response}, room=sid)
            socketio.emit('log', {
                "message": f"🔊 Cortana: {response}",
                "type": "highlight"
            }, room=sid)
            
            # TTS in background
            speak_thread = threading.Thread(
                target=speak,
                args=(response,),
                daemon=True
            )
            speak_thread.start()
            speak_thread.join(timeout=15)
            
            # Small pause before listening again
            time.sleep(1)
            
        except Exception as e:
            socketio.emit('log', {
                "message": f"Error: {str(e)}",
                "type": "error"
            }, room=sid)
            socketio.emit('status', {
                "status": "Error",
                "detail": str(e)
            }, room=sid)
            time.sleep(2)
    
    socketio.emit('status', {
        "status": "Idle",
        "detail": "Assistant stopped."
    }, room=sid)


# ─── Main ────────────────────────────────────────────────────
if __name__ == '__main__':
    print(f"""
    ╔══════════════════════════════════════════════╗
    ║                                              ║
    ║   🎙  Cortana Voice Assistant                ║
    ║   Biosignal Analysis Project                 ║
    ║                                              ║
    ║   Dashboard: http://localhost:5000            ║
    ║                                              ║
    ╚══════════════════════════════════════════════╝
    """)
    
    socketio.run(app, debug=True, host='0.0.0.0', port=5000, allow_unsafe_werkzeug=True)
