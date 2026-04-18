import sounddevice as sd
import soundfile as sf
import sys
import numpy as np

# Use absolute minimum defaults
RATE = 16000
CHANNELS = 1

print("====================================")
print("🎙 STARTING HARDWARE DIAGNOSTIC 🎙")
print("====================================")
print("Speak into your microphone continuously for 5 seconds...")
try:
    audio = sd.rec(int(5 * RATE), samplerate=RATE, channels=CHANNELS, dtype='float32')
    sd.wait()
    
    # Calculate audio levels
    peak = max(np.max(audio), abs(np.min(audio)))
    rms = np.sqrt(np.mean(audio**2))
    
    filename = "cortana_what_i_hear.wav"
    sf.write(filename, audio, RATE)
    
    print("\n✅ RECORDING FINISHED!")
    print(f"I saved the file as: {filename}")
    print("\n====== AUDIO STATS ======")
    print(f"Peak Volume (0 to 1.0): {peak:.4f}")
    if peak < 0.05:
        print("  -> ERROR: Your input is EXTREMELY quiet. Are you sure Windows is using the right microphone?")
    else:
        print("  -> OK: Volume looks good.")
        
    print("\nNext Steps:")
    print(f"1. Open the folder and double click '{filename}' to play it.")
    print("2. If it sounds muffled, silent, or full of static, THAT is what the AI is trying to identify.")
    print("3. To fix it, press Win + S, search 'Sound Settings', and change your Default Input Device.")
    
except Exception as e:
    print(f"\nFATAL ERROR: Could not access microphone! {e}")
