import os
import numpy as np
import soundfile as sf
import matplotlib.pyplot as plt
from scipy.signal import welch
import config

print("Generating Power Spectral Density (PSD) Plot...")

d = config.RECORDINGS_DIR
rohit_file = os.path.join(d, "Rohit", "sample_0.wav")
sathvin_file = os.path.join(d, "Megha", "sample_0.wav")
inference_file = "cortana_what_i_hear.wav"

files = [
    ("Rohit Enrollment", rohit_file),
    ("Megha Enrollment", sathvin_file),
    ("Inference Mic", inference_file)
]

plt.figure(figsize=(10, 6))

for label, path in files:
    if not os.path.exists(path):
        print(f"Skipping {label} - file not found at {path}")
        continue
        
    audio, sr = sf.read(path)
    
    # Compute PSD using Welch's method
    freqs, psd = welch(audio, fs=sr, nperseg=1024)
    
    # Plot using log scale for PSD
    plt.semilogy(freqs, psd, label=label, linewidth=2)

plt.title("Power Spectral Density (PSD) Comparison")
plt.xlabel("Frequency (Hz)")
plt.ylabel("PSD (V**2/Hz)")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.legend()
plt.tight_layout()

save_path = "psd_comparison.png"
plt.savefig(save_path)
print(f"Plot saved successfully to {save_path}")
