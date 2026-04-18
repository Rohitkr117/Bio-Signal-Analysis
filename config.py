"""
Cortana Voice Assistant — Configuration
"""
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ─── Paths ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
TOKENS_DIR = os.path.join(MODELS_DIR, "tokens")
PROFILES_DIR = os.path.join(MODELS_DIR, "profiles")
RECORDINGS_DIR = os.path.join(MODELS_DIR, "recordings")
ANALYSIS_DIR = os.path.join(BASE_DIR, "static", "analysis")

# Ensure directories exist
for d in [MODELS_DIR, TOKENS_DIR, PROFILES_DIR, RECORDINGS_DIR, ANALYSIS_DIR]:
    os.makedirs(d, exist_ok=True)

# ─── Audio Settings ──────────────────────────────────────
SAMPLE_RATE = 16000          # 16 kHz — standard for speech
CHANNELS = 1                 # Mono
RECORD_SECONDS = 5           # Duration per enrollment sample
NUM_ENROLLMENT_SAMPLES = 5   # Number of samples during enrollment
SILENCE_THRESHOLD = 0.0005   # RMS threshold for silence detection (very low to catch quiet mics)
SILENCE_DURATION = 5.0       # Seconds of silence to stop recording

# ─── Wake Word ───────────────────────────────────────────
WAKE_WORDS = [
    "hey cortana", "hi cortana", "okay cortana", "cortana",
    "he caught on up", "take order now", "take out anna", 
    "he caught on", "one more turn now", "take what i know"
]
WAKE_WORD_THRESHOLD = 75     # Fuzzy match threshold (0-100)

# ─── Noise Suppression ──────────────────────────────────
NOISE_SUPPRESSION_ENABLED = False   # Toggle on/off (default: off)

# ─── Speaker Identification ─────────────────────────────
# MFCC extraction parameters
N_MFCC = 13                  # Number of MFCC coefficients
N_FFT = 2048                 # FFT window size
HOP_LENGTH = 512             # Hop length for STFT

# GMM parameters
GMM_N_COMPONENTS = 16        # Number of Gaussian components
GMM_MAX_ITER = 200           # Max iterations for GMM fitting

# SVM parameters
SVM_KERNEL = "rbf"           # SVM kernel type
SVM_C = 10.0                 # SVM regularization parameter

# Embedding-based thresholds (cosine similarity)
# Embedding-based thresholds (cosine similarity)
ECAPA_THRESHOLD = 0.20       # Lowered drastically to allow wide variance
DVECTOR_THRESHOLD = 0.45     # Lowered drastically to allow wide variance

# ─── Whisper (Speech-to-Text) ───────────────────────────
WHISPER_MODEL = "small"       # Using small model (GPU: 4050 6GB VRAM)
WHISPER_LANGUAGE = "en"       # English

# ─── Google Calendar ─────────────────────────────────────
GOOGLE_CREDENTIALS_FILE = os.path.join(BASE_DIR, "credentials.json")
GOOGLE_SCOPES = ["https://www.googleapis.com/auth/calendar.events"]

# ─── Text-to-Speech ─────────────────────────────────────
TTS_RATE = 175                # Speech rate (words per minute)
TTS_VOLUME = 1.0              # Volume (0.0 to 1.0)

# ─── Assistant ───────────────────────────────────────────
ASSISTANT_NAME = "Cortana"

# ─── Gemini LLM ─────────────────────────────────────────
# Get your free API key from: https://aistudio.google.com/apikey
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL")

