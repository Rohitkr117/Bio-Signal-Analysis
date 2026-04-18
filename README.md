# Cortana — Voice-Activated Assistant

A biosignal analysis project that identifies speakers by their voice using 4 different algorithms, links voices to Gmail/Google Calendar for personal reminders, and provides comparative analysis.

## 🚀 Quick Start

### Prerequisites
- **Python 3.10+**
- **FFmpeg** (for audio conversion) -- [Download](https://ffmpeg.org/download.html)
- **Microphone** on your machine
- **Gemini API Key** (free) -- for conversational AI
- **Google Cloud Project** with Calendar API enabled (optional, for reminders)

### 1. Install FFmpeg (if not installed)

**Windows (via winget):**
```bash
winget install FFmpeg
```
Or download from https://ffmpeg.org/download.html and add to PATH.

### 2. Create Virtual Environment
```bash
cd "Bio Signal Analysis"
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

> **Note:** The first run will download pre-trained models for Whisper, ECAPA-TDNN, and Resemblyzer (~1-2 GB). This only happens once.

### 4. Set Up Gemini API Key (Free)

1. Go to [Google AI Studio](https://aistudio.google.com/apikey)
2. Click **Create API Key**
3. Set it as an environment variable before running the app:

```bash
set GEMINI_API_KEY=your_api_key_here
```

This powers Cortana's conversational brain -- she can answer questions, understand natural language reminders, and chat with users by name.

### 5. Google Calendar Setup (Optional)

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Create a new project (or use existing)
3. Enable **Google Calendar API** in APIs & Services > Library
4. Go to **APIs & Services > Credentials**
5. Click **Create Credentials > OAuth client ID**
6. Select **Desktop app** type
7. Download the JSON file and save it as `credentials.json` in the project root
8. Go to **OAuth consent screen** and add your test Gmail accounts as test users

### 6. Run the App
```bash
python app.py
```

Open **http://localhost:5000** in your browser.

---

## 📋 Demo Flow (Showcase)

### Preparation (Before Showcase)
1. Open http://localhost:5000
2. Go to **Register** → Register your voice (5 samples) + your Gmail
3. Go to **Register** → Register your friend's voice + their Gmail
4. Click **Link Google Calendar** for both of you

### Live Demo
1. Go to **Assistant** -> Click **Start Assistant**
2. **You:** Say "Hey Cortana, set a reminder for tomorrow at 5pm to buy groceries"
   - Shows your identity + creates event on YOUR Google Calendar
3. **Friend:** Say "Hey Cortana, remind me to submit the assignment on Friday at 3pm"
   - Shows friend's identity + creates event on THEIR Google Calendar
4. **Faculty:** Go to Register -> Register their voice + name only (no email)
5. **Faculty:** Say "Hey Cortana, what is the capital of France?"
   - Cortana identifies them by name and answers: "Great question, Professor! Paris is the capital of France..."
6. **Anyone:** Ask Cortana trivia, science questions, or just chat
   - She always addresses you by name, making it personal
7. Go to **Analysis** -> Show comparative results of all 4 algorithms

---

## 🧠 Speaker Identification Algorithms

| Algorithm | Type | Dimensions | Approach |
|-----------|------|-----------|----------|
| MFCC + GMM | Traditional ML | 39-dim features | Per-speaker Gaussian Mixture Model |
| MFCC + SVM | Traditional ML | 78-dim aggregated | Support Vector Machine classifier |
| ECAPA-TDNN | Deep Learning | 192-dim embedding | State-of-the-art from SpeechBrain |
| d-vector (GE2E) | Deep Learning | 256-dim embedding | Google's Resemblyzer encoder |

---

## 📁 Project Structure

```
Bio Signal Analysis/
├── app.py                  # Flask server (main entry)
├── config.py               # Configuration
├── requirements.txt        # Dependencies
├── credentials.json        # Google OAuth (you provide)
├── core/
│   ├── wake_word.py        # Fuzzy keyword detection
│   ├── noise_suppression.py # Optional spectral gating
│   ├── speaker_id.py       # Speaker ID orchestrator
│   ├── speech_to_text.py   # Whisper transcription
│   ├── intent_parser.py    # Gemini LLM-powered intent parsing + Q&A
│   ├── calendar_service.py # Google Calendar API
│   └── tts.py              # Text-to-speech
├── algorithms/
│   ├── mfcc_gmm.py         # MFCC + GMM
│   ├── mfcc_svm.py         # MFCC + SVM
│   ├── ecapa_tdnn.py       # ECAPA-TDNN
│   └── dvector.py          # d-vector
├── static/
│   ├── css/style.css       # Dashboard styles
│   └── js/app.js           # Dashboard JS
├── templates/
│   ├── index.html          # Home
│   ├── register.html       # Voice registration
│   ├── assistant.html      # Live assistant
│   └── analysis.html       # Analysis dashboard
└── models/                 # Auto-generated data
    ├── profiles/            # Trained models
    ├── recordings/          # Voice samples
    └── tokens/              # Google OAuth tokens
```

## ⚙️ Configuration

Edit `config.py` to change settings:
- `GEMINI_API_KEY` -- Your Gemini API key (or set via environment variable)
- `GEMINI_MODEL` -- Gemini model to use (default: "gemini-2.0-flash")
- `NOISE_SUPPRESSION_ENABLED` -- Toggle noise suppression (default: off)
- `WHISPER_MODEL` -- Whisper model size (default: "small")
- `WAKE_WORD_THRESHOLD` -- Fuzzy match sensitivity (default: 75)
- `NUM_ENROLLMENT_SAMPLES` -- Samples per speaker (default: 5)
