"""
Intent Parser Module — Powered by Gemini LLM

Uses Google Gemini (free tier) via the google-genai SDK to:
1. Classify intent (reminder, greeting, question, who_am_i, chat)
2. Extract reminder details (task, datetime) with natural language understanding
3. Answer general knowledge questions conversationally
4. Personalize all responses with the speaker's name

Falls back to regex-based parsing if Gemini is unavailable.
"""
import json
import re
import dateparser
from datetime import datetime, timedelta
import config

# Global Gemini client (loaded once)
_gemini_client = None
_gemini_available = None  # None = not yet checked, True/False = checked


def _init_gemini():
    """Initialize Gemini client. Call once at startup."""
    global _gemini_client, _gemini_available
    
    # Already initialized (success or failure) — return cached result
    if _gemini_available is not None:
        return _gemini_available
    
    if not config.GEMINI_API_KEY:
        print("[WARNING] No GEMINI_API_KEY set. Using regex fallback for intent parsing.")
        print("   Get a free key at: https://aistudio.google.com/apikey")
        print("   Then set it: set GEMINI_API_KEY=your_key_here")
        _gemini_available = False
        return False
    
    try:
        from google import genai
        _gemini_client = genai.Client(api_key=config.GEMINI_API_KEY)
        _gemini_available = True
        print("[OK] Gemini LLM initialized successfully.")
        return True
    except Exception as e:
        print(f"[WARNING] Failed to initialize Gemini: {e}")
        _gemini_available = False
        return False


def _get_system_prompt():
    """System prompt that defines Cortana's personality and response format."""
    now = datetime.now()
    return f"""You are Cortana, a smart and friendly voice assistant for a household. 
You are warm, witty, and helpful. You always address users by their name to make interactions personal.

Current date and time: {now.strftime('%A, %B %d, %Y at %I:%M %p')}

Your job is to understand what the user wants and respond appropriately. You must ALWAYS respond with valid JSON in this exact format:

{{
  "intent": "<one of: reminder, greeting, who_am_i, question, chat>",
  "response": "<your spoken response to the user — keep it concise, conversational, and always mention their name>",
  "reminder_task": "<if intent is reminder: the task description, otherwise null>",
  "reminder_datetime": "<if intent is reminder: ISO 8601 datetime string like 2026-04-02T17:00:00, otherwise null>"
}}

Rules:
- For REMINDERS: Extract what the task is and when it should happen. Use the current date/time above to compute relative dates like "tomorrow", "next Friday", "in 2 hours". Always set a specific datetime. If no time is specified, default to 9:00 AM. The response should confirm what you're setting.
- For GREETINGS: If the user just says hi or hello with no other content, greet them warmly by name. Intent should be "greeting".
- For WHO_AM_I: If they ask who they are, tell them their name enthusiastically. Intent should be "who_am_i". 
- For QUESTIONS: If they ask a factual question or want to know something, answer it helpfully and concisely (2-3 sentences max). Use their name naturally. Intent should be "question".
- For CHAT: General conversation, jokes, compliments, etc. Be personable. Intent should be "chat".
- ALWAYS keep responses SHORT (1-3 sentences) since they will be spoken aloud via TTS.
- ALWAYS mention the user's name at least once in your response.
- NEVER use markdown, emojis, or special formatting in the response — it will be read aloud.

IMPORTANT: Return ONLY the JSON object. No other text, no markdown, no code blocks."""


def parse_intent(text, speaker_name="Unknown"):
    """
    Parse the intent from transcribed text using Gemini LLM.
    Falls back to regex-based parsing if Gemini is unavailable.
    
    Args:
        text: Transcribed text (wake word already removed)
        speaker_name: Identified speaker name
    
    Returns:
        dict with:
            - intent: "reminder", "greeting", "who_am_i", "question", "chat"
            - parameters: intent-specific data
            - response: text response to speak back
    """
    # Handle empty text
    if not text or not text.strip():
        return {
            "intent": "greeting",
            "parameters": {"speaker": speaker_name},
            "response": f"Hello, {speaker_name}! How can I help you?"
        }
    
    # Try Gemini first
    if _init_gemini() and _gemini_available:
        result = _parse_with_gemini(text, speaker_name)
        if result:
            return result
    
    # Fallback to regex
    return _parse_with_regex(text, speaker_name)


def _parse_with_gemini(text, speaker_name):
    """Use Gemini to parse intent and generate response."""
    global _gemini_client
    
    try:
        from google import genai
        from google.genai import types
        
        prompt = f"The user's name is {speaker_name}. They said: \"{text}\""
        
        response = _gemini_client.models.generate_content(
            model=config.GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=_get_system_prompt(),
                temperature=0.7,
                max_output_tokens=500,
                response_mime_type="application/json"
            )
        )
        
        # Parse JSON response
        response_text = response.text.strip()
        
        # Clean up any markdown code block wrapping
        if response_text.startswith("```"):
            response_text = re.sub(r'^```(?:json)?\s*', '', response_text)
            response_text = re.sub(r'\s*```$', '', response_text)
        
        data = json.loads(response_text)
        
        intent = data.get("intent", "chat")
        spoken_response = data.get("response", f"I'm here, {speaker_name}!")
        
        result = {
            "intent": intent,
            "parameters": {"speaker": speaker_name, "text": text},
            "response": spoken_response
        }
        
        # If it's a reminder, extract task and datetime
        if intent == "reminder":
            task = data.get("reminder_task", text)
            dt_str = data.get("reminder_datetime")
            
            # Parse the datetime
            reminder_dt = None
            if dt_str:
                try:
                    reminder_dt = datetime.fromisoformat(dt_str)
                except (ValueError, TypeError):
                    # Try dateparser as fallback
                    reminder_dt = dateparser.parse(dt_str, settings={
                        'PREFER_DATES_FROM': 'future',
                        'RETURN_AS_TIMEZONE_AWARE': False
                    })
            
            if reminder_dt is None:
                reminder_dt = datetime.now() + timedelta(hours=1)
            
            formatted_time = reminder_dt.strftime("%B %d, %Y at %I:%M %p")
            
            result["parameters"] = {
                "task": task,
                "datetime": reminder_dt.isoformat(),
                "datetime_formatted": formatted_time,
                "speaker": speaker_name
            }
        
        return result
    
    except json.JSONDecodeError as e:
        print(f"[WARNING] Gemini returned invalid JSON: {e}")
        # Try to extract a plain response
        try:
            response_text = response.text.strip()
            return {
                "intent": "chat",
                "parameters": {"speaker": speaker_name, "text": text},
                "response": response_text[:200]  # Truncate long responses
            }
        except Exception:
            return None
    
    except Exception as e:
        print(f"[WARNING] Gemini error: {e}")
        return None


# ─── Regex Fallback (no LLM needed) ─────────────────────────

def _parse_with_regex(text, speaker_name):
    """Fallback regex-based intent parser (when Gemini is unavailable)."""
    text_lower = text.lower().strip()
    
    # Check for greeting
    greetings = ["hello", "hi", "hey", "good morning", "good afternoon",
                 "good evening", "howdy", "what's up", "sup"]
    for g in greetings:
        if text_lower.startswith(g) or text_lower == g:
            return {
                "intent": "greeting",
                "parameters": {"speaker": speaker_name},
                "response": f"Hello, {speaker_name}! How can I help you?"
            }
    
    # Check for "who am I"
    who_patterns = [r"who am i", r"what'?s my name", r"do you know me",
                    r"recognize me", r"who is (speaking|talking)", r"identify me"]
    for pattern in who_patterns:
        if re.search(pattern, text_lower):
            return {
                "intent": "who_am_i",
                "parameters": {"speaker": speaker_name},
                "response": f"You are {speaker_name}!"
            }
    
    # Check for reminder
    reminder_keywords = ["remind", "reminder", "schedule", "calendar", 
                         "appointment", "event", "set a"]
    if any(k in text_lower for k in reminder_keywords):
        return _parse_reminder_regex(text, speaker_name)
    
    # Default: unknown / question
    return {
        "intent": "question",
        "parameters": {"speaker": speaker_name, "text": text},
        "response": f"I heard you say: '{text}'. I'd love to help, {speaker_name}, but I need Gemini AI to answer questions. Please set a GEMINI_API_KEY."
    }


def _parse_reminder_regex(text, speaker_name):
    """Regex-based reminder parsing (fallback)."""
    text_lower = text.lower().strip()
    
    patterns = [
        r"remind me to (.+?)(?:\s+(?:on|at|by|for|tomorrow|today|next|this|in \d)(.*))",
        r"remind me (?:to )?(.+)",
        r"set a reminder (?:for |to )?(.+?)(?:\s+(?:on|at|by|for|tomorrow|today|next|this|in \d)(.*))",
        r"set a reminder (?:for |to )?(.+)",
    ]
    
    task = text
    time_text = text
    
    for pattern in patterns:
        match = re.search(pattern, text_lower)
        if match:
            groups = match.groups()
            task = groups[0].strip()
            if len(groups) > 1 and groups[1]:
                time_text = groups[1].strip()
            break
    
    # Parse datetime
    parsed_time = dateparser.parse(time_text, settings={
        'PREFER_DATES_FROM': 'future',
        'RETURN_AS_TIMEZONE_AWARE': False
    })
    
    if parsed_time is None or parsed_time <= datetime.now():
        parsed_time = datetime.now() + timedelta(hours=1)
    
    formatted_time = parsed_time.strftime("%B %d, %Y at %I:%M %p")
    
    return {
        "intent": "reminder",
        "parameters": {
            "task": task,
            "datetime": parsed_time.isoformat(),
            "datetime_formatted": formatted_time,
            "speaker": speaker_name
        },
        "response": f"Got it, {speaker_name}! I've set a reminder for '{task}' on {formatted_time}."
    }
