"""
Google Calendar Service

Manages per-user OAuth2 authentication and calendar event creation.
Each registered user gets their own token stored separately.
"""
import os
import json
from datetime import datetime, timedelta
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from google.auth.transport.requests import Request
from googleapiclient.discovery import build
import config


def _get_token_path(speaker_name):
    """Get the token file path for a specific user."""
    return os.path.join(config.TOKENS_DIR, f"token_{speaker_name}.json")


def authenticate_user(speaker_name):
    """
    Authenticate a user with Google Calendar via OAuth2.
    Opens a browser for the user to authorize.
    
    Args:
        speaker_name: Name of the speaker/user
    
    Returns:
        bool: True if authentication successful
    """
    if not os.path.exists(config.GOOGLE_CREDENTIALS_FILE):
        print(f"❌ Google credentials file not found at {config.GOOGLE_CREDENTIALS_FILE}")
        print("   Please download credentials.json from Google Cloud Console.")
        return False
    
    creds = None
    token_path = _get_token_path(speaker_name)
    
    # Check for existing token
    if os.path.exists(token_path):
        creds = Credentials.from_authorized_user_file(token_path, config.GOOGLE_SCOPES)
    
    # If no valid credentials, do the OAuth flow
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            print(f"\n🔐 Opening browser for {speaker_name}'s Google Calendar authorization...")
            print(f"   Please sign in with {speaker_name}'s Gmail account.\n")
            flow = InstalledAppFlow.from_client_secrets_file(
                config.GOOGLE_CREDENTIALS_FILE,
                config.GOOGLE_SCOPES
            )
            creds = flow.run_local_server(port=0)
        
        # Save the credentials
        with open(token_path, 'w') as token:
            token.write(creds.to_json())
    
    print(f"✅ {speaker_name} authenticated with Google Calendar.")
    return True


def is_authenticated(speaker_name):
    """Check if a user has valid Google Calendar credentials."""
    token_path = _get_token_path(speaker_name)
    if not os.path.exists(token_path):
        return False
    
    try:
        creds = Credentials.from_authorized_user_file(token_path, config.GOOGLE_SCOPES)
        return creds and (creds.valid or creds.refresh_token)
    except Exception:
        return False


def _get_service(speaker_name):
    """Get a Google Calendar service for a specific user."""
    token_path = _get_token_path(speaker_name)
    
    if not os.path.exists(token_path):
        raise Exception(f"No Google Calendar token for {speaker_name}. Please authenticate first.")
    
    creds = Credentials.from_authorized_user_file(token_path, config.GOOGLE_SCOPES)
    
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        with open(token_path, 'w') as token:
            token.write(creds.to_json())
    
    service = build('calendar', 'v3', credentials=creds)
    return service


def create_reminder(speaker_name, task, reminder_datetime, duration_minutes=30):
    """
    Create a Google Calendar event/reminder for a specific user.
    
    Args:
        speaker_name: Name of the speaker (determines which calendar)
        task: Description of the reminder
        reminder_datetime: ISO format datetime string or datetime object
        duration_minutes: Duration of the event in minutes
    
    Returns:
        dict with event details or error info
    """
    if not is_authenticated(speaker_name):
        return {
            "success": False,
            "error": f"No Google Calendar linked for {speaker_name}."
        }
    
    try:
        service = _get_service(speaker_name)
        
        # Parse datetime
        if isinstance(reminder_datetime, str):
            dt = datetime.fromisoformat(reminder_datetime)
        else:
            dt = reminder_datetime
        
        end_dt = dt + timedelta(minutes=duration_minutes)
        
        # Create event
        event = {
            'summary': task,
            'description': f'Reminder set by Cortana voice assistant for {speaker_name}',
            'start': {
                'dateTime': dt.isoformat(),
                'timeZone': 'Asia/Kolkata',  # IST
            },
            'end': {
                'dateTime': end_dt.isoformat(),
                'timeZone': 'Asia/Kolkata',
            },
            'reminders': {
                'useDefault': False,
                'overrides': [
                    {'method': 'popup', 'minutes': 10},
                    {'method': 'popup', 'minutes': 0},  # At the time
                ],
            },
        }
        
        created_event = service.events().insert(
            calendarId='primary',
            body=event
        ).execute()
        
        return {
            "success": True,
            "event_id": created_event.get('id'),
            "event_link": created_event.get('htmlLink'),
            "summary": task,
            "start": dt.isoformat(),
            "speaker": speaker_name
        }
    
    except Exception as e:
        return {
            "success": False,
            "error": str(e)
        }
