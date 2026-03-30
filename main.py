#!/usr/bin/env python3
"""
MAHI KHAN — Agentic Voice Assistant
Speech Recognition: Google Gemini API (free tier)
TTS: pyttsx3 (100% local)
All command execution: local only
"""

import os
import sys
import time
import json
import base64
import platform
import subprocess
import threading
import urllib.request
import urllib.error
from datetime import datetime

# ── Audio recording ──────────────────────────────────────────────────────────
try:
    import sounddevice as sd
    import numpy as np
    import scipy.io.wavfile as wav
    AUDIO_AVAILABLE = True
except ImportError:
    AUDIO_AVAILABLE = False

# ── Text-to-Speech (local, no internet) ─────────────────────────────────────
try:
    import pyttsx3
    _tts = pyttsx3.init()
    _tts.setProperty("rate", 170)
    _tts.setProperty("volume", 1.0)
    TTS_OK = True
except Exception:
    TTS_OK = False

# ── Config ───────────────────────────────────────────────────────────────────
SYSTEM        = platform.system()          # Windows / Darwin / Linux
WAKE_WORDS    = ["hey mahi khan", "hey mahi", "mahi khan"]
SAMPLE_RATE   = 16000
RECORD_SECS   = 5        # seconds to record per utterance
SILENCE_THRES = 500      # RMS threshold to detect end of speech

# ── Gemini API settings ──────────────────────────────────────────────────────
GEMINI_API_KEY = ""      # ← Paste your free key here  (aistudio.google.com)
GEMINI_MODEL   = "gemini-2.5-flash-preview-04-17"
GEMINI_URL     = (
    f"https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent?key="
)


# ════════════════════════════════════════════════════════════════════════════
#  SETUP CHECK
# ════════════════════════════════════════════════════════════════════════════
def check_api_key() -> bool:
    key = GEMINI_API_KEY.strip()
    if not key:
        # Try environment variable
        env_key = os.environ.get("GEMINI_API_KEY", "AIzaSyAuLEdUL8sn594UhLMDrbmv2gUaQ6cXWZc").strip()
        if env_key:
            globals()["GEMINI_API_KEY"] = env_key
            return True
        print("\n" + "="*62)
        print("  NO GEMINI API KEY FOUND!")
        print()
        print("  1. Go to: https://aistudio.google.com/app/apikey")
        print("  2. Click  'Create API Key'  (FREE – no credit card)")
        print("  3. Copy the key")
        print("  4. Open main.py and paste it here:")
        print("     GEMINI_API_KEY = \"your-key-here\"")
        print()
        print("  OR set environment variable:")
        print("     set GEMINI_API_KEY=your-key-here   (Windows CMD)")
        print("     $env:GEMINI_API_KEY='your-key-here' (PowerShell)")
        print("="*62 + "\n")
        return False
    return True


# ════════════════════════════════════════════════════════════════════════════
#  TEXT-TO-SPEECH  (local)
# ════════════════════════════════════════════════════════════════════════════
def speak(text: str):
    print(f"\n[MAHI KHAN] {text}\n")
    if TTS_OK:
        try:
            _tts.say(text)
            _tts.runAndWait()
        except Exception:
            pass


# ════════════════════════════════════════════════════════════════════════════
#  AUDIO RECORDING
# ════════════════════════════════════════════════════════════════════════════
def record_until_silence(max_seconds: int = 6, silence_after: float = 1.2) -> bytes | None:
    """
    Record from microphone.
    Stops automatically after `silence_after` seconds of silence,
    or after `max_seconds` total.
    Returns raw WAV bytes or None.
    """
    if not AUDIO_AVAILABLE:
        return None

    print("[🎤 Listening...]")
    chunks     = []
    sr         = SAMPLE_RATE
    block_dur  = 0.1                     # 100ms blocks
    block_size = int(sr * block_dur)
    silent_blocks = 0
    max_silent  = int(silence_after / block_dur)
    max_blocks  = int(max_seconds   / block_dur)
    started_talking = False

    try:
        with sd.InputStream(samplerate=sr, channels=1,
                            dtype="int16", blocksize=block_size) as stream:
            for _ in range(max_blocks):
                audio_block, _ = stream.read(block_size)
                rms = int(np.sqrt(np.mean(audio_block.astype(np.float32) ** 2)))
                chunks.append(audio_block.copy())

                if rms > SILENCE_THRES:
                    started_talking = True
                    silent_blocks = 0
                elif started_talking:
                    silent_blocks += 1
                    if silent_blocks >= max_silent:
                        break

    except Exception as e:
        print(f"[Audio error] {e}")
        return None

    if not chunks or not started_talking:
        return None

    audio_np = np.concatenate(chunks, axis=0)

    # Write to a fixed path (avoids Windows file-lock on NamedTemporaryFile)
    tmp_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_mahi_audio.wav")
    wav.write(tmp_path, sr, audio_np)
    with open(tmp_path, "rb") as f:
        wav_bytes = f.read()
    try:
        os.remove(tmp_path)
    except Exception:
        pass  # file will be overwritten next time anyway
    return wav_bytes


# ════════════════════════════════════════════════════════════════════════════
#  GEMINI API  — Speech-to-Text + Intent Understanding
# ════════════════════════════════════════════════════════════════════════════
SYSTEM_PROMPT = """
You are a speech recognition and intent extraction engine for a local voice assistant named MAHI KHAN.

Your job:
1. Transcribe the audio exactly.
2. Extract the user's intent as a clean command.

Respond ONLY in this exact JSON format (no markdown, no explanation):
{
  "transcript": "<exact words heard>",
  "command": "<clean command text, lowercase>",
  "wake_word_detected": true/false
}

Wake words are: "hey mahi khan", "hey mahi", "mahi khan"

If no speech is detected, respond:
{"transcript": "", "command": "", "wake_word_detected": false}
"""

def transcribe_audio(wav_bytes: bytes) -> dict:
    """Send audio to Gemini and get transcript + intent."""
    key = GEMINI_API_KEY.strip() or os.environ.get("GEMINI_API_KEY", "")
    if not key:
        return {"transcript": "", "command": "", "wake_word_detected": False}

    audio_b64 = base64.b64encode(wav_bytes).decode("utf-8")

    payload = {
        "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
        "contents": [{
            "parts": [
                {
                    "inline_data": {
                        "mime_type": "audio/wav",
                        "data": audio_b64
                    }
                },
                {"text": "Transcribe and extract command from this audio."}
            ]
        }],
        "generationConfig": {
            "temperature": 0,
            "maxOutputTokens": 200
        }
    }

    body = json.dumps(payload).encode("utf-8")
    url  = GEMINI_URL + key

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data     = json.loads(resp.read())
            raw_text = data["candidates"][0]["content"]["parts"][0]["text"].strip()

            # Strip markdown fences if any
            raw_text = raw_text.replace("```json", "").replace("```", "").strip()
            result   = json.loads(raw_text)
            print(f"[HEARD] {result.get('transcript', '')}")
            return result

    except urllib.error.HTTPError as e:
        body = e.read().decode()
        if "quota" in body.lower() or "429" in str(e.code):
            print("[API] Rate limit hit. Waiting 10 seconds...")
            time.sleep(10)
        else:
            print(f"[API Error {e.code}] {body[:200]}")
    except Exception as e:
        print(f"[Gemini error] {e}")

    return {"transcript": "", "command": "", "wake_word_detected": False}


def ask_gemini_text(text: str) -> str:
    """Use Gemini to understand a text command and return clean intent."""
    key = GEMINI_API_KEY.strip() or os.environ.get("GEMINI_API_KEY", "")
    if not key:
        return text

    payload = {
        "contents": [{
            "parts": [{"text": (
                "Extract the core command from this voice input. "
                "Return only the clean command, nothing else.\n"
                f"Input: {text}"
            )}]
        }],
        "generationConfig": {"temperature": 0, "maxOutputTokens": 100}
    }

    body = json.dumps(payload).encode("utf-8")
    req  = urllib.request.Request(
        GEMINI_URL + key,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read())
            return data["candidates"][0]["content"]["parts"][0]["text"].strip()
    except Exception:
        return text


# ════════════════════════════════════════════════════════════════════════════
#  AGENTIC MEMORY
# ════════════════════════════════════════════════════════════════════════════
class AgentMemory:
    def __init__(self, max_turns: int = 10):
        self.turns       = []
        self.max_turns   = max_turns
        self.last_opened = None

    def remember(self, role: str, content: str):
        self.turns.append({"role": role, "content": content})
        if len(self.turns) > self.max_turns:
            self.turns.pop(0)

MEMORY = AgentMemory()


# ════════════════════════════════════════════════════════════════════════════
#  ACTION LIBRARY  (all local)
# ════════════════════════════════════════════════════════════════════════════
APP_ALIASES = {
    "vscode":              ["code"],
    "vs code":             ["code"],
    "visual studio code":  ["code"],
    "notepad":             ["notepad"],
    "notepad++":           ["notepad++", "notepad++.exe"],
    "sublime":             ["subl"],
    "chrome":              ["chrome", "google-chrome"],
    "google chrome":       ["chrome", "google-chrome"],
    "firefox":             ["firefox"],
    "edge":                ["msedge"],
    "brave":               ["brave-browser", "brave"],
    "discord":             ["discord"],
    "slack":               ["slack"],
    "zoom":                ["zoom"],
    "teams":               ["teams"],
    "spotify":             ["spotify"],
    "vlc":                 ["vlc"],
    "terminal":            ["cmd", "bash", "gnome-terminal", "konsole", "xterm"],
    "cmd":                 ["cmd"],
    "command prompt":      ["cmd"],
    "powershell":          ["powershell"],
    "task manager":        ["taskmgr"],
    "settings":            ["ms-settings:"],
    "calculator":          ["calc", "gnome-calculator"],
    "paint":               ["mspaint"],
    "word":                ["winword", "libreoffice --writer"],
    "excel":               ["excel", "libreoffice --calc"],
    "powerpoint":          ["powerpnt", "libreoffice --impress"],
    "file explorer":       ["explorer"],
    "file manager":        ["explorer", "nautilus", "thunar"],
    "pycharm":             ["pycharm", "charm"],
    "postman":             ["postman"],
    "obs":                 ["obs"],
    "blender":             ["blender"],
    "cursor":              ["cursor"],
    "android studio":      ["studio"],
    "telegram":            ["telegram-desktop", "telegram"],
    "whatsapp":            ["whatsapp"],
    "skype":               ["skype"],
    "steam":               ["steam"],
}

FOLDER_MAP = {
    "downloads": "Downloads",
    "download":  "Downloads",
    "documents": "Documents",
    "document":  "Documents",
    "desktop":   "Desktop",
    "pictures":  "Pictures",
    "picture":   "Pictures",
    "photos":    "Pictures",
    "music":     "Music",
    "videos":    "Videos",
    "video":     "Videos",
    "home":      "",           # home dir itself
}


def _launch(cmd: str | list) -> bool:
    try:
        if isinstance(cmd, str):
            if SYSTEM == "Windows":
                subprocess.Popen(cmd, shell=True,
                                 creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
            elif SYSTEM == "Darwin":
                subprocess.Popen(["open", "-a", cmd])
            else:
                subprocess.Popen(cmd.split(),
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except Exception:
        return False


def open_application(name: str) -> str:
    name = name.lower().strip()
    candidates = APP_ALIASES.get(name, [name])
    for cmd in candidates:
        if cmd.startswith("ms-settings:"):
            try:
                os.startfile(cmd); MEMORY.last_opened = name; return f"Opening {name}."
            except Exception: continue
        if _launch(cmd):
            MEMORY.last_opened = name
            return f"Opening {name}."
    return f"I couldn't find {name}. Make sure it's installed."


def open_folder(name: str) -> str:
    name   = name.lower().strip()
    home   = os.path.expanduser("~")
    subdir = FOLDER_MAP.get(name, name.capitalize())
    path   = home if subdir == "" else os.path.join(home, subdir)

    if not os.path.isdir(path):
        return f"Folder '{name}' not found on your computer."

    try:
        if SYSTEM == "Windows":
            os.startfile(path)
        elif SYSTEM == "Darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
        MEMORY.last_opened = path
        return f"Opening {name} folder."
    except Exception as e:
        return f"Could not open folder: {e}"


def open_website(url: str) -> str:
    if not url.startswith("http"):
        url = "https://" + url
    try:
        if SYSTEM == "Windows":
            os.startfile(url)
        elif SYSTEM == "Darwin":
            subprocess.Popen(["open", url])
        else:
            subprocess.Popen(["xdg-open", url])
        return f"Opening {url}."
    except Exception as e:
        return f"Could not open website: {e}"


def close_application(name: str) -> str:
    name = name.lower().strip()
    PROC = {
        "chrome": "chrome", "firefox": "firefox",
        "vscode": "code", "vs code": "code",
        "discord": "discord", "spotify": "spotify",
        "slack": "slack", "notepad": "notepad",
        "teams": "teams", "zoom": "zoom",
    }
    proc = PROC.get(name, name)
    try:
        if SYSTEM == "Windows":
            subprocess.run(["taskkill", "/F", "/IM", f"{proc}.exe"],
                           check=True, capture_output=True)
        else:
            subprocess.run(["pkill", "-f", proc], check=True, capture_output=True)
        return f"Closed {name}."
    except Exception:
        return f"Could not close {name}. It might not be running."


def get_time()   -> str: return f"The time is {datetime.now().strftime('%I:%M %p')}."
def get_date()   -> str: return f"Today is {datetime.now().strftime('%A, %B %d, %Y')}."
def system_info()-> str:
    n = datetime.now()
    return (f"It is {n.strftime('%A %B %d %Y')}, {n.strftime('%I:%M %p')}. "
            f"Running {SYSTEM} {platform.release()}.")


def search_file(name: str) -> str:
    home, matches = os.path.expanduser("~"), []
    for root, dirs, files in os.walk(home):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for f in files:
            if name.lower() in f.lower():
                matches.append(os.path.join(root, f))
            if len(matches) >= 5: break
        if len(matches) >= 5: break
    return ("Found: " + "; ".join(matches)) if matches else f"No file matching '{name}' found."


def create_folder(name: str) -> str:
    path = os.path.join(os.path.expanduser("~"), "Desktop", name)
    os.makedirs(path, exist_ok=True)
    return f"Folder '{name}' created on Desktop."


def take_screenshot() -> str:
    try:
        import pyautogui
        path = os.path.join(os.path.expanduser("~"), "Desktop",
                            f"screenshot_{int(time.time())}.png")
        pyautogui.screenshot(path)
        return "Screenshot saved to Desktop."
    except ImportError:
        return "Install pyautogui to enable screenshots: pip install pyautogui"


def system_power(mode: str) -> str:
    speak(f"Initiating {mode} in 10 seconds.")
    def _do():
        time.sleep(10)
        if SYSTEM == "Windows":
            cmds = {"shutdown": "shutdown /s /t 0",
                    "restart":  "shutdown /r /t 0",
                    "sleep":    "rundll32.exe powrprof.dll,SetSuspendState 0,1,0"}
            subprocess.Popen(cmds[mode], shell=True)
        else:
            cmds = {"shutdown": ["sudo","shutdown","-h","now"],
                    "restart":  ["sudo","reboot"],
                    "sleep":    ["systemctl","suspend"]}
            subprocess.Popen(cmds[mode])
    threading.Thread(target=_do, daemon=True).start()
    return f"{mode.capitalize()} scheduled. Say 'cancel shutdown' to abort."


def cancel_shutdown() -> str:
    if SYSTEM == "Windows": subprocess.Popen("shutdown /a", shell=True)
    return "Shutdown cancelled."


# ════════════════════════════════════════════════════════════════════════════
#  NATURAL LANGUAGE COMMAND PARSER
# ════════════════════════════════════════════════════════════════════════════
def _after(text: str, keywords: list) -> str:
    for kw in sorted(keywords, key=len, reverse=True):
        if kw in text:
            tail = text.split(kw, 1)[1]
            for filler in [" please", " now", " for me", " up", " the app", " application"]:
                tail = tail.replace(filler, "")
            return tail.strip(" .,")
    return ""


def parse_and_execute(text: str) -> str:
    t = text.lower().strip()
    MEMORY.remember("user", t)

    # Contextual pronouns
    if t in ("open it", "launch it", "start it"):
        return open_application(MEMORY.last_opened) if MEMORY.last_opened else "What should I open?"
    if t in ("close it", "close that"):
        return close_application(MEMORY.last_opened) if MEMORY.last_opened else "What should I close?"

    # Open folder
    folder_triggers = ["open the ", "open ", "go to ", "navigate to ", "show me "]
    folder_words    = ["folder", "directory", "downloads", "documents", "desktop",
                       "pictures", "photos", "music", "videos", "download"]
    open_triggers   = ["open the ", "open ", "launch ", "start ", "run "]

    if any(ft in t for ft in folder_triggers) and any(fw in t for fw in folder_words):
        target = _after(t, folder_triggers)
        for fw in ["folder", "directory", "the "]:
            target = target.replace(fw, "").strip()
        return open_folder(target)

    # Open application
    if any(ot in t for ot in open_triggers):
        target = _after(t, open_triggers)
        if not target:
            return "What would you like me to open?"
        if any(x in target for x in [".com", ".org", ".net", ".io", ".app", "www."]):
            return open_website(target)
        return open_application(target)

    # Close
    if any(x in t for x in ["close ", "quit ", "kill ", "exit "]):
        target = _after(t, ["close ", "quit ", "kill ", "exit "])
        return close_application(target) if target else "Which app?"

    # Website
    if any(x in t for x in ["open website", "browse to", "go to website"]):
        target = _after(t, ["open website ", "browse to ", "go to website "])
        return open_website(target)

    # Time / Date
    if any(x in t for x in ["what time", "current time", "tell me the time", "time is it"]):
        return get_time()
    if any(x in t for x in ["what date", "today's date", "what day", "date is it"]):
        return get_date()
    if any(x in t for x in ["system info", "what os", "my computer"]):
        return system_info()

    # Files
    if any(x in t for x in ["search for", "find file", "find the file", "look for"]):
        target = _after(t, ["search for ", "find file ", "find the file ", "look for "])
        return search_file(target)
    if any(x in t for x in ["create folder", "make folder", "new folder"]):
        target = _after(t, ["create folder ", "make folder ", "new folder named "])
        return create_folder(target) if target else "What should I name the folder?"
    if any(x in t for x in ["list files", "what's in", "show files"]):
        target = _after(t, ["list files in ", "what's in the ", "show files in "])
        return search_file(target)

    # Screenshot
    if "screenshot" in t: return take_screenshot()

    # Power
    if any(x in t for x in ["shut down", "shutdown", "turn off computer"]):
        return system_power("shutdown")
    if any(x in t for x in ["restart", "reboot"]):
        return system_power("restart")
    if any(x in t for x in ["sleep", "hibernate"]):
        return system_power("sleep")
    if "cancel shutdown" in t: return cancel_shutdown()

    # Help
    if any(x in t for x in ["help", "what can you do", "commands"]):
        return (
            "I can open apps like V S Code, Chrome, Discord and Spotify. "
            "Open folders like Downloads, Desktop and Documents. "
            "Search for files, create folders, take screenshots. "
            "Tell you the time and date. "
            "Shut down, restart, or sleep your computer. "
            "Just say hey Mahi Khan followed by your command!"
        )

    # Stop
    if any(x in t for x in ["stop", "goodbye", "bye mahi", "exit", "quit mahi"]):
        speak("Goodbye! Call me anytime.")
        sys.exit(0)

    return (
        f"I heard: {text}. "
        "I didn't understand that command. Say 'help' to hear what I can do."
    )


# ════════════════════════════════════════════════════════════════════════════
#  WAKE WORD DETECTION
# ════════════════════════════════════════════════════════════════════════════
def has_wake_word(text: str) -> bool:
    t = text.lower()
    return any(w in t for w in WAKE_WORDS)


def strip_wake_word(text: str) -> str:
    t = text.lower()
    for w in sorted(WAKE_WORDS, key=len, reverse=True):
        t = t.replace(w, "").strip(" ,.")
    return t


# ════════════════════════════════════════════════════════════════════════════
#  MAIN VOICE LOOP
# ════════════════════════════════════════════════════════════════════════════
def run_voice_mode():
    if not AUDIO_AVAILABLE:
        print("[ERROR] sounddevice / numpy / scipy not installed.")
        print("  Run: pip install sounddevice numpy scipy")
        return

    speak(
        "MAHI KHAN is online and ready. "
        "Say hey Mahi Khan followed by your command."
    )
    print("─" * 55)
    print("  Say:  'hey mahi khan open vscode'")
    print("  Say:  'hey mahi khan open downloads folder'")
    print("  Say:  'hey mahi khan help'  for all commands")
    print("─" * 55)

    active = False   # True after bare wake word, waiting for command

    while True:
        wav_bytes = record_until_silence(max_seconds=6)
        if wav_bytes is None:
            continue

        result = transcribe_audio(wav_bytes)
        transcript = result.get("transcript", "").strip()
        if not transcript:
            continue

        wake = result.get("wake_word_detected", False) or has_wake_word(transcript)

        if wake:
            command = result.get("command", "") or strip_wake_word(transcript)
            if command:
                print(f"[CMD] {command}")
                response = parse_and_execute(command)
                MEMORY.remember("assistant", response)
                speak(response)
                active = False
            else:
                speak("Yes? How can I help?")
                active = True

        elif active:
            command = result.get("command", transcript)
            print(f"[CMD] {command}")
            response = parse_and_execute(command)
            MEMORY.remember("assistant", response)
            speak(response)
            active = False

        else:
            # Background speech — ignore
            pass


# ════════════════════════════════════════════════════════════════════════════
#  TEXT MODE  (for testing or when mic is unavailable)
# ════════════════════════════════════════════════════════════════════════════
def run_text_mode():
    print("\n" + "="*55)
    print("  MAHI KHAN — Text Mode")
    print("  Type commands as if speaking them.")
    print("  Example: hey mahi khan open vscode")
    print("  Type 'exit' to quit.")
    print("="*55 + "\n")
    speak("MAHI KHAN text mode. Type your commands.")

    while True:
        try:
            user_input = input("You: ").strip()
            if not user_input: continue

            if has_wake_word(user_input):
                cmd = strip_wake_word(user_input)
                if not cmd:
                    print("[MAHI KHAN] Yes?")
                    cmd = input("You: ").strip()
            else:
                cmd = user_input

            response = parse_and_execute(cmd)
            MEMORY.remember("assistant", response)
            speak(response)

        except (KeyboardInterrupt, EOFError):
            speak("Goodbye!")
            break


# ════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse

    print("""
  ╔╦╗╔═╗╦ ╦╦    ╦╔═╦ ╦╔═╗╔╗╔
  ║║║╠═╣╠═╣║    ╠╩╗╠═╣╠═╣║║║
  ╩ ╩╩ ╩╩ ╩╩═╝  ╩ ╩╩ ╩╩ ╩╝╚╝
  Powered by Gemini AI  •  Commands run 100% locally
    """)

    parser = argparse.ArgumentParser(description="MAHI KHAN Voice Assistant")
    parser.add_argument("--text", action="store_true", help="Text input mode")
    args = parser.parse_args()

    if not check_api_key():
        print("\n[FALLBACK] Starting in text mode (no mic transcription).")
        run_text_mode()
    elif args.text:
        run_text_mode()
    else:
        run_voice_mode()