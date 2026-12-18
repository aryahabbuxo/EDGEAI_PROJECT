"""
hub/reply.py -- the short reply for the owner: a small language model if one is running, else a template.

The language model runs OFFLINE on your laptop with Ollama (https://ollama.com):
    ollama pull qwen2.5:0.5b        (about 400 MB, once)
Ollama then serves it at http://localhost:11434. Nothing leaves the laptop.

Team 5 changes (see the report, "The reply"):
  1. Templates say what happened in plain words (which gesture or word caused it), how many visitors so far today,
     and the battery estimate from our Assignment 1 model. A good template earns the same marks as a model, and it
     can never say something false, so it is our default when the model misbehaves.
  2. Guard rails on the language model's sentence. A reply is used only if it is one sentence of at most 25 words,
     every number in it is one we gave it (visitor count, battery days), it does not describe or identify a person,
     it does not tell the owner to open or unlock anything, and it does not mention recordings, cameras or emergency
     services. An urgent reply must contain the word "urgent". Anything else falls back to the template, and the
     reason is logged in reply_source, so a rejected reply can be explained.
  3. Do not disturb, held rings and on/off are always templates: they are state the owner relies on.
  4. When the model is slow (over HUB_LM_TIMEOUT seconds) or fails, the template answers and the model is not asked
     again for 60 s, so replies never pile up (as in the kit).
"""
import os
import re
import time

import requests

LM = os.environ.get("HUB_LM", "qwen2.5:0.5b")
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")

TIMEOUT_S = float(os.environ.get("HUB_LM_TIMEOUT", "5"))   # past this, the template answers instead
BACKOFF_S = 60          # after the language model fails or times out, use the template for this long,
_lm_down_until = 0.0    # so one slow model cannot make every later reply wait
MAX_WORDS = 25

CAUSES = {  # what the board detected, in the owner's words
    "gesture:wave": "waved at the door", "gesture:knock": "knocked", "gesture:circle": "drew a circle in the air",
    "gesture:shake": "shook the doorbell", "gesture:tilt": "tilted the doorbell",
    "word:go": 'said "go"', "word:on": 'said "on"', "word:stop": 'said "stop"', "word:off": 'said "off"',
}

TEMPLATES = {
    "visitor": "Someone is at the door: a visitor {cause}. Visitor {visitors} today.",
    "ring": "A visitor {cause}: they are asking you to come to the door.",
    "message": "A visitor {cause}: they want to leave you a message.",
    "cancel": "The visitor {cause}: they cancelled, nothing to do.",
    "urgent": "URGENT: a visitor {cause}. Please come to the door now.",
    "dnd_on": "Do not disturb is ON. Rings and messages will be held; urgent visitors still get through.",
    "dnd_off": "Do not disturb is OFF. {held_note}",
    "held": "Held for later (do not disturb is on): a visitor {cause} to {what}.",
}

PROMPT = ("You are a smart doorbell talking to the owner of the house. Write ONE short, friendly sentence "
          "(at most 20 words) about this event, using only these facts. Event: {action_words}. "
          "Visitors today: {visitors}. Battery: {battery}. "
          "Do not describe the visitor, do not invent anything, and do not give advice.")

# a reply that says any of these is never used: it would describe or identify a person, give an unsafe instruction,
# or claim things the doorbell does not do (it keeps no sound, no images, calls no one)
BLOCKED = re.compile(r"\b(he|she|him|her|man|men|woman|women|guy|lady|boy|girl|child|children|kids?|stranger|suspicious|"
                     r"dangerous|unlock\w*|open the (front )?(door|gate)|let (them|him|her|the visitor) in|password|code|"
                     r"police|ambulance|fire|emergency services|call 911|cameras?|photos?|videos?|record\w*|voice|"
                     r"recogni[sz]\w*|identif\w*|not urgent)\b", re.I)


def battery_text(days_left):
    if days_left is None:
        return "battery estimate unavailable"
    return f"about {days_left:.0f} days left"


def check_lm_reply(text, action, visitors, days_left):
    """Returns '' if the language model's sentence may be shown, else the reason it is rejected."""
    if not text:
        return "empty"
    if len(text.split()) > MAX_WORDS:
        return f"longer than {MAX_WORDS} words"
    if len(re.findall(r"[.!?](\s|$)", text)) > 1:
        return "more than one sentence"
    if BLOCKED.search(text):
        return f"blocked phrase '{BLOCKED.search(text).group(0)}'"
    allowed = {str(visitors)} | ({f"{days_left:.0f}", f"{days_left:.1f}"} if days_left is not None else set())
    for n in re.findall(r"\d+(?:\.\d+)?", text):
        if n not in allowed:
            return f"invented number {n}"
    if action == "urgent" and "urgent" not in text.lower():
        return "an urgent reply must say urgent"
    return ""


def template(action, cause, days_left, visitors, key=None, held=0):
    t = TEMPLATES.get(key or action, "Event: {action}.")
    held_note = f"{held} held while it was on." if held else "Nothing was held."
    what = {"ring": "ask you to come to the door", "message": "leave you a message"}.get(action, action)
    text = t.format(cause=CAUSES.get(cause, "was detected"), visitors=visitors, action=action, what=what, held_note=held_note).strip()
    text += f" Battery: {battery_text(days_left)}."
    if days_left is not None and days_left < 14:
        text += " Please charge it soon."
    return text


def make_reply(action, cause, days_left, visitors, key=None, held=0):
    """Returns (reply, source, milliseconds). `key` picks the template (defaults to the action)."""
    t0 = time.perf_counter()
    global _lm_down_until
    source = "template"
    if LM.lower() != "none" and key not in ("dnd_on", "dnd_off", "held") and time.monotonic() >= _lm_down_until:
        action_words = f"{action} (the visitor {CAUSES.get(cause, 'was detected')})"
        try:
            r = requests.post(f"{OLLAMA}/api/generate", timeout=TIMEOUT_S, json=dict(
                model=LM, prompt=PROMPT.format(action_words=action_words, visitors=visitors, battery=battery_text(days_left)),
                stream=False, options=dict(num_predict=40, temperature=0.2)))
            r.raise_for_status()
            text = r.json().get("response", "").strip().split("\n")[0].strip().strip('"')
            why = check_lm_reply(text, action, visitors, days_left)
            if not why:
                return text, f"language model {LM}", round((time.perf_counter() - t0) * 1000, 1)
            source = f"template (language model reply rejected: {why})"
        except Exception as ex:
            _lm_down_until = time.monotonic() + BACKOFF_S
            source = f"template (language model unavailable: {type(ex).__name__})"
    return template(action, cause, days_left, visitors, key, held), source, round((time.perf_counter() - t0) * 1000, 1)
