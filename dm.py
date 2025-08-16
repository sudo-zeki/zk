"""
DM Auto-Responder for Instagram/Facebook (Meta Graph API)
---------------------------------------------------------

What this is
============
A production-ready Flask server that:
- Verifies a Meta Webhook (GET /webhook)
- Receives incoming DMs from Instagram Messaging or Facebook Messenger (POST /webhook)
- Auto-replies instantly using keyword rules + an optional AI fallback
- Logs conversations to SQLite (data/messages.db)
- Exposes a simple health endpoint (GET /health)

Quick Start
===========
1) Create a Meta app and connect a Facebook Page + (optionally) an Instagram Business account.
   - In the Meta App Dashboard: add "Messenger" and/or "Instagram Graph API".
   - Generate a Page Access Token with required permissions: pages_messaging, pages_manage_metadata,
     pages_manage_engagement, instagram_manage_messages, instagram_basic.

2) Set your environment variables (create a .env file in the project root):
   PAGE_ID="1234567890"                 # Your Facebook Page ID (also used for IG messaging via FB Page)
   PAGE_ACCESS_TOKEN="EAAB..."          # Long-lived token
   VERIFY_TOKEN="super-secret-string"   # Any string you choose for webhook verification
   OPENAI_API_KEY="sk-..."              # Optional: only if you enable AI fallback
   PORT=5000
   ALLOW_AI_FALLBACK=false              # set to true to enable AI replies when no keyword matches

3) Expose your server to the internet (for development use one of):
   - ngrok:   ngrok http 5000
   - Cloudflared: cloudflared tunnel --url http://localhost:5000

4) In Meta App > Webhooks:
   - Subscribe to "messages" for your Page.
   - Set the callback URL to: https://<your-public-url>/webhook
   - Set the Verify Token to the same VERIFY_TOKEN you put in .env

5) Install & run:
   - Python 3.10+
   - pip install -r requirements.txt (see bottom of file for a copy)
   - python app.py

6) Test:
   - DM your page (from a non-admin account ideally). You should see auto-replies and logs in SQLite.

Safety + Notes
==============
- Keep your PAGE_ACCESS_TOKEN secret.
- Use a long-lived page token in production and rotate regularly.
- For WhatsApp, use the WhatsApp Business API/Cloud API (different endpoints/permissions) — not included here.

"""

from __future__ import annotations
import os
import json
import logging
import sqlite3
from typing import Dict, Any, List, Optional

from flask import Flask, request, jsonify
from dotenv import load_dotenv
import requests

# Optional AI fallback (OpenAI). If you don't want it, set ALLOW_AI_FALLBACK=false
try:
    import openai  # type: ignore
except Exception:
    openai = None  # will handle gracefully

# -----------------
# Setup & Config
# -----------------
load_dotenv()

PAGE_ID = os.getenv("PAGE_ID", "")
PAGE_ACCESS_TOKEN = os.getenv("PAGE_ACCESS_TOKEN", "")
VERIFY_TOKEN = os.getenv("VERIFY_TOKEN", "")
ALLOW_AI_FALLBACK = os.getenv("ALLOW_AI_FALLBACK", "false").lower() == "true"
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
PORT = int(os.getenv("PORT", "5000"))
GRAPH_API_VERSION = os.getenv("GRAPH_API_VERSION", "v20.0")

if OPENAI_API_KEY and openai:
    try:
        openai.api_key = OPENAI_API_KEY
    except Exception:
        pass

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("dm-bot")

app = Flask(__name__)

# ---------------
# DB (SQLite)
# ---------------
DB_PATH = os.path.join("data", "messages.db")
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    sender_id TEXT,
    platform TEXT,
    text TEXT,
    timestamp_ms INTEGER,
    direction TEXT CHECK(direction IN ('in','out')),
    conversation_id TEXT,
    raw JSON
);
"""

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.row_factory = sqlite3.Row
    return conn

with get_db() as conn:
    conn.executescript(SCHEMA_SQL)

# ---------------
# Keyword Rules
# ---------------
# Simple, editable keyword -> reply mappings. You can extend to use regexes or a DSL.
RULES: List[Dict[str, Any]] = [
    {
        "keywords": ["price", "pricing", "cost", "how much"],
        "reply": "Our prices start at 2,999 ETB. Want me to send you today’s best offer and a quick booking link?",
    },
    {
        "keywords": ["location", "where are you", "address", "map"],
        "reply": "We’re at Bole, Addis Ababa (behind Edna Mall). Open 9am–7pm daily. Need directions?",
    },
    {
        "keywords": ["hours", "time", "open", "close"],
        "reply": "We’re open Mon–Sat 9:00–19:00 and Sun 11:00–17:00.",
    },
    {
        "keywords": ["delivery", "shipping", "deliver"],
        "reply": "Yes, we deliver in Addis (same-day) and nationwide (1–3 days). Would you like to place an order?",
    },
    {
        "keywords": ["hello", "hi", "selam", "hey"],
        "reply": "Hey! Thanks for reaching out 👋 How can we help today — pricing, location, or bookings?",
    },
]

DEFAULT_REPLY = (
    "Thanks for your message! A human will follow up shortly. "
    "Meanwhile, you can ask about pricing, location, hours, or delivery."
)

# ------------------------------
# Helpers: Matching & Messaging
# ------------------------------

def match_rule(text: str) -> Optional[str]:
    t = (text or "").lower().strip()
    if not t:
        return None
    for rule in RULES:
        for kw in rule["keywords"]:
            if kw in t:
                return rule["reply"]
    return None


def send_message(psid: str, text: str) -> Dict[str, Any]:
    """Send a text message to a user (PSID) via Graph API.
    Works for both Facebook Messenger and Instagram (via the Page).
    """
    url = f"https://graph.facebook.com/{GRAPH_API_VERSION}/me/messages"
    params = {"access_token": PAGE_ACCESS_TOKEN}
    payload = {
        "recipient": {"id": psid},
        "message": {"text": text},
        # For IG, you may include "messaging_type": "RESPONSE" (optional now)
    }
    r = requests.post(url, params=params, json=payload, timeout=15)
    try:
        data = r.json()
    except Exception:
        data = {"error": f"non-json response: {r.text}"}
    if r.status_code >= 400:
        logger.error("Send message failed: %s", data)
    return data


def ai_fallback(text: str) -> str:
    """Optional AI fallback using OpenAI. Keep responses short & safe.
    Requires OPENAI_API_KEY and ALLOW_AI_FALLBACK=true.
    """
    if not (ALLOW_AI_FALLBACK and openai and OPENAI_API_KEY):
        return DEFAULT_REPLY

    prompt = (
        "You are a helpful, concise DM assistant for a small Ethiopian business. "
        "Answer the user's question in under 45 words, be friendly, and suggest a next step. "
        "If pricing or location is asked, answer directly if obvious; otherwise ask a clarifying question."
    )

    try:
        # Compatible with OpenAI Chat Completions API
        completion = openai.ChatCompletion.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": text},
            ],
            temperature=0.4,
            max_tokens=120,
        )
        return completion["choices"][0]["message"]["content"].strip()
    except Exception as e:
        logger.error("AI fallback error: %s", e)
        return DEFAULT_REPLY


# --------------------
# Webhook Endpoints
# --------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/webhook")
def verify_webhook():
    """Meta Webhook verification.
    Meta calls your webhook with hub.mode, hub.verify_token, and hub.challenge.
    You must echo hub.challenge if the verify token matches.
    """
    mode = request.args.get("hub.mode")
    token = request.args.get("hub.verify_token")
    challenge = request.args.get("hub.challenge")

    if mode == "subscribe" and token == VERIFY_TOKEN:
        logger.info("Webhook verified")
        return challenge, 200
    logger.warning("Webhook verification failed: mode=%s token_ok=%s", mode, token == VERIFY_TOKEN)
    return "forbidden", 403


@app.post("/webhook")
def receive_webhook():
    payload = request.get_json(force=True, silent=True) or {}
    logger.info("Incoming webhook: %s", json.dumps(payload)[:1000])

    # Meta sends an 'object' field (usually 'page') and an 'entry' list
    if payload.get("object") != "page":
        return jsonify(success=True)

    entries: List[Dict[str, Any]] = payload.get("entry", [])
    for entry in entries:
        for messaging_event in entry.get("messaging", []):
            handle_messaging_event(messaging_event)

        # Instagram-specific array (if using Instagram Messaging subscriptions)
        for ig_event in entry.get("standby", []):
            # Not commonly used in basic setups; included for completeness
            logger.debug("IG standby event: %s", ig_event)

    return jsonify(success=True)


def handle_messaging_event(event: Dict[str, Any]):
    sender = (event.get("sender") or {}).get("id")
    recipient = (event.get("recipient") or {}).get("id")
    timestamp_ms = event.get("timestamp")
    message = event.get("message") or {}
    text = message.get("text", "")
    is_echo = message.get("is_echo", False)

    # Save inbound
    save_message(
        sender_id=sender,
        platform="meta",
        text=text,
        ts=timestamp_ms,
        direction="in" if not is_echo else "out",
        conversation_id=str(recipient or ""),
        raw=event,
    )

    if is_echo or not sender:
        return  # don't reply to echoes or invalid events

    # 1) Try rule-based reply
    reply = match_rule(text)

    # 2) If no rule matched, use AI fallback (optional)
    if not reply:
        reply = ai_fallback(text)

    # 3) Send reply
    resp = send_message(sender, reply)

    # 4) Log outbound
    save_message(
        sender_id=sender,
        platform="meta",
        text=reply,
        ts=timestamp_ms,
        direction="out",
        conversation_id=str(recipient or ""),
        raw=resp,
    )


def save_message(sender_id: str, platform: str, text: str, ts: Optional[int], direction: str, conversation_id: str, raw: Any):
    try:
        with get_db() as conn:
            conn.execute(
                "INSERT INTO messages (sender_id, platform, text, timestamp_ms, direction, conversation_id, raw)\n                 VALUES (?, ?, ?, ?, ?, ?, ?)",
                (sender_id, platform, text, ts or 0, direction, conversation_id, json.dumps(raw)),
            )
    except Exception as e:
        logger.error("DB insert error: %s", e)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=True)


# -------------------------
# requirements.txt (copy)
# -------------------------
# Flask==3.0.3
# python-dotenv==1.0.1
# requests==2.32.3
# openai==0.28.0    # Optional; only if you enable AI fallback
"""
