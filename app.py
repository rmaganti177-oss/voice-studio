"""
Voice Studio - a small ElevenLabs-style text-to-speech tool.

Run:
    pip install flask edge-tts
    python app.py
Then open http://localhost:5000

Voices: free Microsoft neural voices via edge-tts (includes Telugu: Mohan, Shruti,
plus Hindi, Tamil, English-India, and 100+ other languages). Needs internet.

Optional: set ELEVENLABS_API_KEY to also list/use your own ElevenLabs voices.
    Windows (cmd):   set ELEVENLABS_API_KEY=your_key
    Mac/Linux:       export ELEVENLABS_API_KEY=your_key
"""
import asyncio
import json
import os
import urllib.request

import edge_tts
from flask import Flask, Response, jsonify, request, send_from_directory

app = Flask(__name__)
EL_KEY = os.environ.get("ELEVENLABS_API_KEY", "").strip()
APP_PASSWORD = os.environ.get("APP_PASSWORD", "").strip()
_cache = {}


@app.before_request
def _gate():
    """If APP_PASSWORD is set, the whole site asks for it (any username)."""
    if not APP_PASSWORD or request.path == "/healthz":
        return None
    a = request.authorization
    if a and a.password == APP_PASSWORD:
        return None
    return Response("Password required", 401,
                    {"WWW-Authenticate": 'Basic realm="Voice Studio"'})


@app.get("/healthz")
def healthz():
    return "ok"


def run(coro):
    return asyncio.run(coro)


# ---------- voices ----------
def edge_voices():
    if "edge" not in _cache:
        out = []
        for v in run(edge_tts.list_voices()):
            short = v["ShortName"]
            out.append({
                "provider": "edge",
                "id": short,
                "name": short.split("-", 2)[2].replace("Neural", ""),
                "locale": v["Locale"],
                "gender": v["Gender"],
                "tags": v.get("VoiceTag", {}).get("VoicePersonalities", []),
            })
        _cache["edge"] = out
    return _cache["edge"]


def eleven_voices():
    if not EL_KEY:
        return []
    if "eleven" not in _cache:
        req = urllib.request.Request("https://api.elevenlabs.io/v1/voices",
                                     headers={"xi-api-key": EL_KEY})
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.load(r)
        out = []
        for v in data.get("voices", []):
            labels = v.get("labels", {}) or {}
            out.append({
                "provider": "eleven",
                "id": v["voice_id"],
                "name": v["name"],
                "locale": labels.get("language", "multi"),
                "gender": (labels.get("gender") or "").capitalize(),
                "tags": [x for x in [labels.get("accent"), labels.get("descriptive"),
                                     labels.get("use_case")] if x],
                "preview": v.get("preview_url"),
            })
        _cache["eleven"] = out
    return _cache["eleven"]


@app.get("/api/voices")
def api_voices():
    voices, errors = [], []
    try:
        voices += edge_voices()
    except Exception as e:  # network down etc.
        errors.append(f"Free voices unavailable: {e}")
    try:
        voices += eleven_voices()
    except Exception as e:
        errors.append(f"ElevenLabs voices unavailable: {e}")
    return jsonify({"voices": voices, "errors": errors, "eleven": bool(EL_KEY)})


# ---------- synthesis ----------
async def edge_synth(text, voice, rate, pitch, volume):
    comm = edge_tts.Communicate(text, voice, rate=f"{rate:+d}%",
                                pitch=f"{pitch:+d}Hz", volume=f"{volume:+d}%")
    buf = bytearray()
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            buf += chunk["data"]
    return bytes(buf)


def eleven_synth(text, voice, model, stability, similarity):
    body = json.dumps({
        "text": text,
        "model_id": model,
        "voice_settings": {"stability": stability, "similarity_boost": similarity},
    }).encode()
    req = urllib.request.Request(
        f"https://api.elevenlabs.io/v1/text-to-speech/{voice}?output_format=mp3_44100_128",
        data=body,
        headers={"xi-api-key": EL_KEY, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


@app.post("/api/tts")
def api_tts():
    d = request.get_json(force=True)
    text = (d.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Please enter some text."}), 400
    try:
        if d.get("provider") == "eleven":
            if not EL_KEY:
                return jsonify({"error": "ELEVENLABS_API_KEY is not set."}), 400
            audio = eleven_synth(text, d["voice"], d.get("model") or "eleven_multilingual_v2",
                                 float(d.get("stability", 0.5)), float(d.get("similarity", 0.75)))
        else:
            audio = run(edge_synth(text, d["voice"], int(d.get("rate", 0)),
                                   int(d.get("pitch", 0)), int(d.get("volume", 0))))
        if not audio:
            return jsonify({"error": "No audio returned. Check the voice and text language."}), 500
        return Response(audio, mimetype="audio/mpeg")
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.get("/")
def index():
    return send_from_directory(os.path.dirname(os.path.abspath(__file__)), "index.html")


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Voice Studio running at http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
