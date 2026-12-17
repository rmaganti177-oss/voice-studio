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
import base64
import io
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
import wave

import edge_tts
from flask import Flask, Response, jsonify, request, send_from_directory

app = Flask(__name__)
EL_KEY = os.environ.get("ELEVENLABS_API_KEY", "").strip()
APP_PASSWORD = os.environ.get("APP_PASSWORD", "").strip()
_kraw = ",".join(os.environ.get(n, "") for n in ("GEMINI_API_KEY", "GEMINI_API_KEYS", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3", "GEMINI_API_KEY_4", "GOOGLE_API_KEY"))
GEMINI_KEYS = []
for _k in re.split(r"[,\s;]+", _kraw):
    if _k.strip() and _k.strip() not in GEMINI_KEYS:
        GEMINI_KEYS.append(_k.strip())
GEMINI_KEY = GEMINI_KEYS[0] if GEMINI_KEYS else ""  # first key; extra keys are used automatically when one runs out
GEMINI_MODEL = os.environ.get("GEMINI_TTS_MODEL", "gemini-3.8-flash-tts")
GEMINI_FALLBACK = os.environ.get("GEMINI_TTS_FALLBACK", "gemini-3.1-flash-tts-preview")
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


def _el_get(path):
    req = urllib.request.Request("https://api.elevenlabs.io" + path, headers={"xi-api-key": EL_KEY})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def eleven_voices():
    """Every voice in the user's ElevenLabs account (premade, cloned, saved from the library)."""
    if not EL_KEY:
        return []
    if "eleven" not in _cache:
        raw, token = [], None
        try:  # v2 with paging, 100 per page
            for _ in range(50):
                path = "/v2/voices?page_size=100&include_total_count=false"
                if token:
                    path += "&next_page_token=" + urllib.parse.quote(token)
                data = _el_get(path)
                raw += data.get("voices", [])
                token = data.get("next_page_token")
                if not data.get("has_more") or not token:
                    break
        except Exception:
            raw = _el_get("/v1/voices").get("voices", [])  # legacy fallback
        out = []
        for v in raw:
            labels = v.get("labels", {}) or {}
            cat = v.get("category") or ""
            out.append({
                "provider": "eleven",
                "id": v["voice_id"],
                "name": v["name"],
                "locale": "multi",
                "gender": (labels.get("gender") or "").capitalize(),
                "tags": [x for x in [cat.capitalize() if cat else None, labels.get("language"),
                                     labels.get("accent"), labels.get("descriptive"),
                                     labels.get("use_case")] if x],
                "preview": v.get("preview_url"),
                "featured": cat in ("cloned", "professional", "generated"),
            })
        _cache["eleven"] = out
    return _cache["eleven"]


# name, descriptor, gender, featured
GEMINI_VOICES = [
    ("Charon", "Informative", "Male", True), ("Kore", "Firm", "Female", True),
    ("Puck", "Upbeat", "Male", True), ("Sulafat", "Warm", "Female", True),
    ("Algenib", "Gravelly", "Male", True), ("Leda", "Youthful", "Female", True),
    ("Fenrir", "Excitable", "Male", True), ("Achernar", "Soft", "Female", True),
    ("Sadaltager", "Knowledgeable", "Male", True),
    ("Zephyr", "Bright", "Female", False), ("Orus", "Firm", "Male", False),
    ("Aoede", "Breezy", "Female", False), ("Callirrhoe", "Easy-going", "Female", False),
    ("Autonoe", "Bright", "Female", False), ("Enceladus", "Breathy", "Male", False),
    ("Iapetus", "Clear", "Male", False), ("Umbriel", "Easy-going", "Male", False),
    ("Algieba", "Smooth", "Male", False), ("Despina", "Smooth", "Female", False),
    ("Erinome", "Clear", "Female", False), ("Rasalgethi", "Informative", "Male", False),
    ("Laomedeia", "Upbeat", "Female", False), ("Alnilam", "Firm", "Male", False),
    ("Schedar", "Even", "Male", False), ("Gacrux", "Mature", "Female", False),
    ("Pulcherrima", "Forward", "Female", False), ("Achird", "Friendly", "Male", False),
    ("Zubenelgenubi", "Casual", "Male", False), ("Vindemiatrix", "Gentle", "Female", False),
    ("Sadachbia", "Lively", "Male", False),
]


def _api(method, path, body=None):
    req = urllib.request.Request(
        "https://generativelanguage.googleapis.com/v1beta/" + path,
        data=json.dumps(body).encode() if body is not None else None, method=method,
        headers={"x-goog-api-key": GEMINI_KEY, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=170) as r:
            raw = r.read()
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Gemini API {e.code}: {e.read().decode('utf8', 'replace')[:500]}")


def custom_voices():
    """Voices the user replicated (their own voice), stored in their Google project."""
    if "custom" not in _cache:
        try:
            data = _api("GET", "voices?type=replicated")
        except Exception:
            return []
        out = []
        for v in (data.get("voices") or []):
            vid = v.get("id") or str(v.get("name", "")).split("/")[-1]
            if not str(vid).startswith("voice_"):
                continue
            out.append({"provider": "gemini", "id": vid, "locale": "multi", "gender": "",
                        "name": v.get("display_name") or v.get("displayName") or "My voice",
                        "tags": ["My voice", "Cloned"], "featured": True, "custom": True})
        _cache["custom"] = out
    return _cache["custom"]


def gemini_voices():
    return [{
        "provider": "gemini", "id": n, "name": n, "locale": "multi", "gender": g,
        "tags": (["Top pick"] if f else []) + [d, "Natural"], "featured": f,
    } for n, d, g, f in GEMINI_VOICES]


@app.get("/api/voices")
def api_voices():
    voices, errors = [], []
    if GEMINI_KEY:
        voices += custom_voices() + gemini_voices()
    try:
        voices += edge_voices()
    except Exception as e:  # network down etc.
        errors.append(f"Free voices unavailable: {e}")
    try:
        voices += eleven_voices()
    except Exception as e:
        errors.append(f"ElevenLabs voices unavailable: {e}")
    return jsonify({"voices": voices, "errors": errors, "eleven": bool(EL_KEY),
                    "gemini": bool(GEMINI_KEY)})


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


# ---------- Gemini (natural voices, lossless WAV) ----------
_gk = {"i": 0}


def _post_json(url, body):
    """Gemini call. If one key is out of quota (429), the next key is tried before giving up."""
    keys = GEMINI_KEYS or [GEMINI_KEY]
    last = None
    for step in range(len(keys)):
        k = (_gk["i"] + step) % len(keys)
        req = urllib.request.Request(
            url, data=json.dumps(body).encode(),
            headers={"x-goog-api-key": keys[k], "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=170) as r:
                _gk["i"] = k
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = RuntimeError(f"Gemini API {e.code}: {e.read().decode('utf8', 'replace')[:400]}")
            if e.code != 429:
                raise last
    raise last


def _find_audio(obj):
    """Find base64 audio anywhere in the response (works for both API shapes)."""
    found = []

    def walk(x):
        if isinstance(x, dict):
            mt = str(x.get("mimeType") or x.get("mime_type") or "")
            if isinstance(x.get("data"), str) and (x.get("type") == "audio" or mt.startswith("audio")):
                found.append((x["data"], mt))
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(obj)
    if not found:
        return None
    return base64.b64decode(found[-1][0])


def pcm_to_wav(pcm, rate=24000):
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return buf.getvalue()


def to_wav(data):
    return data if data[:4] == b"RIFF" else pcm_to_wav(data)


def merge_wavs(blobs):
    if len(blobs) == 1:
        return blobs[0]
    frames, params = [], None
    for b in blobs:
        with wave.open(io.BytesIO(b)) as w:
            params = params or w.getparams()
            frames.append(w.readframes(w.getnframes()))
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams(params)
        w.writeframes(b"".join(frames))
    return out.getvalue()


def split_text(text, limit=1200):
    parts = re.findall(r"[^.!?\u0964\n]+[.!?\u0964\n]*", text) or [text]
    chunks, cur = [], ""
    for p in parts:
        if cur and len(cur) + len(p) > limit:
            chunks.append(cur.strip())
            cur = ""
        cur += p
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


def gemini_one(text, voice, style):
    errs = []
    # 1) current Interactions API
    try:
        part = {"type": "text", "text": text}
        if style:
            part["annotations"] = [{"type": "speech_metadata", "style": style}]
        data = _post_json("https://generativelanguage.googleapis.com/v1beta/interactions", {
            "model": GEMINI_MODEL,
            "input": [{"type": "user_input", "content": [part]}],
            "response_format": {"type": "audio"},
            "generation_config": {"speech_config": [{"voice": voice}]},
        })
        audio = _find_audio(data)
        if audio:
            return to_wav(audio)
        errs.append("no audio in Interactions response")
    except Exception as e:
        errs.append(str(e))
    # 2) classic generateContent TTS endpoint
    try:
        prompt = f"Say in a {style} way: {text}" if style else text
        data = _post_json(
            f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_FALLBACK}:generateContent", {
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {
                    "responseModalities": ["AUDIO"],
                    "speechConfig": {"voiceConfig": (
                        {"voice": voice} if voice.startswith("voice_")
                        else {"prebuiltVoiceConfig": {"voiceName": voice}})},
                },
            })
        audio = _find_audio(data)
        if audio:
            return to_wav(audio)
        errs.append("no audio in generateContent response")
    except Exception as e:
        errs.append(str(e))
    raise RuntimeError(" | ".join(errs))


def gemini_synth(text, voice, style):
    return merge_wavs([gemini_one(c, voice, style) for c in split_text(text)])


@app.post("/api/replicate")
def api_replicate():
    """Create a replicated voice from the user's reference clip + spoken consent clip."""
    if not GEMINI_KEY:
        return jsonify({"error": "GEMINI_API_KEY is not set on the server."}), 400
    d = request.get_json(force=True)
    if not d.get("source") or not d.get("consent"):
        return jsonify({"error": "Both the reference and the consent recording are required."}), 400
    name = (d.get("name") or "My voice").strip()[:60] or "My voice"
    try:
        res = _api("POST", "voices", {"store": True, "voice": {
            "model": GEMINI_MODEL, "type": "replicated", "display_name": name,
            "replicated": {
                "source_audio": {"mime_type": "audio/wav", "data": d["source"]},
                "consent_audio": {"mime_type": "audio/wav", "data": d["consent"]},
            }}})
    except Exception as e:
        m = str(e)
        if "403" in m and ("Paid Quota" in m or "PERMISSION_DENIED" in m):
            m = ("Google only allows voice cloning on a paid Gemini plan (Paid Tier 1 or higher), and this key is on the free plan. "
                 "Use 'Clone with ElevenLabs' below instead, or upgrade the Gemini project's billing.")
        return jsonify({"error": m}), 500
    _cache.pop("custom", None)
    return jsonify({"id": res.get("id") or str(res.get("name", "")).split("/")[-1], "name": name})


def _multipart(fields, files):
    import uuid as _u
    bd = "----vs" + _u.uuid4().hex
    out = []
    for k, v in fields.items():
        out.append(f'--{bd}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    for k, fn, ct, data in files:
        out.append(f'--{bd}\r\nContent-Disposition: form-data; name="{k}"; filename="{fn}"\r\nContent-Type: {ct}\r\n\r\n'.encode() + data + b"\r\n")
    out.append(f"--{bd}--\r\n".encode())
    return b"".join(out), f"multipart/form-data; boundary={bd}"


@app.post("/api/eleven/clone")
def api_eleven_clone():
    """Instant voice clone in the user's own ElevenLabs account (needs a plan that includes cloning)."""
    if not EL_KEY:
        return jsonify({"error": "ELEVENLABS_API_KEY is not set on the server."}), 400
    if request.form.get("permission") != "yes":
        return jsonify({"error": "Please confirm that the person agreed to this."}), 400
    name = (request.form.get("name") or "My voice").strip()[:60] or "My voice"
    files = []
    for f in request.files.getlist("files")[:5]:
        if not (f.filename or "").lower().endswith(".mp3"):
            return jsonify({"error": "Only MP3 files are accepted."}), 400
        files.append(("files", re.sub(r"[^A-Za-z0-9._-]", "_", f.filename), "audio/mpeg", f.read()))
    if not files:
        return jsonify({"error": "Choose at least one MP3 recording."}), 400
    body, ctype = _multipart({"name": name, "remove_background_noise": "false",
                              "description": "Cloned in Voice Studio with the speaker's permission"}, files)
    req = urllib.request.Request("https://api.elevenlabs.io/v1/voices/add", data=body, method="POST",
                                 headers={"xi-api-key": EL_KEY, "Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            res = json.loads(r.read())
    except urllib.error.HTTPError as e:
        msg = e.read().decode("utf8", "replace")[:400]
        if e.code == 401:
            msg = "ElevenLabs rejected the API key (401). Replace ELEVENLABS_API_KEY on Render with a working key. " + msg
        elif e.code in (402, 403) or "can_not_use_instant_voice_cloning" in msg:
            msg = "Your ElevenLabs plan does not include instant voice cloning. " + msg
        return jsonify({"error": msg}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    _cache.pop("eleven", None)
    return jsonify({"id": res.get("voice_id"), "name": name})


@app.delete("/api/eleven/voice/<vid>")
def api_eleven_delete(vid):
    if not EL_KEY or not re.fullmatch(r"[A-Za-z0-9]{10,40}", vid):
        return jsonify({"error": "Invalid voice."}), 400
    req = urllib.request.Request("https://api.elevenlabs.io/v1/voices/" + vid, method="DELETE", headers={"xi-api-key": EL_KEY})
    try:
        urllib.request.urlopen(req, timeout=40).read()
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    _cache.pop("eleven", None)
    return jsonify({"ok": True})


@app.delete("/api/replicate/<vid>")
def api_replicate_delete(vid):
    if not GEMINI_KEY or not re.fullmatch(r"voice_[A-Za-z0-9_-]+", vid):
        return jsonify({"error": "Invalid voice."}), 400
    try:
        _api("DELETE", "voices/" + vid)
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    _cache.pop("custom", None)
    return jsonify({"ok": True})


def synth_any(d):
    """Text -> speech with any engine. Returns (audio_bytes, mimetype)."""
    text = (d.get("text") or "").strip()
    if not text:
        raise ValueError("Please enter some text.")
    prov = d.get("provider")
    if prov == "gemini":
        if not GEMINI_KEY:
            raise ValueError("GEMINI_API_KEY is not set on the server.")
        return gemini_synth(text, d["voice"], (d.get("style") or "").strip()), "audio/wav"
    if prov == "eleven":
        if not EL_KEY:
            raise ValueError("ELEVENLABS_API_KEY is not set.")
        audio = eleven_synth(text, d["voice"], d.get("model") or "eleven_v3",
                             float(d.get("stability", 0.5)), float(d.get("similarity", 0.75)))
    else:
        audio = run(edge_synth(text, d["voice"], int(d.get("rate", 0)),
                               int(d.get("pitch", 0)), int(d.get("volume", 0))))
    if not audio:
        raise RuntimeError("No audio returned. Check the voice and text language.")
    return audio, "audio/mpeg"


@app.post("/api/tts")
def api_tts():
    d = request.get_json(force=True)
    try:
        audio, mt = synth_any(d)
        if mt == "audio/wav":  # MP3 only: smaller and easier to download
            try:
                import subprocess, imageio_ffmpeg
                r = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-f", "wav", "-i", "pipe:0",
                                    "-c:a", "libmp3lame", "-b:a", "128k", "-f", "mp3", "pipe:1"],
                                   input=audio, capture_output=True, timeout=120)
                if r.returncode == 0 and r.stdout:
                    audio, mt = r.stdout, "audio/mpeg"
            except Exception:
                pass
        return Response(audio, mimetype=mt)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.get("/")
def index():
    return send_from_directory(os.path.dirname(os.path.abspath(__file__)), "index.html")


import sys  # noqa: E402
import video  # noqa: E402
import tools  # noqa: E402

video.init(app, sys.modules[__name__])
tools.init(app, sys.modules[__name__])

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Voice Studio running at http://localhost:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
