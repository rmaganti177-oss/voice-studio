"""Extra studio tools for Voice Studio: Audiobooks, Speech to Text, Dubbing,
Voice Isolator, Sound Effects, Music, Voice Changer.

Everything runs as a background job (one at a time; the free server is small).
Routes: POST /api/tools/<kind> (multipart: params JSON + optional file),
GET /api/tools/job/<id>, GET /api/tools/job/<id>/file/<n>, DELETE /api/tools/job/<id>
"""
import base64
import io
import json
import math
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.request
import uuid
import wave

import numpy as np
from flask import Response, jsonify, request, send_file

import video as V

A = None
SR = 24000
WORK = os.path.join(V.WORK, "tools")
JOBS = {}
LOCK = threading.Lock()
LANGS = ["Telugu", "English", "Hindi", "Tamil", "Kannada", "Malayalam", "Bengali", "Marathi", "Gujarati",
         "Urdu", "Japanese", "French", "German", "Spanish"]


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------- helpers
def ff():
    return V.ffmpeg_exe()


def run_ff(args):
    r = subprocess.run([ff(), "-hide_banner", "-y"] + args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + r.stderr[-500:])


def has_filter(name):
    try:
        out = subprocess.run([ff(), "-hide_banner", "-filters"], capture_output=True, text=True).stdout
        return bool(re.search(r"\s" + name + r"\s", out))
    except Exception:
        return False


def probe(path):
    r = subprocess.run([ff(), "-hide_banner", "-i", path], capture_output=True, text=True).stderr
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", r)
    dur = int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3]) if m else 0.0
    vid = bool(re.search(r"Stream #\S+: Video: (?!.*attached pic)", r))
    return dur, vid


def write_wav(path, x, sr=SR):
    x = np.clip(x, -1, 1)
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((x * 32767).astype("<i2").tobytes())


def decode_f32(path, sr=SR, af=None):
    cmd = [ff(), "-hide_banner", "-v", "error", "-i", path]
    if af:
        cmd += ["-af", af]
    cmd += ["-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("decode failed: " + r.stderr.decode("utf8", "replace")[-300:])
    return np.frombuffer(r.stdout, dtype="<f4").copy()


def to_mp3(wav, mp3):
    run_ff(["-i", wav, "-c:a", "libmp3lame", "-b:a", "128k", mp3])


def add_out(job, name, label, mime):
    job["outputs"].append({"name": name, "label": label, "mime": mime,
                           "path": os.path.join(job["dir"], name)})


def setp(job, p, msg=None):
    job["progress"] = max(0.0, min(1.0, p))
    if msg:
        job["message"] = msg
    if job.get("cancel"):
        raise Cancelled()


TEXT_FALLBACKS = [m.strip() for m in os.environ.get(
    "GEMINI_TEXT_FALLBACKS", "gemini-3.1-flash,gemini-3.1-flash-lite,gemini-2.5-flash").split(",") if m.strip()]
_good_model = [None]
_found = {"t": 0, "list": []}


def discover_models():
    """Ask Google which text models this key can use right now (names change often)."""
    if time.time() - _found["t"] < 1800 and _found["list"]:
        return _found["list"]
    try:
        d = V._req("GET", V.API + "models?pageSize=200", timeout=30)
        names = []
        for m in d.get("models", []):
            n = m.get("name", "").split("/")[-1]
            if "generateContent" not in m.get("supportedGenerationMethods", []):
                continue
            if not n.startswith("gemini-") or any(x in n for x in (
                    "tts", "image", "live", "audio", "embed", "video", "robotics", "computer", "thinking", "customtools", "deep-research", "nano", "banana", "omni")):
                continue
            if "flash" not in n:
                continue
            names.append(n)

        def key(n):
            ver = [int(x) for x in re.findall(r"\d+", n.split("flash")[0])[:2]] or [0]
            ver += [0] * (2 - len(ver))
            # newest first; plain flash before flash-lite; stable before preview/exp
            return (-ver[0], -ver[1], "lite" in n, any(x in n for x in ("preview", "exp")), n)
        names.sort(key=key)
        if names:
            _found.update(t=time.time(), list=names)
    except Exception:
        pass
    return _found["list"]
BUSY = ("API 503", "API 500", "API 502", "API 504", "API 429", "timed out", "Connection reset", "Remote end closed")


def gem_text(parts, json_mode=True, timeout=170, fast=False):
    """One Gemini text call with retries and model fallbacks (Gemini often answers 503 'high demand')."""
    body = {"contents": [{"parts": parts}], "generationConfig": {"temperature": 0.2}}
    if json_mode:
        body["generationConfig"]["responseMimeType"] = "application/json"
    if fast:  # reading printed text needs no reasoning: skip "thinking" for speed
        body["generationConfig"]["temperature"] = 0
        body["generationConfig"]["thinkingConfig"] = {"thinkingBudget": 0}
    models = [_good_model[0]] if _good_model[0] else []
    models += [m for m in discover_models()[:4] + [V.TEXT_MODEL] + TEXT_FALLBACKS if m not in models]
    last = None
    for rnd in range(4):
        for m in models:
            try:
                d = V._req("POST", f"{V.API}models/{m}:generateContent", body, timeout=timeout)
                t = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])
                if not t.strip():
                    last = RuntimeError("Gemini returned no text")
                    continue
                _good_model[0] = m
                V.TEXT_MODEL = m
                return re.sub(r"^```(?:json)?|```$", "", t.strip(), flags=re.M).strip()
            except (KeyError, IndexError, TypeError) as e:
                last = RuntimeError("Gemini returned an unexpected answer")
            except Exception as e:
                s = str(e)
                last = e
                if fast and "thinking" in s.lower() and "thinkingConfig" in body["generationConfig"]:
                    body["generationConfig"].pop("thinkingConfig", None)  # this model does not accept it
                    continue
                if "API 401" in s or "API 403" in s or "limit: 0" in s:
                    raise
                if "API 404" in s or "API 400" in s and "model" in s.lower():
                    continue  # model name not available: try the next one
                if not any(c in s for c in BUSY):
                    raise
        time.sleep(5 * (rnd + 1))
    raise RuntimeError("Gemini is very busy right now, please try again in a minute. (" + str(last)[:200] + ")")


def need_gemini():
    if not A.GEMINI_KEY:
        raise RuntimeError("This tool needs GEMINI_API_KEY on the server.")


def tsec(v):
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if re.fullmatch(r"[\d.]+", s):
        return float(s)
    p = [float(x) for x in re.findall(r"[\d.]+", s)]
    out = 0.0
    for x in p:
        out = out * 60 + x
    return out


def srt_t(t):
    t = max(0, t)
    return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{int(t % 60):02d},{int(t * 1000 % 1000):03d}"


def make_srt(segs, key="text"):
    out = []
    for i, s in enumerate(segs, 1):
        out.append(f"{i}\n{srt_t(s['start'])} --> {srt_t(max(s['end'], s['start'] + 0.3))}\n{s.get(key, '')}\n")
    return "\n".join(out)


# ---------------------------------------------------------------- speech to text
def transcribe(job, src, lo=0.0, hi=0.5, lang="auto", song=False):
    """Audio/video file -> [{start,end,text}] via Gemini."""
    need_gemini()
    d = job["dir"]
    for f in os.listdir(d):
        if f.startswith("chunk"):
            os.remove(os.path.join(d, f))
    setp(job, lo, "Preparing audio")
    run_ff(["-i", src, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame", "-b:a", "32k",
            "-f", "segment", "-segment_time", "540", "-reset_timestamps", "1", os.path.join(d, "chunk%03d.mp3")])
    chunks = sorted(f for f in os.listdir(d) if f.startswith("chunk"))
    if not chunks:
        raise RuntimeError("No audio found in that file.")
    segs = []
    langtxt = "" if lang in ("", "auto") else f" The speech is in {lang}."
    for i, name in enumerate(chunks):
        setp(job, lo + (hi - lo) * i / len(chunks), f"Transcribing part {i + 1}/{len(chunks)}")
        data = base64.b64encode(open(os.path.join(d, name), "rb").read()).decode()
        prompt = (
            "Transcribe this audio exactly as spoken, in the original language and its own script "
            "(for example Telugu in Telugu script). Do not translate, summarise or add anything." + langtxt +
            " Return ONLY a JSON array of segments, each {\"start\": seconds, \"end\": seconds, \"text\": \"...\"}. "
            "Each segment is one sentence or phrase of at most about 12 seconds. Times are seconds from the "
            "start of this audio (numbers). Skip music and silence. If there is no speech return [].")
        if song:
            prompt = (
                "This is a SONG with music. Listen to the sung words and write the lyrics exactly as sung, in the original "
                "language and its own script (for example Telugu in Telugu script). Do not translate. Do not describe the music." + langtxt +
                " Return ONLY a JSON array, one item per sung line of the song: {\"start\": seconds, \"end\": seconds, \"text\": \"...\"}. "
                "start = when the line begins being sung, end = when it ends (numbers, seconds from the start of this audio). "
                "Keep repeated lines and chorus repeats as separate items. If nothing is sung return [].")
        raw = None
        for attempt in range(2):
            try:
                raw = gem_text([{"inline_data": {"mime_type": "audio/mpeg", "data": data}}, {"text": prompt}])
                break
            except Exception as e:
                if V._fatal(e) or attempt:
                    raise
                time.sleep(3)
        try:
            arr = json.loads(raw)
            if isinstance(arr, dict):
                arr = arr.get("segments") or arr.get("transcript") or []
        except Exception:
            arr = [{"start": 0, "end": 10, "text": raw}]
        off = i * 540.0
        for s in arr:
            if not isinstance(s, dict) or not str(s.get("text", "")).strip():
                continue
            a = tsec(s.get("start", 0)) + off
            b = tsec(s.get("end", a + 3 - off)) + off
            segs.append({"start": a, "end": max(b, a + 0.4), "text": str(s["text"]).strip()})
    segs.sort(key=lambda s: s["start"])
    for i in range(len(segs) - 1):  # no overlaps
        segs[i]["end"] = min(segs[i]["end"], segs[i + 1]["start"]) if segs[i + 1]["start"] > segs[i]["start"] else segs[i]["end"]
        if segs[i]["end"] <= segs[i]["start"]:
            segs[i]["end"] = segs[i]["start"] + 0.4
    return segs


def translate(job, segs, target, lo, hi):
    need_gemini()
    out = []
    step = 30
    for i in range(0, len(segs), step):
        part = segs[i:i + step]
        setp(job, lo + (hi - lo) * i / max(1, len(segs)), f"Translating to {target}")
        prompt = (f"Translate each line into natural, spoken {target} (use the {target} script). Keep the meaning and "
                  "tone; keep it about the same length so it can be spoken in the same time. Return ONLY a JSON array "
                  f"of exactly {len(part)} strings in the same order.\n" + json.dumps([s["text"] for s in part], ensure_ascii=False))
        res = None
        for attempt in range(2):
            try:
                res = json.loads(gem_text([{"text": prompt}]))
                if isinstance(res, list) and len(res) == len(part):
                    break
                res = None
            except Exception as e:
                if V._fatal(e):
                    raise
            time.sleep(2)
        if not res:
            raise RuntimeError("Translation failed. Please try again.")
        out += [str(x) for x in res]
    return out


def run_stt(job, p, src):
    segs = transcribe(job, src, 0.0, 0.8, p.get("language", "auto"))
    if not segs:
        raise RuntimeError("No speech was found in that file.")
    d = job["dir"]
    text = "\n".join(s["text"] for s in segs)
    open(os.path.join(d, "transcript.txt"), "w", encoding="utf8").write(text)
    open(os.path.join(d, "subtitles.srt"), "w", encoding="utf8").write(make_srt(segs))
    add_out(job, "transcript.txt", "Transcript (.txt)", "text/plain")
    add_out(job, "subtitles.srt", "Subtitles (.srt)", "text/plain")
    job["text"] = text
    tgt = p.get("translate_to", "none")
    if tgt and tgt != "none":
        tr = translate(job, segs, tgt, 0.8, 0.98)
        for s, t in zip(segs, tr):
            s["tr"] = t
        open(os.path.join(d, "translation.txt"), "w", encoding="utf8").write("\n".join(tr))
        open(os.path.join(d, f"subtitles_{tgt}.srt"), "w", encoding="utf8").write(make_srt(segs, "tr"))
        add_out(job, "translation.txt", f"{tgt} translation (.txt)", "text/plain")
        add_out(job, f"subtitles_{tgt}.srt", f"{tgt} subtitles (.srt)", "text/plain")
        job["text"] += f"\n\n--- {tgt} ---\n" + "\n".join(tr)
    setp(job, 1, "Done")


# ---------------------------------------------------------------- audiobook
EDGE_BY_SCRIPT = [  # (first, last code point, edge voice)
    (0x0C00, 0x0C7F, "te-IN-ShrutiNeural"), (0x0900, 0x097F, "hi-IN-SwaraNeural"),
    (0x0B80, 0x0BFF, "ta-IN-PallaviNeural"), (0x0C80, 0x0CFF, "kn-IN-SapnaNeural"),
    (0x0D00, 0x0D7F, "ml-IN-SobhanaNeural"), (0x0980, 0x09FF, "bn-IN-TanishaaNeural"),
    (0x0A80, 0x0AFF, "gu-IN-DhwaniNeural"), (0x0600, 0x06FF, "ur-IN-GulNeural"),
    (0x3040, 0x30FF, "ja-JP-NanamiNeural"),
]
_fb = {"used": False, "gem_dead_until": 0.0}


def edge_voice_for(text):
    counts = {}
    for ch in text:
        c = ord(ch)
        for a, b, v in EDGE_BY_SCRIPT:
            if a <= c <= b:
                counts[v] = counts.get(v, 0) + 1
    if counts:
        return max(counts, key=counts.get)
    return "en-US-JennyNeural"


def tts_bytes(voice, text):
    """Speak text. If the chosen cloud voice is out of quota / unavailable, use a free Edge voice for the same language."""
    prov = voice.get("provider")
    if prov in ("gemini", "eleven") and not (prov == "gemini" and time.time() < _fb["gem_dead_until"]):
        try:
            return A.synth_any(dict(voice, text=text))
        except Exception as e:
            s = str(e)
            if not any(k in s for k in ("429", "quota", "Quota", "401", "403", "limit", "RESOURCE_EXHAUSTED", "unusable", "not set", "404")):
                raise
            if prov == "gemini" and "429" in s:
                _fb["gem_dead_until"] = time.time() + 1800
    elif prov not in ("gemini", "eleven"):
        return A.synth_any(dict(voice, text=text))
    _fb["used"] = True
    return A.synth_any({"provider": "edge", "voice": edge_voice_for(text), "text": text})


def run_audiobook(job, p, src):
    text = (p.get("text") or "").strip()
    if not text:
        raise RuntimeError("Paste some text first.")
    if len(text) > 80000:
        raise RuntimeError("That is too long for one go (limit 80,000 characters). Split it into chapters.")
    voice = p.get("voice") or {}
    d = job["dir"]
    chunks = A.split_text(text, 1500)
    files = []
    for i, ch in enumerate(chunks):
        setp(job, 0.02 + 0.93 * i / len(chunks), f"Reading part {i + 1} of {len(chunks)}")
        audio = None
        for attempt in range(3):
            try:
                audio, mt = tts_bytes(voice, ch)
                break
            except Exception as e:
                if attempt == 2 or "400" in str(e)[:8]:
                    raise
                time.sleep(4)
        raw = os.path.join(d, f"r{i}." + ("wav" if "wav" in mt else "mp3"))
        open(raw, "wb").write(audio)
        out = os.path.join(d, f"p{i:04d}.mp3")
        run_ff(["-i", raw, "-ac", "1", "-ar", "24000", "-af", "apad=pad_dur=0.4", "-c:a", "libmp3lame", "-b:a", "96k", out])
        os.remove(raw)
        files.append(out)
    setp(job, 0.96, "Joining audio")
    lst = os.path.join(d, "list.txt")
    open(lst, "w").write("".join(f"file '{f}'\n" for f in files))
    run_ff(["-f", "concat", "-safe", "0", "-i", lst, "-c", "copy", os.path.join(d, "audiobook.mp3")])
    for f in files:
        os.remove(f)
    add_out(job, "audiobook.mp3", "Audiobook (.mp3)", "audio/mpeg")
    setp(job, 1, "Done")


# ---------------------------------------------------------------- dubbing / re-voice
def place_segments(job, segs, texts, voice, total, lo, hi):
    d = job["dir"]
    track = np.zeros(int(total * SR) + SR * 4, dtype=np.float32)
    n = len(segs)
    for i, (s, t) in enumerate(zip(segs, texts)):
        setp(job, lo + (hi - lo) * i / max(1, n), f"Speaking line {i + 1} of {n}")
        audio = None
        for attempt in range(3):
            try:
                audio, mt = tts_bytes(voice, t)
                break
            except Exception as e:
                if attempt == 2:
                    raise
                time.sleep(4)
        raw = os.path.join(d, "seg." + ("wav" if "wav" in mt else "mp3"))
        open(raw, "wb").write(audio)
        x = decode_f32(raw)
        nxt = segs[i + 1]["start"] if i + 1 < n else s["end"] + 3.0
        avail = max(0.8, nxt - s["start"] - 0.1)
        dur = len(x) / SR
        if dur > avail:
            tempo = min(dur / avail, 1.8)
            chain, tt = [], tempo
            while tt > 2.0:
                chain.append("atempo=2.0")
                tt /= 2.0
            chain.append(f"atempo={tt:.4f}")
            x = decode_f32(raw, af=",".join(chain))
        a = int(s["start"] * SR)
        if a + len(x) > len(track):
            track = np.pad(track, (0, a + len(x) - len(track) + SR))
        track[a:a + len(x)] += x
    pk = float(np.max(np.abs(track))) or 1.0
    if pk > 0.95:
        track *= 0.95 / pk
    return track


def run_dub(job, p, src, revoice=False):
    voice = p.get("voice") or {}
    if not voice.get("provider"):
        raise RuntimeError("Pick a voice first.")
    d = job["dir"]
    total, is_video = probe(src)
    if total > 40 * 60:
        raise RuntimeError("Please use a file shorter than 40 minutes.")
    segs = transcribe(job, src, 0.0, 0.25, p.get("source_language", "auto"))
    if not segs:
        raise RuntimeError("No speech was found in that file.")
    if revoice:
        texts = [s["text"] for s in segs]
    else:
        target = p.get("target", "Telugu")
        texts = translate(job, segs, target, 0.25, 0.4)
        open(os.path.join(d, "dubbed_text.txt"), "w", encoding="utf8").write("\n".join(texts))
        add_out(job, "dubbed_text.txt", f"{target} script (.txt)", "text/plain")
        for s, t in zip(segs, texts):
            s["tr"] = t
        open(os.path.join(d, "dubbed.srt"), "w", encoding="utf8").write(make_srt(segs, "tr"))
        add_out(job, "dubbed.srt", f"{target} subtitles (.srt)", "text/plain")
        job["text"] = "\n".join(texts)
    track = place_segments(job, segs, texts, voice, total or segs[-1]["end"], 0.4, 0.9)
    wav = os.path.join(d, "dub.wav")
    write_wav(wav, track)
    setp(job, 0.93, "Mixing")
    keep = bool(p.get("keep_original"))
    name = "revoiced" if revoice else "dubbed"
    if is_video:
        out = os.path.join(d, name + ".mp4")
        if keep:
            run_ff(["-i", src, "-i", wav, "-filter_complex",
                    "[0:a]volume=0.15[o];[1:a]volume=1.0[v];[o][v]amix=inputs=2:duration=first:normalize=0[a]",
                    "-map", "0:v:0", "-map", "[a]", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", out])
        else:
            run_ff(["-i", src, "-i", wav, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy",
                    "-c:a", "aac", "-b:a", "160k", "-shortest", out])
        add_out(job, name + ".mp4", "Video (.mp4)", "video/mp4")
    mp3 = os.path.join(d, name + ".mp3")
    to_mp3(wav, mp3)
    add_out(job, name + ".mp3", "Audio only (.mp3)", "audio/mpeg")
    setp(job, 1, "Done")


# ---------------------------------------------------------------- voice isolator / changer (ffmpeg)
RNN_URLS = [
    "https://raw.githubusercontent.com/GregorR/rnnoise-models/master/beguiling-drafter-2018-08-30/bd.rnnn",
    "https://raw.githubusercontent.com/GregorR/rnnoise-models/master/somnolent-hogwash-2018-09-01/sh.rnnn",
]


def rnn_model():
    path = os.path.join(V.WORK, "rnn.rnnn")
    if os.path.exists(path) and os.path.getsize(path) > 10000:
        return path
    if not has_filter("arnndn"):
        return None
    for u in RNN_URLS:
        try:
            with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "VoiceStudio"}), timeout=40) as r:
                b = r.read()
            if len(b) > 10000:
                open(path, "wb").write(b)
                return path
        except Exception:
            continue
    return None


def audio_and_video_out(job, src, af, base, label):
    d = job["dir"]
    _, is_video = probe(src)
    wav = os.path.join(d, base + ".wav")
    run_ff(["-i", src, "-vn", "-af", af, "-ar", "44100", wav])
    mp3 = os.path.join(d, base + ".mp3")
    to_mp3(wav, mp3)
    os.remove(wav)
    add_out(job, base + ".mp3", label + " (.mp3)", "audio/mpeg")
    if is_video:
        out = os.path.join(d, base + ".mp4")
        run_ff(["-i", src, "-i", mp3, "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-shortest", out])
        add_out(job, base + ".mp4", label + " video (.mp4)", "video/mp4")


def run_isolate(job, p, src):
    mode = p.get("mode", "clean")
    setp(job, 0.1, "Cleaning audio")
    notes = []
    if mode == "voice":
        chain = ["pan=mono|c0=0.5*c0+0.5*c1", "highpass=f=90", "lowpass=f=8000"]
    else:
        chain = ["highpass=f=70"]
    model = rnn_model()
    if model:
        chain.append(f"arnndn=m={model}")
        notes.append("AI noise removal (RNNoise)")
    elif has_filter("afftdn"):
        chain.append("afftdn=nr=24:nf=-35:tn=1")
        notes.append("spectral noise reduction")
    if has_filter("afftdn") and mode == "voice":
        chain.append("afftdn=nr=12:nf=-40")
    chain += ["speechnorm=e=6:r=0.0001:l=1" if has_filter("speechnorm") else "volume=1.5", "alimiter=limit=0.95"]
    audio_and_video_out(job, src, ",".join(chain), "clean_voice", "Cleaned voice")
    job["message"] = "Done: " + ", ".join(notes or ["basic filtering"])
    job["progress"] = 1


CHANGER_FX = {
    "deep": lambda: "asetrate=44100*0.78,aresample=44100,atempo=1/0.78",
    "high": lambda: "asetrate=44100*1.32,aresample=44100,atempo=1/1.32",
    "child": lambda: "asetrate=44100*1.45,aresample=44100,atempo=1/1.45",
    "monster": lambda: "asetrate=44100*0.62,aresample=44100,atempo=1/0.62,aecho=0.8:0.8:60:0.5",
    "robot": lambda: "afftfilt=real='hypot(re,im)*sin(0)':imag='hypot(re,im)*cos(0)':win_size=512:overlap=0.75",
    "telephone": lambda: "highpass=f=350,lowpass=f=3200,volume=1.6",
    "cave": lambda: "aecho=0.8:0.88:420|700:0.45|0.3",
    "radio": lambda: "highpass=f=250,lowpass=f=5000,acompressor=threshold=0.05:ratio=8,volume=1.4",
}


def run_changer(job, p, src):
    fx = p.get("effect", "deep")
    if fx == "revoice":
        return run_dub(job, p, src, revoice=True)
    if fx not in CHANGER_FX:
        raise RuntimeError("Unknown effect.")
    setp(job, 0.15, "Changing voice")
    audio_and_video_out(job, src, CHANGER_FX[fx](), "voice_" + fx, "Changed voice")
    setp(job, 1, "Done")


# ---------------------------------------------------------------- sound effects (synthesised)
def fftf(x, lo=None, hi=None, sr=SR):
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(len(x), 1 / sr)
    m = np.ones_like(f)
    if lo:
        m *= 1 / (1 + (lo / np.maximum(f, 1e-3)) ** 4)
    if hi:
        m *= 1 / (1 + (f / hi) ** 4)
    return np.fft.irfft(X * m, len(x))


def smooth_rand(n, rate, rnd):
    k = max(2, int(n / SR * rate) + 2)
    pts = rnd.random(k)
    return np.interp(np.linspace(0, k - 1, n), np.arange(k), pts)


def burst(n, dec, rnd, lo=None, hi=None):
    t = np.arange(n) / SR
    return fftf(rnd.standard_normal(n), lo, hi) * np.exp(-t * dec) if n > 8 else np.zeros(n)


def put(track, sig, at, gain=1.0):
    a = int(at * SR)
    if a >= len(track):
        return
    e = min(len(track), a + len(sig))
    track[a:e] += sig[:e - a] * gain


def sfx_rain(n, rnd):
    x = fftf(rnd.standard_normal(n), 900, 9000) * (0.7 + 0.3 * smooth_rand(n, 0.7, rnd))
    d = np.zeros(n)
    for _ in range(int(n / SR * 90)):
        put(d, burst(int(0.012 * SR), 400, rnd, 2500, 10000), rnd.random() * n / SR, rnd.uniform(0.2, 0.6))
    return x * 0.8 + d * 0.5


def sfx_wind(n, rnd):
    env = 0.3 + 0.7 * smooth_rand(n, 0.35, rnd) ** 1.5
    return fftf(rnd.standard_normal(n), 150, 1300) * env * 2.2


def sfx_waves(n, rnd):
    t = np.arange(n) / SR
    env = (0.5 + 0.5 * np.sin(2 * np.pi * t / rnd.uniform(6, 8) - 1.2)) ** 2
    return fftf(rnd.standard_normal(n), 60, 2200) * (0.15 + env) * 2.4


def sfx_thunder(n, rnd):
    t = np.arange(n) / SR
    env = (1 - np.exp(-t * 30)) * np.exp(-t * 0.9) * (0.6 + 0.4 * smooth_rand(n, 4, rnd))
    return fftf(rnd.standard_normal(n), 25, 260) * env * 14


def sfx_explosion(n, rnd):
    t = np.arange(n) / SR
    body = fftf(rnd.standard_normal(n), 30, 700) * np.exp(-t * 2.4) * 10
    crack = fftf(rnd.standard_normal(n), 300, 6000) * np.exp(-t * 18) * 2
    return body + crack


def sfx_fire(n, rnd):
    x = fftf(rnd.standard_normal(n), 60, 500) * 1.2
    for _ in range(int(n / SR * 22)):
        put(x, burst(int(rnd.uniform(0.01, 0.04) * SR), rnd.uniform(60, 200), rnd, 800, 7000) * 6,
            rnd.random() * n / SR, rnd.uniform(0.3, 1))
    return x


def sfx_whoosh(n, rnd):
    t = np.arange(n) / SR
    T = max(n / SR, 0.5)
    base = rnd.standard_normal(n)
    out = np.zeros(n)
    for lo, hi, pk in ((100, 700, 0.35), (500, 2500, 0.5), (1500, 6500, 0.65)):
        out += fftf(base, lo, hi) * np.exp(-((t / T - pk) ** 2) / 0.02)
    return out * 3


def sfx_laser(n, rnd):
    t = np.arange(n) / SR
    f = 2600 * np.exp(-t * 7) + 160
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * 5) * 0.8


def sfx_bell(n, rnd):
    t = np.arange(n) / SR
    out = np.zeros(n)
    for k, a in ((1, 1), (2.76, 0.6), (5.4, 0.35), (8.93, 0.2)):
        out += a * np.sin(2 * np.pi * 880 * k * t) * np.exp(-t * (1.6 + k * 0.8))
    return out * 0.5


def sfx_notify(n, rnd):
    out = np.zeros(n)
    for i, f in enumerate((880, 1318)):
        t = np.arange(int(0.22 * SR)) / SR
        put(out, np.sin(2 * np.pi * f * t) * np.exp(-t * 9), 0.0 + i * 0.16, 0.6)
    return out


def sfx_heart(n, rnd):
    out = np.zeros(n)
    t = np.arange(int(0.2 * SR)) / SR
    thump = np.sin(2 * np.pi * 55 * t) * np.exp(-t * 20)
    beat = 60 / 72
    k = 0
    while k * beat < n / SR:
        put(out, thump, k * beat, 1.0)
        put(out, thump, k * beat + 0.28, 0.7)
        k += 1
    return out


def sfx_tick(n, rnd):
    out = np.zeros(n)
    for k in range(int(n / SR) + 1):
        put(out, burst(int(0.03 * SR), 250, rnd, 1500, 7000) * 6, k * 1.0, 0.7)
    return out


def sfx_knock(n, rnd):
    out = np.zeros(n)
    t = np.arange(int(0.18 * SR)) / SR
    for i, at in enumerate((0.1, 0.45, 0.75)):
        k = np.sin(2 * np.pi * 150 * t) * np.exp(-t * 28) + burst(len(t), 60, rnd, 200, 1500) * 1.4
        put(out, k, at, 0.9)
    return out


def sfx_steps(n, rnd):
    out = np.zeros(n)
    at = 0.2
    while at < n / SR:
        put(out, burst(int(0.12 * SR), 28, rnd, 120, 900) * 8, at, rnd.uniform(0.6, 1))
        at += rnd.uniform(0.48, 0.58)
    return out


def sfx_applause(n, rnd):
    t = np.arange(n) / SR
    env = np.minimum(1, t / 0.8) * np.minimum(1, (n / SR - t) / 0.8 + 0.05)
    x = fftf(rnd.standard_normal(n), 1200, 7000) * 0.6
    for _ in range(int(n / SR * 160)):
        put(x, burst(int(0.015 * SR), 300, rnd, 1500, 7000) * 4, rnd.random() * n / SR, rnd.uniform(0.3, 1))
    return x * env


def sfx_siren(n, rnd):
    t = np.arange(n) / SR
    f = 900 + 300 * (2 * np.abs(2 * ((t * 0.7) % 1) - 1) - 1)
    return np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)) * 0.25 + np.sin(2 * np.pi * np.cumsum(f) / SR) * 0.3


def sfx_magic(n, rnd):
    out = np.zeros(n)
    for _ in range(int(n / SR * 14) + 6):
        f = rnd.choice([1046, 1318, 1568, 2093, 2637])
        t = np.arange(int(0.5 * SR)) / SR
        put(out, np.sin(2 * np.pi * f * t) * np.exp(-t * 7), rnd.random() * max(0.2, n / SR - 0.4), 0.35)
    return out


def sfx_engine(n, rnd):
    t = np.arange(n) / SR
    f = 48 + 4 * np.sin(2 * np.pi * 0.5 * t)
    ph = 2 * np.pi * np.cumsum(f) / SR
    out = sum(np.sin(ph * k) / k for k in range(1, 8)) * (0.8 + 0.2 * np.sin(2 * np.pi * 9 * t))
    return fftf(out, 30, 700) * 1.5 + fftf(rnd.standard_normal(n), 60, 400) * 0.3


SFX = [
    ("rain", ["rain", "drizzle", "shower", "storm"], sfx_rain, 10),
    ("wind", ["wind", "breeze", "gust", "air"], sfx_wind, 10),
    ("ocean waves", ["wave", "ocean", "sea", "beach", "water"], sfx_waves, 12),
    ("thunder", ["thunder", "lightning", "rumble"], sfx_thunder, 6),
    ("explosion", ["explo", "boom", "blast", "bomb", "crash"], sfx_explosion, 4),
    ("fire crackle", ["fire", "crackl", "campfire", "flame", "burn"], sfx_fire, 10),
    ("whoosh", ["whoosh", "swish", "swoosh", "pass", "transition"], sfx_whoosh, 1.5),
    ("laser", ["laser", "zap", "pew", "sci-fi", "blaster"], sfx_laser, 1.0),
    ("bell", ["bell", "ding", "chime", "ring", "temple"], sfx_bell, 4),
    ("notification", ["notif", "beep", "alert", "message", "pop"], sfx_notify, 1.0),
    ("heartbeat", ["heart", "pulse"], sfx_heart, 6),
    ("clock tick", ["clock", "tick", "tock", "watch"], sfx_tick, 6),
    ("door knock", ["knock", "door"], sfx_knock, 2),
    ("footsteps", ["step", "walk", "foot", "run"], sfx_steps, 6),
    ("applause", ["applause", "clap", "cheer", "crowd"], sfx_applause, 6),
    ("siren", ["siren", "police", "ambulance", "emergency"], sfx_siren, 6),
    ("magic sparkle", ["magic", "sparkle", "fairy", "spell", "twinkle"], sfx_magic, 3),
    ("engine hum", ["engine", "motor", "car", "bike", "machine", "hum"], sfx_engine, 8),
]


def run_sfx(job, p, src):
    q = (p.get("prompt") or "").lower()
    dur = float(p.get("duration") or 0)
    pick = None
    for item in SFX:
        if any(k in q for k in item[1]):
            pick = item
            break
    if not pick:
        raise RuntimeError("I can make these basic sounds: " + ", ".join(i[0] for i in SFX) +
                           ". Type one of them, for example 'rain and wind'.")
    names = [pick[0]]
    kinds = [pick]
    for item in SFX:
        if item is not pick and any(k in q for k in item[1]) and len(kinds) < 3:
            kinds.append(item)
            names.append(item[0])
    dur = max(0.8, min(30.0, dur or pick[3]))
    n = int(dur * SR)
    rnd = np.random.default_rng(int(time.time() * 1000) % 2**31)
    mix = np.zeros(n)
    for _, _, fn, _d in kinds:
        s = fn(n, rnd)
        s = s / (np.max(np.abs(s)) + 1e-9)
        mix += s
    mix /= max(1.0, np.max(np.abs(mix)))
    fade = int(0.02 * SR)
    mix[:fade] *= np.linspace(0, 1, fade)
    mix[-fade * 4:] *= np.linspace(1, 0, fade * 4)
    wav = os.path.join(job["dir"], "sfx.wav")
    write_wav(wav, mix * 0.9)
    to_mp3(wav, os.path.join(job["dir"], "sfx.mp3"))
    add_out(job, "sfx.mp3", "Sound effect (.mp3)", "audio/mpeg")
    job["message"] = "Made: " + " + ".join(names)
    job["progress"] = 1


# ---------------------------------------------------------------- music (synthesised background loops)
MOODS = {
    #           root midi, scale, progression (degrees), bpm, style
    "calm":   (57, "major", [0, 5, 3, 4], 72, "pad"),
    "happy":  (60, "major", [0, 4, 5, 3], 118, "pop"),
    "sad":    (57, "minor", [0, 5, 2, 6], 66, "pad"),
    "epic":   (50, "minor", [0, 5, 2, 6], 96, "epic"),
    "lofi":   (55, "minor", [1, 4, 0, 5], 78, "lofi"),
    "tense":  (45, "minor", [0, 1, 0, 6], 90, "tense"),
    "devotional": (53, "major", [0, 3, 4, 0], 84, "pad"),
}
SCALES = {"major": [0, 2, 4, 5, 7, 9, 11], "minor": [0, 2, 3, 5, 7, 8, 10]}


def mtof(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def tone(f, dur, kind="sine", dec=3.0, att=0.01):
    t = np.arange(int(dur * SR)) / SR
    if kind == "pad":
        w = sum(np.sin(2 * np.pi * f * (1 + d) * t) for d in (-0.004, 0, 0.004)) / 3
        w += 0.3 * np.sin(2 * np.pi * f * 2 * t)
        env = np.minimum(1, t / 0.4) * np.minimum(1, (dur - t) / 0.5)
    elif kind == "pluck":
        w = np.sin(2 * np.pi * f * t) + 0.4 * np.sin(2 * np.pi * 2 * f * t) + 0.2 * np.sin(2 * np.pi * 3 * f * t)
        env = np.minimum(1, t / att) * np.exp(-t * dec)
    elif kind == "bass":
        w = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(2 * np.pi * 2 * f * t)
        env = np.minimum(1, t / 0.01) * np.exp(-t * dec)
    else:
        w = np.sin(2 * np.pi * f * t)
        env = np.minimum(1, t / att) * np.exp(-t * dec)
    return w * env


def reverb(x, rnd, secs=1.8, mix=0.25):
    n = int(secs * SR)
    ir = rnd.standard_normal(n) * np.exp(-np.arange(n) / SR * 3.2)
    ir = fftf(ir, 200, 5000)
    size = 1 << int(np.ceil(np.log2(len(x) + n)))
    y = np.fft.irfft(np.fft.rfft(x, size) * np.fft.rfft(ir, size), size)[:len(x)]
    y /= (np.max(np.abs(y)) + 1e-9)
    return x * (1 - mix) + y * mix * np.max(np.abs(x))


def run_music(job, p, src):
    mood = p.get("mood", "calm")
    if mood not in MOODS:
        mood = "calm"
    root, scale, prog, bpm0, style = MOODS[mood]
    bpm = int(p.get("bpm") or bpm0)
    bpm = max(50, min(160, bpm))
    dur = max(10.0, min(180.0, float(p.get("duration") or 45)))
    rnd = np.random.default_rng(int(time.time() * 1000) % 2**31)
    beat = 60 / bpm
    bar = 4 * beat
    nbars = int(math.ceil(dur / bar))
    n = int((nbars * bar + 3) * SR)
    deg = SCALES[scale]

    def note(d, octv=0):
        return root + deg[d % 7] + 12 * (d // 7) + 12 * octv

    pad = np.zeros(n)
    arp = np.zeros(n)
    bass = np.zeros(n)
    drums = np.zeros(n)
    for b in range(nbars):
        setp(job, 0.1 + 0.7 * b / nbars, "Composing")
        r = prog[b % len(prog)]
        chord = [note(r), note(r + 2), note(r + 4)]
        t0 = b * bar
        for m in chord:
            put(pad, tone(mtof(m), bar + 0.4, "pad"), t0, 0.3)
        put(bass, tone(mtof(chord[0] - 12), beat * 1.9, "bass", 2.2), t0, 0.7)
        if style in ("pop", "epic", "lofi"):
            put(bass, tone(mtof(chord[0] - 12), beat * 1.9, "bass", 2.2), t0 + 2 * beat, 0.6)
        steps = 8 if style != "pad" else 4
        seq = [0, 1, 2, 1, 2, 1, 0, 1] if rnd.random() < 0.5 else [0, 1, 2, 3, 2, 1, 2, 1]
        if style != "tense":
            for s in range(steps):
                m = (chord + [chord[0] + 12])[seq[s % 8] % 4] + 12
                put(arp, tone(mtof(m), 1.2, "pluck", 3.5 if style != "pad" else 2.2), t0 + s * bar / steps, 0.45)
        if style in ("pop", "epic", "lofi"):
            for k in range(4):
                if style == "lofi" and k in (1, 3):
                    continue
                tt = np.arange(int(0.25 * SR)) / SR
                kick = np.sin(2 * np.pi * (45 + 90 * np.exp(-tt * 28)) * tt) * np.exp(-tt * 9)
                put(drums, kick, t0 + k * beat, 0.9)
            for k in (1, 3):
                sn = burst(int(0.18 * SR), 22, rnd, 1200, 9000) * 1.5
                put(drums, sn, t0 + k * beat, 0.55 if style != "epic" else 0.8)
            for k in range(8):
                swing = beat * 0.12 if (style == "lofi" and k % 2) else 0
                put(drums, burst(int(0.04 * SR), 90, rnd, 6000, 11000), t0 + k * beat / 2 + swing, 0.25)
        if style == "tense":
            put(pad, tone(mtof(chord[0] - 12), bar + 0.4, "pad"), t0, 0.5)
            put(arp, tone(mtof(chord[0] + 1 + 12), beat, "pluck", 1.5), t0 + 3 * beat, 0.35)
    mix = pad * 0.9 + arp * 0.9 + bass * 0.9 + drums * (1.0 if style != "lofi" else 0.6)
    if style == "lofi":
        mix = fftf(mix, 60, 3800) + fftf(rnd.standard_normal(n), 2000, 9000) * 0.012
    mix = reverb(mix, rnd, 1.8, 0.28 if style != "tense" else 0.4)
    L = int(dur * SR)
    mix = mix[:L]
    mix /= (np.max(np.abs(mix)) + 1e-9)
    fi, fo = int(1.0 * SR), int(2.5 * SR)
    mix[:fi] *= np.linspace(0, 1, fi)
    mix[-fo:] *= np.linspace(1, 0, fo)
    wav = os.path.join(job["dir"], "music.wav")
    write_wav(wav, mix * 0.85)
    to_mp3(wav, os.path.join(job["dir"], "music.mp3"))
    add_out(job, "music.mp3", f"{mood.title()} music (.mp3)", "audio/mpeg")
    setp(job, 1, f"Done: {mood}, {bpm} BPM")


# ---------------------------------------------------------------- song converter
def translate_song(job, segs, target, lo, hi):
    need_gemini()
    out = []
    step = 24
    for i in range(0, len(segs), step):
        part = segs[i:i + step]
        setp(job, lo + (hi - lo) * i / max(1, len(segs)), f"Writing {target} lyrics")
        prompt = (f"These are lines of a song (a children's rhyme, possibly). Rewrite each line as {target} song lyrics in the "
                  f"{target} script: keep the meaning and the mood, keep each line SHORT with about the same number of syllables "
                  "and the same rhythm as the original so it fits the same tune, and use simple, rhyming, singable words. "
                  f"Return ONLY a JSON array of exactly {len(part)} strings in the same order.\n" +
                  json.dumps([x["text"] for x in part], ensure_ascii=False))
        res = None
        for attempt in range(2):
            try:
                res = json.loads(gem_text([{"text": prompt}]))
                if isinstance(res, list) and len(res) == len(part):
                    break
                res = None
            except Exception as e:
                if V._fatal(e):
                    raise
            time.sleep(2)
        if not res:
            raise RuntimeError("Could not write the new lyrics. Please try again.")
        out += [str(x) for x in res]
    return out


def make_instrumental(job, src, out_wav):
    """Remove the centred voice (stereo phase trick) and keep the bass; returns a note."""
    d = job["dir"]
    run_ff(["-i", src, "-filter_complex",
            "[0:a]aformat=channel_layouts=stereo,asplit[a][b];"
            "[a]pan=stereo|c0=c0-c1|c1=c1-c0,highpass=f=120[side];"
            "[b]pan=stereo|c0=0.5*c0+0.5*c1|c1=0.5*c0+0.5*c1,lowpass=f=120[bass];"
            "[side][bass]amix=inputs=2:normalize=0[o]",
            "-map", "[o]", "-ar", "44100", out_wav])
    full = decode_f32(src, sr=16000)
    inst = decode_f32(out_wav, sr=16000, af="pan=mono|c0=c0")
    rf = float(np.sqrt(np.mean(full ** 2))) + 1e-9
    ri = float(np.sqrt(np.mean(inst ** 2)))
    if ri < 0.12 * rf:  # mono / nothing left: keep the original, quietly
        run_ff(["-i", src, "-af", "volume=0.35", "-ar", "44100", "-ac", "2", out_wav])
        return "The song is mono, so the old voice could not be removed and stays faintly in the background."
    run_ff(["-i", out_wav, "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-ar", "44100", out_wav + ".n.wav"])
    os.replace(out_wav + ".n.wav", out_wav)
    return ""


def run_song(job, p, src):
    voice = p.get("voice") or {}
    if not voice.get("provider"):
        raise RuntimeError("Pick a voice first (a Hindi voice).")
    target = p.get("target", "Hindi")
    d = job["dir"]
    total, _ = probe(src)
    if total > 12 * 60:
        raise RuntimeError("Please use a song shorter than 12 minutes.")
    setp(job, 0.02, "Removing the original voice")
    inst = os.path.join(d, "inst.wav")
    note = make_instrumental(job, src, inst)
    segs = transcribe(job, src, 0.1, 0.3, p.get("source_language", "auto"), song=True)
    if not segs:
        raise RuntimeError("No sung words were found in that song.")
    texts = translate_song(job, segs, target, 0.3, 0.45)
    for s, t in zip(segs, texts):
        s["tr"] = t
    lyr = "\n".join(f"{srt_t(s['start'])[3:8]}  {s['text']}  →  {s['tr']}" for s in segs)
    open(os.path.join(d, "lyrics.txt"), "w", encoding="utf8").write(lyr)
    add_out(job, "lyrics.txt", f"Lyrics, original and {target} (.txt)", "text/plain")
    job["text"] = "\n".join(texts)
    track = place_segments(job, segs, texts, voice, total or segs[-1]["end"], 0.45, 0.9)
    wav = os.path.join(d, "voc.wav")
    write_wav(wav, track)
    setp(job, 0.93, "Mixing with the music")
    vol = float(p.get("music_volume", 0.8) or 0.8)
    mix = os.path.join(d, "mix.wav")
    run_ff(["-i", inst, "-i", wav, "-filter_complex",
            f"[0:a]volume={vol}[m];[1:a]aformat=sample_rates=44100:channel_layouts=stereo,volume=1.0[v];"
            "[m][v]amix=inputs=2:duration=first:normalize=0,alimiter=limit=0.95[o]", "-map", "[o]", mix])
    to_mp3(mix, os.path.join(d, "song.mp3"))
    add_out(job, "song.mp3", f"{target} song (.mp3)", "audio/mpeg")
    to_mp3(inst, os.path.join(d, "karaoke.mp3"))
    add_out(job, "karaoke.mp3", "Music only, no voice (.mp3)", "audio/mpeg")
    setp(job, 1, "Done. " + note if note else "Done")


# ---------------------------------------------------------------- job plumbing
KINDS = {
    "audiobook": (run_audiobook, False), "stt": (run_stt, True), "dub": (run_dub, True),
    "isolate": (run_isolate, True), "sfx": (run_sfx, False), "music": (run_music, False),
    "voicechange": (run_changer, True), "song": (run_song, True),
}


def cleanup():
    now = time.time()
    for k in [k for k, j in JOBS.items() if now - j["created"] > 4 * 3600 and j["status"] not in ("queued", "running")]:
        shutil.rmtree(JOBS[k]["dir"], ignore_errors=True)
        JOBS.pop(k, None)


ACTIVE = ("queued", "running")


def stop_job(j):
    """Mark a job cancelled right away so a new one can start; its thread stops at the next checkpoint."""
    if j.get("status") in ACTIVE:
        j["cancel"] = True
        j["status"] = "cancelled"
        j["message"] = "Cancelled"


def stop_all():
    for j in list(JOBS.values()):
        stop_job(j)
    for j in list(V.JOBS.values()):
        stop_job(j)


def watchdog():
    # cancel jobs whose page stopped polling (site closed / tab gone)
    while True:
        time.sleep(5)
        now = time.time()
        for j in list(JOBS.values()) + list(V.JOBS.values()):
            if j.get("status") in ACTIVE and now - j.get("seen", j.get("created", now)) > 150:
                stop_job(j)


def worker(job, fn, p, src):
    if job.get("cancel"):
        return
    job["status"] = "running"
    _fb["used"] = False
    try:
        fn(job, p, src)
        if _fb["used"]:
            job["message"] = (job.get("message") or "Done") + " (Your chosen voice was out of quota, so a free voice was used.)"
        if job.get("cancel"):
            raise Cancelled()
        job["status"] = "done"
        job["progress"] = 1
    except Cancelled:
        job["status"] = "cancelled"
        job["message"] = "Cancelled"
    except Exception as e:
        if job.get("cancel"):
            job["status"] = "cancelled"
            job["message"] = "Cancelled"
        else:
            job["status"] = "error"
            job["error"] = str(e)[:700]
    finally:
        if src and os.path.exists(src):
            try:
                os.remove(src)
            except OSError:
                pass


def pub(j):
    return {"id": j["id"], "kind": j["kind"], "status": j["status"], "progress": j["progress"],
            "message": j["message"], "error": j["error"], "text": j.get("text", ""),
            "outputs": [{"label": o["label"], "mime": o["mime"], "name": o["name"],
                         "url": f"/api/tools/job/{j['id']}/file/{i}"} for i, o in enumerate(j["outputs"])]}


def init(app, main):
    global A
    A = main
    os.makedirs(WORK, exist_ok=True)
    app.config["MAX_CONTENT_LENGTH"] = 110 * 1024 * 1024

    @app.get("/api/tools/config")
    def t_config():
        return jsonify({"gemini": bool(A.GEMINI_KEY), "ffmpeg": bool(ff()), "langs": LANGS,
                        "sfx": [i[0] for i in SFX], "moods": list(MOODS)})

    @app.post("/api/tools/extract-text")
    def t_extract():
        """Read the text from photos / scans / PDF pages in correct reading order (columns handled)."""
        up = request.files.get("file")
        if not up or not up.filename:
            return jsonify({"error": "Choose an image or PDF first."}), 400
        ext = up.filename.lower().rsplit(".", 1)[-1]
        mt = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp", "pdf": "application/pdf"}.get(ext)
        if not mt:
            return jsonify({"error": "Please use a PNG, JPG, WEBP image or a PDF."}), 400
        data = up.read()
        if len(data) > 30 * 1024 * 1024:
            return jsonify({"error": "File is too big (limit 30 MB)."}), 400
        prompt = (
            "Extract ALL the text from this page exactly as printed, in the correct natural reading order. "
            "If the page has two or more columns, write the whole first (left) column from top to bottom, then the next column. "
            "Keep each heading on its own line. Join the lines of a paragraph into one paragraph, and separate paragraphs with a blank line. "
            "Write bullet points one per line, starting with '• '. "
            "TABLES: never use pipes, dashes or markdown. Read every table row by row. Write each row as one short paragraph in the form "
            "'<first column value>. <column heading>: <cell text>. <column heading>: <cell text>.' using the printed column headings, "
            "so the table reads naturally when spoken aloud. "
            "PICTURES, DIAGRAMS, MAPS, CHARTS AND PHOTOS: do not describe them and do not write [Image] or [Diagram] notes. "
            "Write only the words that are printed inside or around them (title, labels, captions), each on its own line, in a sensible order "
            "(title first, then labels from top to bottom, left to right). If a picture has no printed words, skip it completely. "
            "Do not use markdown symbols such as ** or #. Fix obvious scan or print errors only when you are sure. "
            "Do not translate, summarise or add comments. Ignore page numbers, watermarks and repeated headers. "
            "If there are several pages, give them in page order. Return only the text.")

        def tidy(txt):
            out, rows = [], []

            def flush():
                if not rows:
                    return
                cells = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
                cells = [c for c in cells if not all(re.fullmatch(r":?-{2,}:?", x) or not x for x in c)]
                if len(cells) > 1:
                    hd = cells[0]
                    for r in cells[1:]:
                        bits = []
                        for i, v in enumerate(r):
                            if not v:
                                continue
                            h = hd[i] if i < len(hd) else ""
                            bits.append((f"{h}: {v}" if h and i else v).rstrip(". "))
                        out.append(". ".join(bits) + ".")
                        out.append("")
                else:
                    for r in cells:
                        out.append(". ".join(x for x in r if x))
                rows.clear()
            for ln in txt.splitlines():
                s = ln.strip()
                if s.startswith("|") and s.count("|") >= 2:
                    rows.append(s)
                    continue
                flush()
                if re.fullmatch(r"\[(?:image|diagram|figure|picture|chart|map|photo|illustration)[^\]]*\]", s, re.I):
                    continue
                ln = re.sub(r"\*\*(.+?)\*\*", r"\1", ln)
                ln = re.sub(r"^\s*#{1,6}\s+", "", ln)
                ln = re.sub(r"^(\s*)[*\-]\s+", r"\1• ", ln)
                out.append(ln)
            flush()
            return re.sub(r"\n{3,}", "\n\n", "\n".join(out)).strip()

        def read_part(raw, mime):
            return tidy(gem_text([{"inline_data": {"mime_type": mime, "data": base64.b64encode(raw).decode()}}, {"text": prompt}],
                                 json_mode=False, timeout=120, fast=True))
        try:
            need_gemini()
            if mt != "application/pdf":
                return jsonify({"text": read_part(data, mt), "pages": 1})
            from pypdf import PdfReader, PdfWriter
            from concurrent.futures import ThreadPoolExecutor
            rd = PdfReader(io.BytesIO(data))
            n = len(rd.pages)
            if n > 60:
                return jsonify({"error": "That PDF has more than 60 pages. Please split it."}), 400
            parts = []
            for i in range(0, n, 4):
                w = PdfWriter()
                for pg in rd.pages[i:i + 4]:
                    w.add_page(pg)
                buf = io.BytesIO()
                w.write(buf)
                parts.append(buf.getvalue())
            with ThreadPoolExecutor(max_workers=4) as ex:
                texts = list(ex.map(lambda raw: read_part(raw, "application/pdf"), parts))
            return jsonify({"text": "\n\n".join(t.strip() for t in texts), "pages": n})
        except ImportError:
            return jsonify({"error": "PDF support is not installed on the server. Use page images instead."}), 500
        except Exception as e:
            s = str(e)
            if "busy" in s or "API 404" in s or "API 429" in s or "API 503" in s:
                s = "The reading service is busy. Tap the red \u2717 on this page to try again."
            elif "API 40" in s:
                s = "Gemini rejected this request. Check the Gemini key on the server."
            return jsonify({"error": s[:300]}), 500

    @app.post("/api/tools/<kind>")
    def t_start(kind):
        if kind not in KINDS:
            return jsonify({"error": "Unknown tool"}), 404
        if not ff():
            return jsonify({"error": "ffmpeg is not available on the server."}), 500
        fn, needs_file = KINDS[kind]
        try:
            p = json.loads(request.form.get("params") or "{}")
        except Exception:
            return jsonify({"error": "Bad request"}), 400
        up = request.files.get("file")
        if needs_file and (not up or not up.filename):
            return jsonify({"error": "Please choose a file first."}), 400
        if up and up.filename:
            nm = up.filename.lower()
            if not nm.endswith(".mp3") or (up.mimetype or "") not in ("audio/mpeg", "audio/mp3", "audio/x-mpeg", "application/octet-stream", ""):
                return jsonify({"error": "Only MP3 files are accepted. Please choose an .mp3 file."}), 400
        with LOCK:
            cleanup()
            stop_all()
            jid = uuid.uuid4().hex[:12]
            d = os.path.join(WORK, jid)
            os.makedirs(d, exist_ok=True)
            job = {"id": jid, "kind": kind, "status": "queued", "progress": 0.0, "message": "Starting…",
                   "error": None, "created": time.time(), "seen": time.time(), "dir": d, "outputs": [], "text": ""}
            JOBS[jid] = job
        src = None
        if up and up.filename:
            src = os.path.join(d, "input.mp3")
            up.save(src)
        threading.Thread(target=worker, args=(job, fn, p, src), daemon=True).start()
        return jsonify({"id": jid})

    @app.get("/api/tools/job/<jid>")
    def t_job(jid):
        j = JOBS.get(jid)
        if not j:
            return jsonify({"error": "Not found"}), 404
        j["seen"] = time.time()
        return jsonify(pub(j))

    @app.get("/api/tools/job/<jid>/file/<int:i>")
    def t_file(jid, i):
        j = JOBS.get(jid)
        if not j or i >= len(j["outputs"]) or not os.path.exists(j["outputs"][i]["path"]):
            return jsonify({"error": "Not found"}), 404
        o = j["outputs"][i]
        return send_file(o["path"], mimetype=o["mime"], as_attachment=bool(request.args.get("download")),
                         download_name=o["name"], conditional=True)

    @app.delete("/api/tools/job/<jid>")
    def t_cancel(jid):
        j = JOBS.get(jid)
        if j:
            stop_job(j)
        return jsonify({"ok": True})

    @app.post("/api/tools/cancel-all")
    def t_cancel_all():
        stop_all()
        return jsonify({"ok": True})

    threading.Thread(target=watchdog, daemon=True).start()
