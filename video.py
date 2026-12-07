"""
Scene -> video pipeline for Voice Studio.

Scenes (narration + visual description) become a finished MP4:
  narration  -> any Voice Studio voice (Natural / ElevenLabs / Basic)
  picture    -> Gemini image model (2D / 3D / cinematic look), animated with pan & zoom
               OR real AI video clips from Gemini's video model (beta)
  subtitles  -> burned in (Latin script) + downloadable .srt
Rendering runs in a background job so the web request never times out.
"""
import base64
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
import uuid

from flask import Response, jsonify, request, send_file

A = None  # main app module, set by init()

TEXT_MODEL = os.environ.get("GEMINI_TEXT_MODEL", "gemini-3.8-flash")
IMAGE_MODEL = os.environ.get("GEMINI_IMAGE_MODEL", "gemini-nano-banana-2.1")
IMAGE_FALLBACK = os.environ.get("GEMINI_IMAGE_FALLBACK", "gemini-3.1-flash-image")
VIDEO_MODEL = os.environ.get("GEMINI_VIDEO_MODEL", "gemini-omni-1.1-flash")
API = "https://generativelanguage.googleapis.com/v1beta/"
FPS = 30
WORK = os.path.join(tempfile.gettempdir(), "voicestudio_jobs")

STYLES = {
    "2d": "2D hand-drawn animation style, flat vibrant colors, clean confident outlines, "
          "storybook illustration, soft painted backgrounds",
    "3d": "3D animated feature-film style, Pixar-like rendering, soft global illumination, "
          "expressive characters, rich textures, shallow depth of field",
    "cinematic": "cinematic film still, dramatic lighting, anamorphic lens, shallow depth of field, "
                 "rich color grading, subtle film grain, photorealistic",
}
SIZES = {"9:16": (720, 1280), "16:9": (1280, 720)}
JOBS = {}
LOCK = threading.Lock()


class Cancelled(Exception):
    pass


# ---------------------------------------------------------------- helpers
def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def _req(method, url, body=None, timeout=170, raw=False):
    data = json.dumps(body).encode() if body is not None else None
    r = urllib.request.Request(url, data=data, method=method, headers={
        "x-goog-api-key": A.GEMINI_KEY, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=timeout) as resp:
            b = resp.read()
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Gemini API {e.code}: {e.read().decode('utf8', 'replace')[:400]}")
    return b if raw else (json.loads(b) if b else {})


def _walk(o, fn):
    if isinstance(o, dict):
        fn(o)
        for v in o.values():
            _walk(v, fn)
    elif isinstance(o, list):
        for v in o:
            _walk(v, fn)


def find_media(resp, kind):
    """Last ('data', b64) or ('uri', url) item of the given kind (image/video) in a response."""
    found = []

    def f(d):
        mt = str(d.get("mimeType") or d.get("mime_type") or "")
        if d.get("type") == kind or mt.startswith(kind + "/"):
            if isinstance(d.get("data"), str):
                found.append(("data", d["data"]))
            else:
                u = d.get("uri") or d.get("file_uri") or d.get("fileUri") or d.get("url")
                if isinstance(u, str):
                    found.append(("uri", u))

    _walk(resp, f)
    return found[-1] if found else None


def _fatal(e):
    return any(c in str(e) for c in ("API 401", "API 403", "API 429"))


# ---------------------------------------------------------------- Gemini calls
def llm_split(script, style, bible):
    prompt = (
        "You are a storyboard writer for short videos. Split the script below into scenes "
        "(4 to 12 scenes; each scene is a few spoken sentences, about 5-12 seconds when read aloud).\n"
        "Return ONLY a JSON array. Each item has:\n"
        '- "narration": the exact words to be spoken, in the script\'s own language. Do not translate '
        "and do not drop any words.\n"
        '- "visual": one vivid English sentence describing what to SHOW (characters, place, action, '
        "camera angle). No text or captions in the picture.\n"
        '- "subtitle": a natural English translation of the narration (repeat it if already English).\n'
        f"Visual style: {STYLES[style]}. Characters and look to keep consistent: {bible or 'none given'}.\n\n"
        f"SCRIPT:\n{script}"
    )
    text = None
    try:
        d = _req("POST", f"{API}models/{TEXT_MODEL}:generateContent", {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {"responseMimeType": "application/json"}})
        text = "".join(p.get("text", "") for p in d["candidates"][0]["content"]["parts"])
    except Exception as e:
        if _fatal(e):
            raise
        d = _req("POST", API + "interactions", {"model": TEXT_MODEL, "input": prompt})
        out = []
        _walk(d, lambda x: out.append(x["text"]) if x.get("type") == "text" and isinstance(x.get("text"), str) else None)
        text = out[-1] if out else None
    if not text:
        raise RuntimeError("No text returned")
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    arr = json.loads(text)
    scenes = [{"narration": str(s.get("narration", "")).strip(),
               "visual": str(s.get("visual", "")).strip(),
               "subtitle": str(s.get("subtitle", "")).strip()} for s in arr if isinstance(s, dict)]
    scenes = [s for s in scenes if s["narration"]]
    if not scenes:
        raise RuntimeError("Empty scene list")
    return scenes[:30]


def simple_split(script):
    parts = [p.strip() for p in re.split(r"\n\s*\n", script) if p.strip()]
    if len(parts) < 2:
        sents = re.findall(r"[^.!?।\n]+[.!?।]*", script)
        parts, cur = [], ""
        for s in sents:
            if cur and len(cur) + len(s) > 220:
                parts.append(cur.strip())
                cur = ""
            cur += s
        if cur.strip():
            parts.append(cur.strip())
    return [{"narration": p, "visual": p, "subtitle": ""} for p in parts[:30]]


def scene_prompt(visual, style, bible, aspect):
    orient = "vertical portrait composition" if aspect == "9:16" else "wide landscape composition"
    return (f"{STYLES[style]}. {('Characters and look: ' + bible + '. ') if bible else ''}"
            f"Scene: {visual}. {orient}. No text, no captions, no logos, no watermark.")


POLL_KEY = os.environ.get("POLLINATIONS_KEY", "").strip()
IMAGE_PROVIDER = os.environ.get("IMAGE_PROVIDER", "auto").lower()  # auto | gemini | free
_poll_lock = threading.Lock()
_poll_last = [0.0]
_gem_dead_until = [0.0]


def free_image(prompt, aspect):
    """Free picture source (Pollinations). Anonymous use is limited to ~1 request / 15 s."""
    w, h = (576, 1024) if aspect == "9:16" else (1024, 576)
    q = urllib.parse.quote(prompt[:700])
    gap = 3 if POLL_KEY else 16
    last = None
    for attempt in range(4):
        with _poll_lock:
            wait = _poll_last[0] + gap - time.time()
            if wait > 0:
                time.sleep(wait)
            _poll_last[0] = time.time()
            if POLL_KEY:
                url = f"https://gen.pollinations.ai/image/{q}?width={w}&height={h}&model=flux&key={POLL_KEY}"
            else:
                url = (f"https://image.pollinations.ai/prompt/{q}?width={w}&height={h}"
                       f"&model=flux&nologo=true&seed={int(time.time()) % 100000}")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "VoiceStudio/1.0"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if data[:3] == b"\xff\xd8\xff" or data[:4] == b"\x89PNG":
                    return data
                last = "not an image"
            except urllib.error.HTTPError as e:
                last = f"HTTP {e.code}"
            except Exception as e:
                last = str(e)
        time.sleep(5)
    raise RuntimeError("Free picture service failed: " + str(last))


def gen_image(prompt, aspect):
    if IMAGE_PROVIDER == "free" or (IMAGE_PROVIDER == "auto" and time.time() < _gem_dead_until[0]):
        return free_image(prompt, aspect)
    try:
        return gemini_image(prompt, aspect)
    except Exception as e:
        if IMAGE_PROVIDER == "gemini":
            raise
        if any(c in str(e) for c in ("429", "403", "401", "limit", "quota", "billing")):
            _gem_dead_until[0] = time.time() + 3600
        try:
            return free_image(prompt, aspect)
        except Exception as e2:
            raise RuntimeError(f"{e} || {e2}")


def gemini_image(prompt, aspect):
    attempts = [
        (IMAGE_MODEL, "string"), (IMAGE_MODEL, "parts"),
        (IMAGE_FALLBACK, "string"), (IMAGE_FALLBACK, "classic"),
    ]
    errs = []
    for model, mode in attempts:
        try:
            if mode == "classic":
                d = _req("POST", f"{API}models/{model}:generateContent", {
                    "contents": [{"parts": [{"text": prompt}]}],
                    "generationConfig": {"responseModalities": ["IMAGE"],
                                         "imageConfig": {"aspectRatio": aspect}}})
            else:
                d = _req("POST", API + "interactions", {
                    "model": model,
                    "input": prompt if mode == "string" else [{"type": "text", "text": prompt}],
                    "response_format": {"type": "image", "aspect_ratio": aspect}})
            m = find_media(d, "image")
            if m and m[0] == "data":
                return base64.b64decode(m[1])
            errs.append(f"{model}/{mode}: no image in response")
        except Exception as e:
            errs.append(f"{model}/{mode}: {e}")
            if _fatal(e):
                break
    raise RuntimeError("Image generation failed. " + " | ".join(errs))


def gen_video(prompt, aspect, cancel):
    body = {"model": VIDEO_MODEL, "input": prompt,
            "response_format": {"type": "video", "aspect_ratio": aspect,
                                "resolution": "720p", "delivery": "uri"}}
    d = _req("POST", API + "interactions", body, timeout=600)
    t0 = time.time()
    m = find_media(d, "video")
    # if the API answered with an unfinished interaction, poll it
    while not m and d.get("id") and str(d.get("status", "")).lower() in (
            "in_progress", "running", "queued", "pending", "processing"):
        if cancel():
            raise Cancelled()
        if time.time() - t0 > 900:
            raise RuntimeError("Video generation timed out")
        time.sleep(10)
        d = _req("GET", API + "interactions/" + d["id"])
        m = find_media(d, "video")
    if not m:
        raise RuntimeError("No video in response: " + json.dumps(d)[:300])
    if m[0] == "data":
        return base64.b64decode(m[1])
    fid = re.search(r"files/([A-Za-z0-9_-]+)", m[1])
    if not fid:
        return _req("GET", m[1], raw=True, timeout=300)
    fid = fid.group(1)
    for _ in range(60):  # wait until the file is ACTIVE
        info = _req("GET", f"{API}files/{fid}")
        if str(info.get("state", "ACTIVE")).upper() == "ACTIVE":
            break
        time.sleep(5)
    return _req("GET", f"{API}files/{fid}:download?alt=media", raw=True, timeout=300)


# ---------------------------------------------------------------- ffmpeg pieces
def media_duration(ff, path):
    r = subprocess.run([ff, "-hide_banner", "-i", path], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", r.stderr)
    if not m:
        raise RuntimeError("Could not read audio length")
    return int(m[1]) * 3600 + int(m[2]) * 60 + float(m[3])


def run_ff(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg failed: " + r.stderr[-600:])


def latin_ok(t):
    bad = sum(1 for c in t if ord(c) > 0x024F and not c.isspace()
              and not unicodedata.category(c).startswith(("P", "S", "Z")))
    return bad / max(1, len(t)) < 0.2


def subtitle_png(text, W, H, path):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    size = max(22, int(H * 0.034)) if W < H else max(24, int(H * 0.05))
    try:
        font = ImageFont.load_default(size=size)
    except TypeError:
        font = ImageFont.load_default()
    maxw, lines, cur = int(W * 0.86), [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if d.textlength(t, font=font) <= maxw:
            cur = t
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    lines = lines[:5]
    lh = int(size * 1.35)
    bh = lh * len(lines) + int(size * 0.7)
    bw = int(max(d.textlength(l, font=font) for l in lines) + size * 1.2)
    bottom = int(H * (0.80 if W < H else 0.92))
    x0, y0 = (W - bw) // 2, bottom - bh
    d.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=int(size * 0.4), fill=(0, 0, 0, 150))
    for i, l in enumerate(lines):
        tw = d.textlength(l, font=font)
        d.text(((W - tw) / 2, y0 + int(size * 0.35) + i * lh), l, font=font, fill=(255, 255, 255, 255))
    img.save(path)


def kb_filter(i, frames, W, H):
    sw, sh = int(W * 1.5), int(H * 1.5)
    cx, cy = "iw/2-(iw/zoom/2)", "ih/2-(ih/zoom/2)"
    mode = i % 5
    if mode == 0:    # slow push in
        z, x, y = f"1+0.22*on/{frames}", cx, cy
    elif mode == 1:  # pan right
        z, x, y = "1.2", f"(iw-iw/zoom)*on/{frames}", cy
    elif mode == 2:  # pull out
        z, x, y = f"1.22-0.22*on/{frames}", cx, cy
    elif mode == 3:  # pan left
        z, x, y = "1.2", f"(iw-iw/zoom)*(1-on/{frames})", cy
    else:            # tilt up
        z, x, y = "1.2", cx, f"(ih-ih/zoom)*(1-on/{frames})"
    return (f"scale={sw}:{sh}:force_original_aspect_ratio=increase,crop={sw}:{sh},"
            f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={W}x{H}:fps={FPS}")


def grade(style):
    return ",eq=contrast=1.06:saturation=1.1,vignette=PI/5" if style == "cinematic" else ""


def encode_args(out, dur):
    return ["-t", f"{dur:.3f}", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
            "-pix_fmt", "yuv420p", "-r", str(FPS), "-c:a", "aac", "-b:a", "160k",
            "-ar", "44100", "-ac", "2", "-movflags", "+faststart", out]


def render_still_scene(ff, img, aud, sub, dur, idx, W, H, style, out):
    frames = max(2, int(round(dur * FPS)))
    fc = kb_filter(idx, frames, W, H) + grade(style) + "[bg]"
    cmd = [ff, "-y", "-i", img]
    if sub:
        cmd += ["-i", sub]
        fc += ";[bg][1:v]overlay=0:0:format=auto[v]"
        ai = 2
    else:
        fc += ";[bg]null[v]"
        ai = 1
    cmd += ["-i", aud, "-filter_complex", fc, "-map", "[v]", "-map", f"{ai}:a", "-af", "apad"]
    run_ff(cmd + encode_args(out, dur))


def render_clip_scene(ff, vid, aud, sub, dur, W, H, style, out):
    fc = (f"[0:v]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},fps={FPS},"
          f"tpad=stop_mode=clone:stop_duration={dur:.2f}{grade(style)}[bg]")
    cmd = [ff, "-y", "-i", vid]
    if sub:
        cmd += ["-i", sub]
        fc += ";[bg][1:v]overlay=0:0:format=auto[v]"
        ai = 2
    else:
        fc += ";[bg]null[v]"
        ai = 1
    cmd += ["-i", aud, "-filter_complex", fc, "-map", "[v]", "-map", f"{ai}:a", "-af", "apad"]
    run_ff(cmd + encode_args(out, dur))


def srt_time(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


# ---------------------------------------------------------------- job runner
def public(job):
    keys = ("id", "status", "progress", "message", "error", "scenes", "duration", "has_srt", "engine")
    return {k: job.get(k) for k in keys}


def run_job(job, spec):
    ff = ffmpeg_exe()
    d = job["dir"]
    n = len(spec["scenes"])
    W, H = SIZES[spec["aspect"]]
    style, engine, bible = spec["style"], spec["engine"], spec["bible"]

    def cancel():
        return job.get("cancel")

    def step(i, state, frac):
        job["scenes"][i]["state"] = state
        job["progress"] = round(min(0.95, (i + frac) / n * 0.95), 3)

    try:
        job["status"] = "running"
        clips, durs = [], []
        for i, sc in enumerate(spec["scenes"]):
            if cancel():
                raise Cancelled()
            tag = f"{i + 1}/{n}"
            # 1) voice-over
            job["message"] = f"Scene {tag}: recording voice-over"
            step(i, "voice", 0.05)
            audio, mt = A.synth_any(dict(spec["voice"], text=sc["narration"]))
            apath = os.path.join(d, f"a{i}." + ("wav" if "wav" in mt else "mp3"))
            open(apath, "wb").write(audio)
            dur = media_duration(ff, apath) + 0.45
            durs.append(dur)
            # 2) picture
            if cancel():
                raise Cancelled()
            prompt = scene_prompt(sc["visual"] or sc["narration"], style, bible, spec["aspect"])
            if engine == "clips":
                job["message"] = f"Scene {tag}: generating AI video clip (this can take a few minutes)"
                step(i, "picture", 0.3)
                media = gen_video(prompt, spec["aspect"], cancel)
                mpath = os.path.join(d, f"v{i}.mp4")
            else:
                job["message"] = f"Scene {tag}: drawing the picture"
                step(i, "picture", 0.3)
                media = gen_image(prompt, spec["aspect"])
                mpath = os.path.join(d, f"i{i}.png")
            open(mpath, "wb").write(media)
            # 3) subtitles + render
            sub = None
            text = sc["subtitle"].strip()
            if spec["subtitles"] and text:
                if latin_ok(text):
                    sub = os.path.join(d, f"s{i}.png")
                    subtitle_png(text, W, H, sub)
                else:
                    job["scenes"][i]["note"] = "Subtitle not burned in (non-Latin script); see the .srt file"
            job["message"] = f"Scene {tag}: animating and mixing"
            step(i, "render", 0.8)
            out = os.path.join(d, f"c{i}.mp4")
            if engine == "clips":
                render_clip_scene(ff, mpath, apath, sub, dur, W, H, style, out)
            else:
                render_still_scene(ff, mpath, apath, sub, dur, i, W, H, style, out)
            clips.append(out)
            step(i, "done", 1.0)
        # join
        if cancel():
            raise Cancelled()
        job["message"] = "Joining scenes into the final video"
        lst = os.path.join(d, "list.txt")
        open(lst, "w").write("".join(f"file '{c}'\n" for c in clips))
        final = os.path.join(d, "final.mp4")
        run_ff([ff, "-y", "-f", "concat", "-safe", "0", "-i", lst, "-c", "copy",
                "-movflags", "+faststart", final])
        # subtitle file
        t, lines = 0.0, []
        for i, sc in enumerate(spec["scenes"]):
            s = sc["subtitle"].strip()
            if s:
                lines.append(f"{len(lines) + 1}\n{srt_time(t)} --> {srt_time(t + durs[i] - 0.1)}\n{s}\n")
            t += durs[i]
        if lines:
            open(os.path.join(d, "subs.srt"), "w", encoding="utf8").write("\n".join(lines))
            job["has_srt"] = True
        job.update(status="done", progress=1.0, duration=round(t, 1), message="Your video is ready")
    except Cancelled:
        job.update(status="cancelled", message="Cancelled")
    except Exception as e:
        job.update(status="error", error=str(e), message="Something went wrong")


def cleanup():
    now = time.time()
    for k in [k for k, j in JOBS.items() if now - j["created"] > 4 * 3600 and j["status"] not in ("queued", "running")]:
        shutil.rmtree(JOBS[k]["dir"], ignore_errors=True)
        JOBS.pop(k, None)


# ---------------------------------------------------------------- routes
def init(app, main):
    global A
    A = main
    os.makedirs(WORK, exist_ok=True)

    def need_key():
        if not A.GEMINI_KEY:
            return jsonify({"error": "Video needs GEMINI_API_KEY on the server (for pictures and scene splitting)."}), 400

    @app.get("/api/video/config")
    def v_config():
        return jsonify({"ffmpeg": bool(ffmpeg_exe()), "gemini": bool(A.GEMINI_KEY),
                        "models": {"text": TEXT_MODEL, "image": IMAGE_MODEL, "video": VIDEO_MODEL}})

    @app.post("/api/video/split")
    def v_split():
        d = request.get_json(force=True)
        script = (d.get("script") or "").strip()
        style = d.get("style") if d.get("style") in STYLES else "2d"
        if not script:
            return jsonify({"error": "Paste a script first."}), 400
        if len(script) > 12000:
            return jsonify({"error": "Script is too long (max 12,000 characters)."}), 400
        if A.GEMINI_KEY:
            try:
                return jsonify({"scenes": llm_split(script, style, (d.get("bible") or "").strip()), "used": "ai"})
            except Exception as e:
                return jsonify({"scenes": simple_split(script), "used": "simple",
                                "warning": f"AI splitting failed, used simple splitting: {e}"})
        return jsonify({"scenes": simple_split(script), "used": "simple"})

    @app.post("/api/video/image")
    def v_image():
        bad = need_key()
        if bad:
            return bad
        d = request.get_json(force=True)
        style = d.get("style") if d.get("style") in STYLES else "2d"
        aspect = d.get("aspect") if d.get("aspect") in SIZES else "9:16"
        v = (d.get("visual") or "").strip()
        if not v:
            return jsonify({"error": "Describe what to show first."}), 400
        try:
            img = gen_image(scene_prompt(v, style, (d.get("bible") or "").strip(), aspect), aspect)
        except Exception as e:
            return jsonify({"error": str(e)}), 500
        mt = "image/jpeg" if img[:2] == b"\xff\xd8" else "image/png"
        return Response(img, mimetype=mt)

    @app.post("/api/video")
    def v_start():
        bad = need_key()
        if bad:
            return bad
        if not ffmpeg_exe():
            return jsonify({"error": "ffmpeg is not available on the server."}), 500
        d = request.get_json(force=True)
        scenes = []
        for s in (d.get("scenes") or [])[:25]:
            nar = str(s.get("narration", "")).strip()[:3000]
            if nar:
                scenes.append({"narration": nar, "visual": str(s.get("visual", "")).strip()[:800],
                               "subtitle": str(s.get("subtitle", "")).strip()[:400]})
        if not scenes:
            return jsonify({"error": "Add at least one scene with narration."}), 400
        voice = d.get("voice") or {}
        if not voice.get("provider") or not voice.get("voice"):
            return jsonify({"error": "Pick a voice first."}), 400
        spec = {
            "scenes": scenes,
            "style": d.get("style") if d.get("style") in STYLES else "2d",
            "aspect": d.get("aspect") if d.get("aspect") in SIZES else "9:16",
            "engine": "clips" if d.get("engine") == "clips" else "stills",
            "subtitles": bool(d.get("subtitles", True)),
            "bible": (d.get("bible") or "").strip()[:600],
            "voice": voice,
        }
        with LOCK:
            cleanup()
            if any(j["status"] in ("queued", "running") for j in JOBS.values()):
                return jsonify({"error": "Another video is still rendering. Wait for it to finish or cancel it."}), 429
            jid = uuid.uuid4().hex[:12]
            job = {"id": jid, "status": "queued", "progress": 0, "message": "Starting…", "error": None,
                   "scenes": [{"state": "pending", "note": ""} for _ in scenes], "created": time.time(),
                   "dir": os.path.join(WORK, jid), "has_srt": False, "duration": None, "engine": spec["engine"]}
            os.makedirs(job["dir"], exist_ok=True)
            JOBS[jid] = job
        threading.Thread(target=run_job, args=(job, spec), daemon=True).start()
        return jsonify({"id": jid})

    def get_job(jid):
        return JOBS.get(jid) if re.fullmatch(r"[0-9a-f]{12}", jid) else None

    @app.get("/api/video/<jid>")
    def v_status(jid):
        j = get_job(jid)
        return (jsonify(public(j)) if j else (jsonify({"error": "Unknown video job."}), 404))

    @app.get("/api/video/<jid>/file")
    def v_file(jid):
        j = get_job(jid)
        p = j and os.path.join(j["dir"], "final.mp4")
        if not j or j["status"] != "done" or not os.path.exists(p):
            return jsonify({"error": "Video not ready."}), 404
        return send_file(p, mimetype="video/mp4", conditional=True,
                         as_attachment=request.args.get("download") == "1", download_name="scene-video.mp4")

    @app.get("/api/video/<jid>/srt")
    def v_srt(jid):
        j = get_job(jid)
        p = j and os.path.join(j["dir"], "subs.srt")
        if not j or not os.path.exists(p):
            return jsonify({"error": "No subtitles."}), 404
        return send_file(p, mimetype="application/x-subrip", as_attachment=True, download_name="scene-video.srt")

    @app.delete("/api/video/<jid>")
    def v_cancel(jid):
        j = get_job(jid)
        if not j:
            return jsonify({"error": "Unknown video job."}), 404
        j["cancel"] = True
        return jsonify({"ok": True})
