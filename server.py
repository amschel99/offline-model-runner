#!/usr/bin/env python3
"""Offline AI server - text, image, audio, video. No internet needed at runtime."""

import os
import json
import threading
import argparse
from pathlib import Path

# Enable fast multi-threaded downloads from HuggingFace
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

from flask import Flask, request, jsonify, Response, render_template, send_from_directory
from werkzeug.utils import secure_filename

from config import (
    MODELS_DIR, OUTPUTS_DIR,
    MODEL_TYPE_TEXT, MODEL_TYPE_IMAGE, MODEL_TYPE_AUDIO, MODEL_TYPE_VIDEO,
    TEXT_MODEL_REGISTRY, IMAGE_MODEL_REGISTRY, AUDIO_MODEL_REGISTRY, VIDEO_MODEL_REGISTRY,
    DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE,
    DEFAULT_IMAGE_STEPS, DEFAULT_IMAGE_WIDTH, DEFAULT_IMAGE_HEIGHT, DEFAULT_IMAGE_CFG,
)
from model_manager import scan_models, detect_model_type, detect_capabilities, get_capability_labels
from download_tracker import start_download, get_status, monitor_directory_progress

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024 * 1024
app.secret_key = os.environ.get("SECRET_KEY", os.urandom(24).hex())

# Optional password protection (set via env var or --password flag)
AUTH_PASSWORD = os.environ.get("OFFLINE_MODELS_PASSWORD", "")

engine = None
engine_type = None
engine_lock = threading.Lock()


@app.before_request
def check_auth():
    """Simple password auth when deployed publicly."""
    if not AUTH_PASSWORD:
        return  # No password set = no auth needed (local use)

    # Allow the login page itself
    if request.path == "/login" or request.path.startswith("/static/"):
        return

    # Check session cookie
    from flask import session
    if session.get("authenticated"):
        return

    # Check header (for API clients)
    auth_header = request.headers.get("Authorization", "")
    if auth_header == f"Bearer {AUTH_PASSWORD}":
        return

    # Show login page
    if request.path == "/":
        return render_template("login.html")

    return jsonify({"error": "Unauthorized. Set Authorization: Bearer <password>"}), 401


@app.route("/login", methods=["POST"])
def login():
    from flask import session, redirect
    password = request.form.get("password", "")
    if password == AUTH_PASSWORD:
        session["authenticated"] = True
        return redirect("/")
    return render_template("login.html", error="Wrong password")

# All registries combined for download
ALL_REGISTRIES = {
    MODEL_TYPE_TEXT: TEXT_MODEL_REGISTRY,
    MODEL_TYPE_IMAGE: IMAGE_MODEL_REGISTRY,
    MODEL_TYPE_AUDIO: AUDIO_MODEL_REGISTRY,
    MODEL_TYPE_VIDEO: VIDEO_MODEL_REGISTRY,
}


# ===================== Web UI =====================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/outputs/<path:filename>")
def serve_output(filename):
    return send_from_directory(str(OUTPUTS_DIR), filename)


# ===================== Model Search (HuggingFace) =====================

@app.route("/api/models/search", methods=["GET"])
def api_search():
    """Search HuggingFace for models. Requires internet."""
    query = request.args.get("q", "")
    model_type = request.args.get("type", "")
    limit = int(request.args.get("limit", 20))

    if not query:
        return jsonify({"results": []})

    try:
        from huggingface_hub import HfApi
        api = HfApi()

        # Map our types to HF pipeline tags
        pipeline_tag = None
        if model_type == "image":
            pipeline_tag = "text-to-image"
        elif model_type == "audio":
            pipeline_tag = None  # search both TTS and ASR
        elif model_type == "video":
            pipeline_tag = "text-to-video"
        elif model_type == "text":
            pipeline_tag = "text-generation"

        kwargs = dict(
            search=query,
            sort="downloads",
            limit=limit,
        )
        if pipeline_tag:
            kwargs["pipeline_tag"] = pipeline_tag
        results = api.list_models(**kwargs)

        models = []
        for m in results:
            # Determine type from pipeline tag
            mtype = "text"
            tag = m.pipeline_tag or ""
            if "image" in tag:
                mtype = "image"
            elif tag in ("text-to-speech", "automatic-speech-recognition", "text-to-audio"):
                mtype = "audio"
            elif "video" in tag:
                mtype = "video"
            elif tag == "text-generation":
                mtype = "text"

            # Check if it's a GGUF model
            is_gguf = False
            if m.tags and "gguf" in [t.lower() for t in m.tags]:
                is_gguf = True

            models.append({
                "id": m.id,
                "type": mtype,
                "pipeline_tag": tag,
                "downloads": m.downloads or 0,
                "likes": m.likes or 0,
                "is_gguf": is_gguf,
            })

        return jsonify({"results": models})
    except Exception as e:
        return jsonify({"results": [], "error": str(e)})


@app.route("/api/models/search/files", methods=["GET"])
def api_search_files():
    """List GGUF files in a HuggingFace repo. Requires internet."""
    repo = request.args.get("repo", "")
    if not repo:
        return jsonify({"files": []})

    try:
        from huggingface_hub import HfApi
        api = HfApi()
        files = api.list_repo_files(repo)
        gguf_files = [f for f in files if f.endswith(".gguf")]
        return jsonify({"files": gguf_files})
    except Exception as e:
        return jsonify({"files": [], "error": str(e)})


# ===================== Model Management API =====================

@app.route("/api/models/downloaded", methods=["GET"])
def api_downloaded():
    models = scan_models()
    return jsonify({"models": models, "models_dir": str(MODELS_DIR.resolve())})


@app.route("/api/models/registry", methods=["GET"])
def api_registry():
    models = []
    for name, entry in TEXT_MODEL_REGISTRY.items():
        models.append({
            "name": name, "repo": entry[0], "filename": entry[1],
            "description": entry[2], "type": MODEL_TYPE_TEXT,
            "downloaded": (MODELS_DIR / entry[1]).exists(),
        })
    for name, (repo, desc) in IMAGE_MODEL_REGISTRY.items():
        models.append({
            "name": name, "repo": repo, "filename": name,
            "description": desc, "type": MODEL_TYPE_IMAGE,
            "downloaded": (MODELS_DIR / name).exists(),
        })
    for name, (repo, desc) in AUDIO_MODEL_REGISTRY.items():
        models.append({
            "name": name, "repo": repo, "filename": name,
            "description": desc, "type": MODEL_TYPE_AUDIO,
            "downloaded": (MODELS_DIR / name).exists(),
        })
    for name, (repo, desc) in VIDEO_MODEL_REGISTRY.items():
        models.append({
            "name": name, "repo": repo, "filename": name,
            "description": desc, "type": MODEL_TYPE_VIDEO,
            "downloaded": (MODELS_DIR / name).exists(),
        })
    return jsonify(models)


@app.route("/api/models/download", methods=["POST"])
def api_download():
    """Start a model download in the background. Returns download_id for progress tracking."""
    data = request.json
    name = data.get("name")
    repo = data.get("repo")
    filename = data.get("filename")
    model_type = data.get("type", MODEL_TYPE_TEXT)

    # Figure out what to download
    download_fn = None
    target_path = None

    # Check all registries
    for mtype, registry in ALL_REGISTRIES.items():
        if name and name in registry:
            entry = registry[name]
            repo_id = entry[0]

            if mtype == MODEL_TYPE_TEXT:
                gguf_filename = entry[1]
                target_path = MODELS_DIR / gguf_filename
                def download_fn(r=repo_id, f=gguf_filename):
                    from huggingface_hub import hf_hub_download
                    return hf_hub_download(repo_id=r, filename=f, local_dir=str(MODELS_DIR), local_dir_use_symlinks=False)
            else:
                target_path = MODELS_DIR / name
                def download_fn(r=repo_id, d=str(MODELS_DIR / name)):
                    from huggingface_hub import snapshot_download
                    return snapshot_download(repo_id=r, local_dir=d, local_dir_use_symlinks=False)
            break

    # Custom download
    if download_fn is None:
        if repo and filename:
            if model_type == MODEL_TYPE_TEXT and filename.endswith(".gguf"):
                target_path = MODELS_DIR / filename
                def download_fn(r=repo, f=filename):
                    from huggingface_hub import hf_hub_download
                    return hf_hub_download(repo_id=r, filename=f, local_dir=str(MODELS_DIR), local_dir_use_symlinks=False)
            else:
                target_path = MODELS_DIR / filename
                def download_fn(r=repo, d=str(MODELS_DIR / filename)):
                    from huggingface_hub import snapshot_download
                    return snapshot_download(repo_id=r, local_dir=d, local_dir_use_symlinks=False)
        else:
            return jsonify({"status": "error", "error": "Provide 'name' or 'repo'+'filename'"}), 400

    # Start download in background
    download_id = start_download(download_fn)

    # Start monitoring file size progress
    if target_path:
        monitor_directory_progress(download_id, str(target_path))

    return jsonify({"status": "started", "download_id": download_id})


@app.route("/api/models/download/progress/<download_id>", methods=["GET"])
def api_download_progress(download_id):
    """Stream download progress as Server-Sent Events."""
    import time

    def generate():
        while True:
            status = get_status(download_id)

            progress_mb = round(status.get("progress", 0) / (1024 * 1024), 1)
            total_mb = round(status.get("total", 0) / (1024 * 1024), 1)
            speed_mbs = round(status.get("speed", 0) / (1024 * 1024), 2)

            event_data = {
                "status": status.get("status", "unknown"),
                "progress_mb": progress_mb,
                "total_mb": total_mb,
                "speed_mbs": speed_mbs,
                "error": status.get("error"),
            }

            yield f"data: {json.dumps(event_data)}\n\n"

            if status.get("status") in ("done", "error", "not_found"):
                break

            time.sleep(1)

    return Response(generate(), mimetype="text/event-stream")


@app.route("/api/models/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    file = request.files["file"]
    if not file.filename or not file.filename.endswith(".gguf"):
        return jsonify({"error": "Only .gguf files accepted via upload"}), 400
    filename = secure_filename(file.filename)
    file.save(str(MODELS_DIR / filename))
    return jsonify({"status": "ok", "filename": filename})


@app.route("/api/models/load", methods=["POST"])
def api_load():
    """Load a model - auto-detects type and capabilities."""
    global engine, engine_type
    data = request.json
    filename = data.get("filename")

    if not filename:
        return jsonify({"status": "error", "error": "No filename provided"}), 400

    model_path = MODELS_DIR / filename
    if not model_path.exists():
        return jsonify({"status": "error", "error": f"Not found: {filename}"}), 404

    mtype = detect_model_type(model_path)
    if mtype is None:
        return jsonify({"status": "error", "error": "Unknown model format"}), 400

    try:
        with engine_lock:
            _unload_engine()

            if mtype == MODEL_TYPE_TEXT:
                from engine import InferenceEngine
                engine = InferenceEngine(model_path)
            elif mtype == MODEL_TYPE_IMAGE:
                from image_engine import ImageEngine
                engine = ImageEngine(model_path, verbose=True)
            elif mtype == MODEL_TYPE_AUDIO:
                from audio_engine import AudioEngine
                engine = AudioEngine(model_path, verbose=True)
            elif mtype == MODEL_TYPE_VIDEO:
                from video_engine import VideoEngine
                engine = VideoEngine(model_path, verbose=True)

            engine_type = mtype

        caps = detect_capabilities(model_path, mtype)
        return jsonify({
            "status": "ok",
            "model": engine.metadata,
            "type": mtype,
            "capabilities": caps,
            "capability_labels": get_capability_labels(caps),
        })
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/models/delete", methods=["POST"])
def api_delete():
    global engine, engine_type
    data = request.json
    filename = data.get("filename")
    if not filename:
        return jsonify({"status": "error", "error": "No filename provided"}), 400

    model_path = MODELS_DIR / filename
    if not model_path.exists():
        return jsonify({"status": "error", "error": "Not found"}), 404

    with engine_lock:
        if engine and Path(engine.metadata["path"]) == model_path:
            _unload_engine()

    if model_path.is_file():
        model_path.unlink()
    elif model_path.is_dir():
        import shutil
        shutil.rmtree(model_path)

    return jsonify({"status": "ok"})


def _unload_engine():
    global engine, engine_type
    if engine is not None:
        if engine_type == MODEL_TYPE_TEXT and hasattr(engine, 'llm'):
            del engine.llm
        elif engine_type == MODEL_TYPE_IMAGE and hasattr(engine, 'pipe'):
            del engine.pipe
        elif engine_type == MODEL_TYPE_AUDIO and hasattr(engine, '_pipeline'):
            del engine._pipeline
        elif engine_type == MODEL_TYPE_VIDEO and hasattr(engine, 'pipe'):
            del engine.pipe
        engine = None
        engine_type = None
        import gc
        gc.collect()


# ===================== Text Chat API =====================

@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    if engine is None or engine_type != MODEL_TYPE_TEXT:
        return jsonify({"error": "No text model loaded"}), 503
    data = request.json
    messages = data.get("messages", [])
    max_tokens = data.get("max_tokens", DEFAULT_MAX_TOKENS)
    temperature = data.get("temperature", DEFAULT_TEMPERATURE)
    stream = data.get("stream", False)
    if stream:
        return _stream_response(messages, max_tokens, temperature)
    return jsonify(engine.chat(messages=messages, max_tokens=max_tokens, temperature=temperature))


def _stream_response(messages, max_tokens, temperature):
    def generate():
        for chunk in engine.chat(messages=messages, max_tokens=max_tokens, temperature=temperature, stream=True):
            yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"
    return Response(generate(), mimetype="text/event-stream")


@app.route("/v1/completions", methods=["POST"])
def completions():
    if engine is None or engine_type != MODEL_TYPE_TEXT:
        return jsonify({"error": "No text model loaded"}), 503
    data = request.json
    return jsonify(engine.complete(
        prompt=data.get("prompt", ""),
        max_tokens=data.get("max_tokens", DEFAULT_MAX_TOKENS),
        temperature=data.get("temperature", DEFAULT_TEMPERATURE),
    ))


# ===================== Image Generation API =====================

# Store for async generation results
_generation_jobs = {}

@app.route("/api/generate/image", methods=["POST"])
def generate_image():
    """Start image generation in background, return job_id."""
    if engine is None or engine_type != MODEL_TYPE_IMAGE:
        return jsonify({"error": "No image model loaded"}), 503
    data = request.json
    if not data.get("prompt"):
        return jsonify({"error": "No prompt provided"}), 400

    import uuid
    job_id = uuid.uuid4().hex[:8]
    _generation_jobs[job_id] = {"status": "generating"}

    def run_generation():
        try:
            result = engine.generate(
                prompt=data["prompt"],
                negative_prompt=data.get("negative_prompt", ""),
                steps=data.get("steps", DEFAULT_IMAGE_STEPS),
                width=data.get("width", DEFAULT_IMAGE_WIDTH),
                height=data.get("height", DEFAULT_IMAGE_HEIGHT),
                guidance_scale=data.get("guidance_scale", DEFAULT_IMAGE_CFG),
                seed=data.get("seed"),
            )
            _generation_jobs[job_id] = {"status": "ok", **result}
        except Exception as e:
            _generation_jobs[job_id] = {"status": "error", "error": str(e)}

    thread = threading.Thread(target=run_generation, daemon=True)
    thread.start()
    return jsonify({"status": "started", "job_id": job_id})


@app.route("/api/generate/image/status/<job_id>", methods=["GET"])
def image_status(job_id):
    """Poll for image generation result."""
    job = _generation_jobs.get(job_id)
    if not job:
        return jsonify({"status": "not_found"}), 404
    if job["status"] in ("ok", "error"):
        result = _generation_jobs.pop(job_id)
        return jsonify(result)
    return jsonify(job)


# ===================== Audio API =====================

@app.route("/api/generate/speech", methods=["POST"])
def generate_speech():
    """Text to speech."""
    if engine is None or engine_type != MODEL_TYPE_AUDIO:
        return jsonify({"error": "No audio model loaded"}), 503
    data = request.json
    if not data.get("text"):
        return jsonify({"error": "No text provided"}), 400
    try:
        result = engine.text_to_speech(data["text"])
        return jsonify({"status": "ok", **result})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/transcribe", methods=["POST"])
def transcribe_audio():
    """Speech to text."""
    if engine is None or engine_type != MODEL_TYPE_AUDIO:
        return jsonify({"error": "No audio model loaded"}), 503
    if "file" not in request.files:
        return jsonify({"error": "No audio file provided"}), 400

    file = request.files["file"]
    # Save temp file
    temp_path = OUTPUTS_DIR / f"temp_upload_{file.filename}"
    file.save(str(temp_path))

    try:
        result = engine.speech_to_text(str(temp_path))
        return jsonify({"status": "ok", **result})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500
    finally:
        temp_path.unlink(missing_ok=True)


# ===================== Video API =====================

@app.route("/api/generate/video", methods=["POST"])
def generate_video():
    if engine is None or engine_type != MODEL_TYPE_VIDEO:
        return jsonify({"error": "No video model loaded"}), 503
    data = request.json
    if not data.get("prompt"):
        return jsonify({"error": "No prompt provided"}), 400
    try:
        result = engine.generate(
            prompt=data["prompt"],
            negative_prompt=data.get("negative_prompt", ""),
            num_frames=data.get("num_frames", 16),
            steps=data.get("steps", 25),
            width=data.get("width", 256),
            height=data.get("height", 256),
            guidance_scale=data.get("guidance_scale", 7.5),
            seed=data.get("seed"),
        )
        return jsonify({"status": "ok", **result})
    except Exception as e:
        return jsonify({"status": "error", "error": str(e)}), 500


# ===================== Health =====================

@app.route("/health", methods=["GET"])
def health():
    if engine is None:
        return jsonify({"status": "no_model", "models_dir": str(MODELS_DIR)})
    meta = engine.metadata
    caps = meta.get("capabilities", detect_capabilities(Path(meta["path"]), engine_type))
    return jsonify({
        "status": "ok", "model": meta, "type": engine_type,
        "capabilities": caps, "capability_labels": get_capability_labels(caps),
    })


@app.route("/v1/models", methods=["GET"])
def list_models():
    return jsonify({"object": "list", "data": scan_models()})


def main():
    global AUTH_PASSWORD

    parser = argparse.ArgumentParser(description="Offline Models - Local AI (text + image + audio + video)")
    parser.add_argument("--model", "-m", help="Pre-load a model on startup")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", "-p", type=int, default=8000)
    parser.add_argument("--context", "-c", type=int, default=4096)
    parser.add_argument("--password", help="Set a password to protect the UI")
    args = parser.parse_args()

    if args.password:
        AUTH_PASSWORD = args.password

    # Detect GPU
    try:
        import torch
        if torch.cuda.is_available():
            gpu_name = torch.cuda.get_device_name(0)
            gpu_mem = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 1)
            print(f"  GPU detected: {gpu_name} ({gpu_mem} GB)")
        else:
            print("  No GPU detected, running on CPU")
    except ImportError:
        print("  No GPU detected, running on CPU")

    global engine, engine_type
    if args.model:
        model_path = Path(args.model)
        if not model_path.exists():
            model_path = MODELS_DIR / args.model
        mtype = detect_model_type(model_path)
        print(f"  Loading {mtype} model: {model_path}")
        if mtype == MODEL_TYPE_TEXT:
            from engine import InferenceEngine
            engine = InferenceEngine(model_path, n_ctx=args.context)
        elif mtype == MODEL_TYPE_IMAGE:
            from image_engine import ImageEngine
            engine = ImageEngine(model_path, verbose=True)
        elif mtype == MODEL_TYPE_AUDIO:
            from audio_engine import AudioEngine
            engine = AudioEngine(model_path, verbose=True)
        elif mtype == MODEL_TYPE_VIDEO:
            from video_engine import VideoEngine
            engine = VideoEngine(model_path, verbose=True)
        engine_type = mtype
        print("  Model loaded!")

    print(f"\n  Offline Models running at http://{args.host}:{args.port}")
    if AUTH_PASSWORD:
        print(f"  Password protected: YES")
    print(f"  Supports: text, image, audio, video\n")

    app.run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
