"""Flask web app: enrol and log in with your voice from the browser.

Run with ``python -m voiceauth.server`` and open http://localhost:5000.
Recordings are sent from the browser (webm/ogg) and converted with ffmpeg.
Models are stored in ``models/`` on the server; only the similarity score is
returned to the client.
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from .audio import AudioError, load_audio
from .verifier import MIN_ENROLMENT_SAMPLES, SpeakerModel, enrol, verify

MODEL_DIR = Path("models")
USERNAME_RE = re.compile(r"^[a-zA-Z0-9_-]{3,32}$")

# In-memory buffer of recordings for users still enrolling
_pending: dict[str, list] = {}


def create_app(model_dir: Path = MODEL_DIR) -> Flask:
    app = Flask(__name__)
    app.config["MODEL_DIR"] = model_dir
    app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024

    def read_clip():
        if "audio" not in request.files:
            raise AudioError("no audio uploaded")
        upload = request.files["audio"]
        suffix = Path(upload.filename or "clip.webm").suffix or ".webm"
        with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
            upload.save(tmp.name)
            return load_audio(tmp.name)

    @app.get("/")
    def index():
        return render_template("index.html", min_samples=MIN_ENROLMENT_SAMPLES)

    @app.get("/api/users/<username>")
    def user_status(username):
        if not USERNAME_RE.match(username):
            return jsonify({"error": "invalid username"}), 400
        enrolled = (model_dir / f"{username}.json").exists()
        return jsonify({"enrolled": enrolled, "pending": len(_pending.get(username, []))})

    @app.post("/api/enrol")
    def api_enrol():
        username = request.form.get("username", "")
        if not USERNAME_RE.match(username):
            return jsonify({"error": "username must be 3-32 letters, digits, - or _"}), 400
        if (model_dir / f"{username}.json").exists():
            return jsonify({"error": "this user is already enrolled"}), 409
        try:
            clip = read_clip()
        except AudioError as exc:
            return jsonify({"error": str(exc)}), 400
        clips = _pending.setdefault(username, [])
        clips.append(clip)
        if len(clips) < MIN_ENROLMENT_SAMPLES:
            return jsonify({"recorded": len(clips), "needed": MIN_ENROLMENT_SAMPLES, "done": False})
        model = enrol(username, clips)
        model.save(model_dir)
        del _pending[username]
        return jsonify({"recorded": len(clips), "needed": MIN_ENROLMENT_SAMPLES, "done": True})

    @app.post("/api/verify")
    def api_verify():
        username = request.form.get("username", "")
        if not USERNAME_RE.match(username):
            return jsonify({"error": "invalid username"}), 400
        path = model_dir / f"{username}.json"
        if not path.exists():
            return jsonify({"error": "unknown user"}), 404
        try:
            clip = read_clip()
        except AudioError as exc:
            return jsonify({"error": str(exc)}), 400
        accepted, score = verify(SpeakerModel.load(path), clip)
        return jsonify({"accepted": accepted, "score": round(score, 4)}), (200 if accepted else 401)

    @app.errorhandler(413)
    def too_large(_):
        return jsonify({"error": "recording too large (max 8 MB)"}), 413

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=5000, debug=True)
