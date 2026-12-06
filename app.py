from flask import Flask , render_template , request , jsonify,url_for
from werkzeug.utils import  secure_filename
from config import VIDEO_STORE_DIR
from ingestion_Pipeline import process_video
from retrival_Pipeline import retrival_pipline
import threading
from pathlib import Path

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}

app = Flask(__name__)

pipeline_lock = threading.Lock()




def is_allowed_video(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


@app.route("/")
def index():
    return render_template(r"index.html")




@app.route("/upload", methods=["POST"])
def upload_video():
    files = request.files.getlist("video") or request.files.getlist("videos")
    valid_files = [f for f in files if f and f.filename]
    if not valid_files:
        return jsonify({"error": "No video file provided."}), 400

    uploaded = []
    errors = []

    for file in valid_files:
        filename = secure_filename(file.filename)
        if not filename or not is_allowed_video(filename):
            errors.append(f"Unsupported file: {file.filename}")
            continue

        save_path = VIDEO_STORE_DIR / filename
        file.save(save_path)

        with pipeline_lock:
            process_video(str(save_path))

        uploaded.append(
            {
                "filename": filename,
                "video_url": url_for("serve_video", filename=filename),
                "size_mb": round(save_path.stat().st_size / (1024 * 1024), 2),
            }
        )

    if not uploaded:
        return jsonify({"error": "; ".join(errors) or "Upload failed."}), 400

    return jsonify({"uploaded": uploaded,"errors": errors})


if __name__ == "__main__":
    app.run(debug=True)