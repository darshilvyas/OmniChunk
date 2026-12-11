from flask import Flask , render_template , request , jsonify,url_for,abort,send_from_directory
from werkzeug.utils import  secure_filename
from config import VIDEO_STORE_DIR
from ingestion_Pipeline import process_video, remove_video
from retrival_Pipeline import retrival_pipline
import threading
from pathlib import Path

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}

app = Flask(__name__)

pipeline_lock = threading.Lock()




def is_allowed_video(filename):
    return Path(filename).suffix.lower() in ALLOWED_EXTENSIONS


def list_stored_videos():
    if not VIDEO_STORE_DIR.exists():
        return []

    files = [p
        for p in VIDEO_STORE_DIR.iterdir()
        if p.is_file() and is_allowed_video(p.name)
    ]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)

    return [
        {
            "filename": p.name,
            "video_url": url_for("serve_video", filename=p.name),
            "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
        }
        for p in files
    ]


@app.route("/")
def index():
    return render_template(r"index.html")

@app.route("/api/videos", methods=["GET"])
def api_videos():
    return jsonify({"videos": list_stored_videos()})


@app.route("/api/videos/<path:filename>", methods=["DELETE"])
def delete_video(filename: str):
    safe_name = Path(filename).name
    if not safe_name or not is_allowed_video(safe_name):
        return jsonify({"error": "Invalid video filename."}), 400

    target = VIDEO_STORE_DIR / safe_name
    vid_id = request.args.get("vid_id") or None
    if not target.is_file() and not vid_id:
        return jsonify({"error": "Video not found."}), 404

    try:
        with pipeline_lock:
            removed_file = remove_video(str(target), vid_id=vid_id)
    except PermissionError:
        return jsonify({"error": "Video file is currently in use. Pause playback and try again."}), 409
    except OSError as exc:
        return jsonify({"error": f"Failed to delete video: {exc}"}), 500

    return jsonify({"deleted": safe_name, "removed_file": removed_file})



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



@app.route("/api/search", methods=["GET"])
def api_search():
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"query": "", "results": []})

    with pipeline_lock:
        raw_results = retrival_pipline(query)

    results = []
    for item in raw_results:
        if not item:
            continue

        video_path = Path(item["video_path"])
        filename = video_path.name
        stored_file = VIDEO_STORE_DIR / filename
        available = stored_file.is_file()

        results.append(
            {
                "vid_id": item["vid_id"],
                "filename": filename,
                "video_url": url_for("serve_video", filename=filename) if available else None,
                "available": available,
                "sec": int(item["sec"]),
                "chunk_start": int(item["chunk_start"]),
                "chunk_end": int(item["chunk_end"]),
                "rrf_score": round(float(item["rrf_score"]), 4),
                "frame_score": round(float(item["frame_score"]), 4),
            }
        )

    return jsonify({"query": query, "results": results})

@app.route("/videos/<path:filename>", methods=["GET"])
def serve_video(filename: str):
    safe_name = Path(filename).name
    target = VIDEO_STORE_DIR / safe_name
    if not target.is_file() or not is_allowed_video(safe_name):
        abort(404)
    return send_from_directory(VIDEO_STORE_DIR, safe_name, conditional=True)

if __name__ == "__main__":
   app.run(host="127.0.0.1", port=5000, debug=True, use_reloader=False, threaded=True)
  