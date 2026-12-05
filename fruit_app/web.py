import json
import re
import secrets
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from flask import Flask, Response, abort, g, redirect, render_template, request, url_for

from .detection import (DEFAULT_DUPLICATE_OVERLAP, DEMO_CLASSES, ROOT, RUSSIAN, VISIBLE, Config,
                        Detector, InvalidPhoto, ModelError, decode_photo, preview_bytes,
                        selection, suppress_duplicates)
from .nutrition import estimate_nutrition


def create_app(detector=None, database=None, *, demo=False, secure_cookie=False):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024
    if detector is None:
        detector = Detector(Config.read(ROOT / "detector.json", demo), demo)
    if database is None:
        database = ROOT / "instance" / "scenes.sqlite3"
    database = Path(database)
    database.parent.mkdir(parents=True, exist_ok=True)

    def db():
        if "db" not in g:
            g.db = sqlite3.connect(database, timeout=15)
            g.db.row_factory = sqlite3.Row
        return g.db

    @app.teardown_appcontext
    def close_db(_error):
        connection = g.pop("db", None)
        if connection is not None:
            connection.close()

    with app.app_context(), db() as connection:
        connection.executescript("""
            CREATE TABLE IF NOT EXISTS scenes (
                id TEXT PRIMARY KEY, owner TEXT NOT NULL, created_at TEXT NOT NULL,
                saved_at TEXT, filename TEXT NOT NULL, image BLOB NOT NULL, result TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS scene_history ON scenes(owner, saved_at);
            DELETE FROM scenes WHERE saved_at IS NULL AND created_at < strftime('%Y-%m-%dT%H:%M:%S','now','-1 day');
        """)

    @app.before_request
    def identify_browser():
        if request.method == "POST" and request.headers.get("Sec-Fetch-Site") == "cross-site":
            abort(403)
        cookie = request.cookies.get("fruit_browser", "")
        g.new_owner = re.fullmatch(r"[a-f0-9]{64}", cookie) is None
        g.owner = secrets.token_hex(32) if g.new_owner else cookie

    @app.after_request
    def set_browser_cookie(response):
        if getattr(g, "new_owner", False):
            response.set_cookie("fruit_browser", g.owner, max_age=365 * 86400,
                                httponly=True, samesite="Lax", secure=secure_cookie)
        if request.endpoint != "static":
            response.headers["Cache-Control"] = "private, no-store"
        return response

    @app.context_processor
    def common():
        return {"russian": RUSSIAN, "demo": detector.demo}

    def scene_row(scene_id, columns):
        row = db().execute(f"SELECT {columns} FROM scenes WHERE id=? AND owner=?",
                           (scene_id, g.owner)).fetchone()
        if row is None:
            abort(404)
        return row

    def export_record(row):
        result = json.loads(row["result"])
        if "duplicate_overlap" not in result["model"]:
            # Применяем правило к прежним рамкам без повторного запуска модели.
            filtered = suppress_duplicates(result["objects"], DEFAULT_DUPLICATE_OVERLAP)
            result["objects"], result["counts"] = selection(filtered, result["counts"])
            result["model"]["duplicate_overlap"] = DEFAULT_DUPLICATE_OVERLAP
            result["nutrition"] = estimate_nutrition(result["counts"])
        if "nutrition" not in result:
            result["nutrition"] = estimate_nutrition(result["counts"])
        return {"id": row["id"], "filename": row["filename"], "created_at": row["created_at"],
                "saved_at": row["saved_at"], "image_url": url_for("photo", scene_id=row["id"]),
                **result}

    @app.get("/")
    def index():
        return render_template("upload.html")

    @app.errorhandler(413)
    def too_large(_error):
        return render_template("upload.html", error="Размер запроса превышает 20 МБ. Уменьшите фото."), 413

    @app.post("/detect")
    def detect():
        upload = request.files.get("photo")
        if upload is None or not upload.filename:
            return render_template("upload.html", error="Выберите фотографию JPEG или PNG."), 400
        try:
            image = decode_photo(upload.stream)
            raw = detector.predict(image)
        except InvalidPhoto as exc:
            return render_template("upload.html", error=str(exc)), 400
        except ModelError as exc:
            return render_template("upload.html", error=str(exc)), 503
        classes = DEMO_CLASSES if detector.demo else VISIBLE
        objects, counts = selection(raw, classes)
        result = {"width": image.width, "height": image.height, "objects": objects,
                  "counts": counts, "model": detector.metadata, "nutrition": estimate_nutrition(counts)}
        scene_id = uuid4().hex
        filename = upload.filename.replace(chr(92), "/").rsplit("/", 1)[-1][:255]
        preview = preview_bytes(image)
        detected_at = datetime.now(timezone.utc).isoformat()
        with db() as connection:
            connection.execute("DELETE FROM scenes WHERE saved_at IS NULL AND "
                               "created_at < strftime('%Y-%m-%dT%H:%M:%S','now','-1 day')")
            connection.execute("INSERT INTO scenes VALUES (?,?,?,?,?,?,?)",
                               (scene_id, g.owner, detected_at, detected_at,
                                filename, preview, json.dumps(result, ensure_ascii=False)))
        return redirect(url_for("scene", scene_id=scene_id), code=303)

    @app.get("/scenes/<scene_id>")
    def scene(scene_id):
        record = export_record(scene_row(scene_id, "id,filename,created_at,saved_at,result"))
        return render_template("result.html", scene=record)

    @app.get("/scenes/<scene_id>/photo")
    def photo(scene_id):
        return Response(scene_row(scene_id, "image")["image"], mimetype="image/jpeg")

    @app.post("/scenes/<scene_id>/save")
    def save(scene_id):
        scene_row(scene_id, "id")
        with db() as connection:
            connection.execute("UPDATE scenes SET saved_at=COALESCE(saved_at,?) WHERE id=? AND owner=?",
                               (datetime.now(timezone.utc).isoformat(), scene_id, g.owner))
        return redirect(url_for("scene", scene_id=scene_id), code=303)

    @app.get("/history")
    def history():
        records = db().execute("SELECT id,filename,saved_at FROM scenes WHERE owner=? AND "
                               "saved_at IS NOT NULL ORDER BY saved_at DESC", (g.owner,)).fetchall()
        return render_template("history.html", records=records)

    @app.get("/export")
    @app.get("/scenes/<scene_id>/export")
    def export(scene_id=None):
        columns = "id,filename,created_at,saved_at,result"
        if scene_id is None:
            rows = db().execute(f"SELECT {columns} FROM scenes WHERE owner=? AND saved_at IS NOT NULL "
                                "ORDER BY saved_at DESC", (g.owner,))
            data = [export_record(row) for row in rows]
        else:
            row = scene_row(scene_id, columns)
            if not row["saved_at"]:
                abort(404)
            data = export_record(row)
        filename = f"fruit-{scene_id or 'history'}.json"
        return Response(json.dumps(data, ensure_ascii=False, indent=2), mimetype="application/json",
                        headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    return app
