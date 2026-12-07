"""Serve the local review queue, validated decisions, CSV export, and reports."""
import csv
import io
import json
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, model_validator

from .data_prep import CLASSES, DATA, RESULTS, ROOT
from .db import connect, initialize
from .detect import PRIMARY
from .qa_rules import REVIEW_BUDGET, budget_count

WEB = ROOT / "web"


class Review(BaseModel):
    decision: Literal["accept", "reject", "relabel"]
    replacement: int | None = Field(default=None, ge=0, lt=len(CLASSES))

    @model_validator(mode="after")
    def check_replacement(self):
        if (self.decision == "relabel") != (self.replacement is not None):
            raise ValueError("A replacement class is required only for relabel.")
        return self


def create_app(db=None, data=DATA, results=RESULTS):
    @asynccontextmanager
    async def lifespan(_app):
        initialize(db)
        yield

    app = FastAPI(title="Detection QA", lifespan=lifespan)
    app.mount("/assets", StaticFiles(directory=WEB), name="assets")

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(WEB / "index.html")

    @app.get("/reports", include_in_schema=False)
    def reports():
        return FileResponse(WEB / "reports.html")

    @app.get("/api/queue")
    def queue(
        split: Literal["val", "new_streets"] = "val",
        scope: Literal["budget", "flagged"] = "budget",
    ):
        with connect(db) as connection:
            params = (split, PRIMARY)
            limit = -1
            if scope == "budget":
                total = connection.execute(
                    """SELECT COUNT(*) FROM detections d JOIN images i ON i.id=d.image_id
                       WHERE i.split=? AND d.size=?""", params
                ).fetchone()[0]
                limit = budget_count(total, REVIEW_BUDGET)
            queue_sql = """WITH queue AS (
                SELECT d.*, i.width, i.height FROM detections d JOIN images i ON i.id=d.image_id
                WHERE i.split=? AND d.size=? AND d.score>0
                ORDER BY d.score DESC, d.confidence, d.id LIMIT ?
            )"""
            counts = connection.execute(queue_sql + """
                SELECT COUNT(*) AS flagged, COUNT(r.detection_id) AS reviewed
                FROM queue q LEFT JOIN reviews r ON r.detection_id=q.id
            """, (*params, limit)).fetchone()
            item = connection.execute(
                queue_sql + """SELECT q.* FROM queue q LEFT JOIN reviews r ON r.detection_id=q.id
                               WHERE r.detection_id IS NULL
                               ORDER BY q.score DESC, q.confidence, q.id LIMIT 1""",
                (*params, limit),
            ).fetchone()
            if item is None:
                return {**dict(counts), "item": None}
            boxes = connection.execute(
                "SELECT * FROM detections WHERE image_id=? ORDER BY size, id", (item["image_id"],)
            ).fetchall()
            payload = {**dict(item), "reasons": json.loads(item["reasons"]), "boxes": [dict(b) for b in boxes]}
            return {**dict(counts), "item": payload}

    @app.get("/api/image/{image_id}")
    def image(image_id: int):
        with connect(db) as connection:
            item = connection.execute("SELECT path FROM images WHERE id=?", (image_id,)).fetchone()
        if item is None:
            raise HTTPException(404, "Image not found")
        directory = (data / "images").resolve()
        path = (directory / item["path"]).resolve()
        if not path.is_relative_to(directory) or not path.is_file():
            raise HTTPException(404, "Image not found")
        return FileResponse(path)

    @app.put("/api/review/{detection_id}")
    def review(detection_id: int, review: Review):
        with connect(db) as connection:
            item = connection.execute(
                "SELECT cls FROM detections WHERE id=? AND size=? AND score>0", (detection_id, PRIMARY)
            ).fetchone()
            if item is None:
                raise HTTPException(404, "Flagged detection not found")
            if review.replacement == item["cls"]:
                raise HTTPException(422, "Pick a different class.")
            connection.execute(
                """INSERT INTO reviews(detection_id,decision,replacement,reviewed_at)
                   VALUES (?,?,?,strftime('%Y-%m-%dT%H:%M:%fZ','now'))
                   ON CONFLICT(detection_id) DO UPDATE SET decision=excluded.decision,
                   replacement=excluded.replacement, reviewed_at=excluded.reviewed_at""",
                (detection_id, review.decision, review.replacement),
            )
        return {"saved": True}

    @app.get("/api/reviews.csv")
    def export():
        fields = ("id", "path", "split", "class", "confidence", "x1", "y1", "x2", "y2",
                  "reasons", "decision", "replacement", "reviewed_at")
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(fields)
        with connect(db) as connection:
            for row in connection.execute(
                """SELECT d.id,i.path,i.split,d.cls,d.confidence,d.x1,d.y1,d.x2,d.y2,
                          d.reasons,r.decision,r.replacement,r.reviewed_at
                   FROM reviews r JOIN detections d ON d.id=r.detection_id
                   JOIN images i ON i.id=d.image_id ORDER BY d.id"""
            ):
                values = list(row)
                values[3] = CLASSES[row["cls"]]
                values[11] = CLASSES[row["replacement"]] if row["replacement"] is not None else ""
                writer.writerow(values)
        return Response(output.getvalue(), media_type="text/csv", headers={
            "Content-Disposition": 'attachment; filename="reviews.csv"'
        })

    @app.get("/api/report/{name}", response_model=None)
    def report(name: Literal["metrics", "qa", "drift", "boston311", "flagging_curve"]):
        path = results / (f"{name}.png" if name == "flagging_curve" else f"{name}.json")
        if not path.is_file():
            raise HTTPException(404, "Run the corresponding pipeline step to generate this report.")
        return FileResponse(path)

    return app


app = create_app()
