"""Open SQLite connections and initialize the review and inference schema."""
from contextlib import contextmanager
import sqlite3

from .data_prep import RESULTS

DB = RESULTS / "detections.sqlite"
SCHEMA = """
CREATE TABLE IF NOT EXISTS images (
    id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, split TEXT NOT NULL,
    width INTEGER NOT NULL, height INTEGER NOT NULL, brightness REAL NOT NULL, blur REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY, image_id INTEGER NOT NULL REFERENCES images(id), size INTEGER NOT NULL,
    cls INTEGER NOT NULL, confidence REAL NOT NULL,
    x1 REAL NOT NULL, y1 REAL NOT NULL, x2 REAL NOT NULL, y2 REAL NOT NULL,
    score INTEGER, reasons TEXT
);
CREATE INDEX IF NOT EXISTS detections_image_size ON detections(image_id, size);
CREATE TABLE IF NOT EXISTS reviews (
    detection_id INTEGER PRIMARY KEY REFERENCES detections(id),
    decision TEXT NOT NULL, replacement INTEGER, reviewed_at TEXT NOT NULL
);
"""


@contextmanager
def connect(path=None):
    connection = sqlite3.connect(path or DB, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    try:
        with connection:
            yield connection
    finally:
        connection.close()


def initialize(path=None):
    with connect(path) as connection:
        connection.executescript(SCHEMA)
