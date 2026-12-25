"""SQLite storage for face embeddings and visit history."""
import json
import sqlite3
from contextlib import closing
from datetime import datetime

import numpy as np

import config


def _connect():
    return sqlite3.connect(config.DB_PATH)


def init_db():
    with closing(_connect()) as conn, conn:
        conn.execute("""CREATE TABLE IF NOT EXISTS face_samples (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            embedding TEXT NOT NULL)""")
        conn.execute("""CREATE TABLE IF NOT EXISTS visits (
            name TEXT PRIMARY KEY,
            first_seen TEXT NOT NULL,
            last_seen TEXT NOT NULL,
            visit_count INTEGER NOT NULL)""")


def save_embeddings(name, embeddings):
    """Replace all samples for one person."""
    with closing(_connect()) as conn, conn:
        conn.execute("DELETE FROM face_samples WHERE name = ?", (name,))
        conn.executemany(
            "INSERT INTO face_samples (name, embedding) VALUES (?, ?)",
            [(name, json.dumps(np.asarray(e).tolist())) for e in embeddings])


def load_gallery():
    """Return {name: array of shape (samples, features)}."""
    with closing(_connect()) as conn:
        rows = conn.execute("SELECT name, embedding FROM face_samples").fetchall()
    gallery = {}
    for name, text in rows:
        gallery.setdefault(name, []).append(json.loads(text))
    return {name: np.array(v, dtype=np.float32) for name, v in gallery.items()}


def delete_person(name):
    with closing(_connect()) as conn, conn:
        removed = conn.execute("DELETE FROM face_samples WHERE name = ?", (name,)).rowcount
        conn.execute("DELETE FROM visits WHERE name = ?", (name,))
    return removed > 0


def record_visit(name, now=None):
    """Store a visit and return (total_visits, previous_visit_time or None)."""
    now = now or datetime.now()
    with closing(_connect()) as conn, conn:
        row = conn.execute(
            "SELECT visit_count, last_seen FROM visits WHERE name = ?", (name,)).fetchone()
        if row is None:
            conn.execute("INSERT INTO visits VALUES (?, ?, ?, 1)",
                         (name, now.isoformat(), now.isoformat()))
            return 1, None
        conn.execute("UPDATE visits SET last_seen = ?, visit_count = ? WHERE name = ?",
                     (now.isoformat(), row[0] + 1, name))
    return row[0] + 1, datetime.fromisoformat(row[1])
