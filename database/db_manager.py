import sqlite3
import numpy as np
import json
from datetime import datetime

DB_PATH = "database/smart_door.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    
    # Table for known visitors
    c.execute('''CREATE TABLE IF NOT EXISTS known_visitors (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        embedding TEXT NOT NULL
    )''')
    
    # Table for visit history
    c.execute('''CREATE TABLE IF NOT EXISTS visit_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        visitor_label TEXT NOT NULL,
        first_seen TEXT,
        last_seen TEXT,
        visit_count INTEGER DEFAULT 1
    )''')
    
    conn.commit()
    conn.close()

def save_known_visitor(name, embedding):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO known_visitors (name, embedding) VALUES (?, ?)",
              (name, json.dumps(embedding.tolist())))
    conn.commit()
    conn.close()

def get_all_known_visitors():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT name, embedding FROM known_visitors")
    rows = c.fetchall()
    conn.close()
    return [(row[0], np.array(json.loads(row[1]))) for row in rows]

def update_visit_history(label):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    now = datetime.now().strftime("%B %d, %Y")
    c.execute("SELECT id, visit_count FROM visit_history WHERE visitor_label = ?", (label,))
    row = c.fetchone()
    if row:
        c.execute("UPDATE visit_history SET last_seen = ?, visit_count = ? WHERE id = ?",
                  (now, row[1] + 1, row[0]))
    else:
        c.execute("INSERT INTO visit_history (visitor_label, first_seen, last_seen, visit_count) VALUES (?, ?, ?, 1)",
                  (label, now, now))
    conn.commit()
    conn.close()

def get_visit_history(label):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT visit_count, last_seen FROM visit_history WHERE visitor_label = ?", (label,))
    row = c.fetchone()
    conn.close()
    return row  # returns (count, last_seen) or None

def save_multiple_embeddings(name, embeddings):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM known_visitors WHERE name = ?", (name,))
    for emb in embeddings:
        c.execute(
            "INSERT INTO known_visitors (name, embedding) VALUES (?, ?)",
            (name, json.dumps(emb.tolist()))
        )
    conn.commit()
    conn.close()

def name_exists(name):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM known_visitors WHERE name = ?", (name,))
    count = c.fetchone()[0]
    conn.close()
    return count > 0

def save_multiple_embeddings(name, embeddings):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM known_visitors WHERE name = ?", (name,))
    for emb in embeddings:
        c.execute(
            "INSERT INTO known_visitors (name, embedding) VALUES (?, ?)",
            (name, json.dumps(emb.tolist()))
        )
    conn.commit()
    conn.close()

def name_exists(name):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM known_visitors WHERE name = ?", (name,))
    count = c.fetchone()[0]
    conn.close()
    return count > 0