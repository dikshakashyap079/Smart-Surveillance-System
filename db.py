import sqlite3, time

DB_PATH = "events.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
    CREATE TABLE IF NOT EXISTS events(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        event_type TEXT,
        frame INTEGER,
        clip TEXT,
        ts INTEGER
    )
    """)
    conn.commit()
    conn.close()

def log_event(event_type, frame, clip):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("INSERT INTO events (event_type, frame, clip, ts) VALUES (?, ?, ?, ?)",
              (event_type, frame, clip, int(time.time())))
    conn.commit()
    conn.close()
