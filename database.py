"""
PhytoSense AI v2 — Database Module
Stores scan history for disease progression timeline.
Uses SQLite — no external database needed.
"""

import sqlite3
import json
import os
from datetime import datetime
from pathlib import Path

DB_PATH = Path(__file__).parent / "phytosense.db"


def get_connection():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """Create tables if they don't exist."""
    conn = get_connection()
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS scans (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            plant_id    TEXT NOT NULL,
            plant_name  TEXT NOT NULL,
            scan_date   TEXT NOT NULL,
            stress_type TEXT NOT NULL,
            severity    TEXT NOT NULL,
