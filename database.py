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
            confidence  REAL NOT NULL,
            affected_pct REAL NOT NULL,
            treatments  TEXT NOT NULL,
            image_b64   TEXT,
            gradcam_b64 TEXT,
            notes       TEXT,
            created_at  TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS plants (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            plant_id    TEXT UNIQUE NOT NULL,
            plant_name  TEXT NOT NULL,
            species     TEXT,
            location    TEXT,
            created_at  TEXT DEFAULT (datetime('now'))
        );

        CREATE TABLE IF NOT EXISTS chat_history (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id  TEXT NOT NULL,
            role        TEXT NOT NULL,
            message     TEXT NOT NULL,
            created_at  TEXT DEFAULT (datetime('now'))
        );
    """)
    conn.commit()
    conn.close()
    print("[DB] Database initialised at", DB_PATH)


def save_scan(plant_id, plant_name, result, image_b64=None, gradcam_b64=None, notes=""):
    """Save a scan result to the database."""
    conn = get_connection()

    # Ensure plant exists
    conn.execute("""
        INSERT OR IGNORE INTO plants (plant_id, plant_name)
        VALUES (?, ?)
    """, (plant_id, plant_name))

    # Save scan
    conn.execute("""
        INSERT INTO scans
            (plant_id, plant_name, scan_date, stress_type, severity,
             confidence, affected_pct, treatments, image_b64, gradcam_b64, notes)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        plant_id,
        plant_name,
        datetime.now().strftime("%Y-%m-%d %H:%M"),
        result["stress_type"],
        result["severity"],
        result["confidence"],
        result["affected_percentage"],
        json.dumps(result.get("treatments", [])),
        image_b64,
        gradcam_b64,
        notes
    ))
    conn.commit()
    conn.close()


def get_plant_timeline(plant_id):
    """Get full scan history for a plant — sorted oldest to newest."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT id, scan_date, stress_type, severity, confidence,
               affected_pct, treatments, gradcam_b64, notes
        FROM scans
        WHERE plant_id = ?
        ORDER BY created_at ASC
    """, (plant_id,)).fetchall()
    conn.close()

    timeline = []
    for r in rows:
        timeline.append({
            "id":           r["id"],
            "scan_date":    r["scan_date"],
            "stress_type":  r["stress_type"],
            "severity":     r["severity"],
            "confidence":   r["confidence"],
            "affected_pct": r["affected_pct"],
            "treatments":   json.loads(r["treatments"]),
            "gradcam_b64":  r["gradcam_b64"],
            "notes":        r["notes"],
        })
    return timeline


def get_all_plants():
    """Get list of all tracked plants."""
    conn = get_connection()
    rows = conn.execute("""
        SELECT p.plant_id, p.plant_name, p.species, p.location,
               COUNT(s.id) as scan_count,
               MAX(s.scan_date) as last_scan,
               s.stress_type as last_stress,
               s.severity as last_severity
        FROM plants p
        LEFT JOIN scans s ON p.plant_id = s.plant_id
        GROUP BY p.plant_id
        ORDER BY last_scan DESC
    """).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def save_chat_message(session_id, role, message):
    conn = get_connection()
    conn.execute(
        "INSERT INTO chat_history (session_id, role, message) VALUES (?,?,?)",
        (session_id, role, message)
    )
    conn.commit()
    conn.close()


def get_chat_history(session_id, limit=20):
    conn = get_connection()
    rows = conn.execute("""
        SELECT role, message FROM chat_history
        WHERE session_id = ?
        ORDER BY created_at DESC LIMIT ?
    """, (session_id, limit)).fetchall()
    conn.close()
    return [{"role": r["role"], "message": r["message"]} for r in reversed(rows)]
