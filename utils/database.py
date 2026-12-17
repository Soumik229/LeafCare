
import sqlite3
import pandas as pd

from pathlib import Path
from datetime import datetime


DB_PATH = (
    Path(__file__).resolve().parent.parent
    / "leafcare.db"
)


def init_db():

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            CREATE TABLE IF NOT EXISTS records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                plant_id TEXT NOT NULL,
                disease TEXT NOT NULL,
                severity REAL NOT NULL,
                confidence REAL NOT NULL,
                recorded_at TEXT NOT NULL
            )
        """)


def save_record(
    plant_id,
    disease,
    severity,
    confidence
):

    with sqlite3.connect(DB_PATH) as conn:

        conn.execute("""
            INSERT INTO records (
                plant_id,
                disease,
                severity,
                confidence,
                recorded_at
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            plant_id,
            disease,
            severity,
            confidence,
            datetime.now().isoformat(
                timespec="seconds"
            )
        ))


def get_history(plant_id):

    with sqlite3.connect(DB_PATH) as conn:

        df = pd.read_sql_query("""
            SELECT * FROM records
            WHERE plant_id = ?
            ORDER BY recorded_at, id
        """, conn, params=(plant_id,))

    return df


def get_all_records():

    with sqlite3.connect(DB_PATH) as conn:

        df = pd.read_sql_query("""
            SELECT * FROM records
            ORDER BY recorded_at DESC, id DESC
        """, conn)

    return df
