# فایل database.py - مدیریت پایگاه داده SQLite برای ذخیره نتایج ارزیابی
# این فایل مسئول ساخت جدول، ثبت رکوردها و خواندن تاریخچه اجراهاست

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime
from typing import Any


# دریافت مسیر پایگاه داده از متغیر محیطی یا مقدار پیش‌فرض
# اگر پوشه والد وجود نداشته باشد، آن را می‌سازد
def get_db_path() -> str:
    path = os.getenv("SQLITE_DB_PATH", "data/evaluations.db")
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    return path


# ساخت پایگاه داده و جدول evaluation_runs اگر وجود نداشته باشد
# این تابع idempotent است - یعنی چند بار فراخوانی آن مشکلی ایجاد نمی‌کند
def init_db(db_path: str | None = None) -> str:
    path = db_path or get_db_path()
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with sqlite3.connect(path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS evaluation_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                source_name TEXT,
                paper_title TEXT,
                llm_provider TEXT,
                llm_model TEXT,
                iterations INTEGER,
                papers_found INTEGER,
                chunk_count INTEGER,
                critic_score INTEGER,
                adjusted_score INTEGER,
                final_decision TEXT,
                total_duration_sec REAL,
                saved_file_path TEXT,
                events_json TEXT
            )
            """
        )
        conn.commit()
    return path


# ثبت یک رکورد جدید از اجرای سامانه در پایگاه داده
# تمام اطلاعات مربوط به یک اجرا (امتیازها، مدت زمان، رویدادها و...) ذخیره می‌شود
# مقدار برگشتی، id رکورد جدید است
def save_run_record(record: dict[str, Any], db_path: str | None = None) -> int:
    path = init_db(db_path)
    with sqlite3.connect(path) as conn:
        cur = conn.execute(
            """
            INSERT INTO evaluation_runs (
                timestamp, source_name, paper_title, llm_provider, llm_model,
                iterations, papers_found, chunk_count, critic_score, adjusted_score,
                final_decision, total_duration_sec, saved_file_path, events_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                record.get("source_name", "manual_input"),
                record.get("paper_title", "Untitled Paper"),
                record.get("llm_provider", "ollama"),  # تغییر از gemini به ollama
                record.get("llm_model", ""),
                int(record.get("iterations", 1)),
                int(record.get("papers_found", 0)),
                int(record.get("chunk_count", 0)),
                int(record.get("critic_score", 0)),
                int(record.get("adjusted_score", record.get("critic_score", 0))),
                record.get("final_decision", "APPROVE"),
                float(record.get("total_duration_sec", 0.0)),
                record.get("saved_file_path", ""),
                json.dumps(record.get("events", []), ensure_ascii=False),
            ),
        )
        conn.commit()
        return int(cur.lastrowid)


# خواندن آخرین اجراهای ثبت‌شده از پایگاه داده
# به صورت پیش‌فرض 20 رکورد آخر را برمی‌گرداند (جدیدترین اول)
# این تابع در رابط کاربری Streamlit برای نمایش تاریخچه استفاده می‌شود
def fetch_recent_runs(limit: int = 20, db_path: str | None = None) -> list[dict[str, Any]]:
    path = init_db(db_path)
    with sqlite3.connect(path) as conn:
        # استفاده از row_factory برای تبدیل خودکار ردیف‌ها به دیکشنری
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, timestamp, source_name, paper_title, llm_provider, llm_model,
                   iterations, papers_found, chunk_count, critic_score, adjusted_score,
                   final_decision, total_duration_sec, saved_file_path
            FROM evaluation_runs
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]