import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional


@dataclass
class Reminder:
    id: int
    user_id: str
    content: str
    remind_at: datetime
    repeat: str  # "none" | "daily" | "weekly"


class ReminderStore:
    """使用 SQLite 儲存與管理定時提醒（支援單次與每日/每週重複）。"""

    def __init__(self, db_path: str = "reminders.db") -> None:
        self.db_path = db_path
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS reminders (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    remind_at TEXT NOT NULL,
                    repeat TEXT NOT NULL DEFAULT 'none',
                    active INTEGER NOT NULL DEFAULT 1
                )
                """
            )
            conn.commit()

    def add(
        self,
        user_id: str,
        content: str,
        remind_at: datetime,
        repeat: str = "none",
    ) -> int:
        if repeat not in {"none", "daily", "weekly"}:
            repeat = "none"
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO reminders (user_id, content, remind_at, repeat, active)
                VALUES (?, ?, ?, ?, 1)
                """,
                (user_id, content, remind_at.isoformat(timespec="seconds"), repeat),
            )
            conn.commit()
            return int(cur.lastrowid)

    def list_by_user(self, user_id: str) -> List[Reminder]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, user_id, content, remind_at, repeat
                FROM reminders
                WHERE user_id = ? AND active = 1
                ORDER BY remind_at ASC
                """,
                (user_id,),
            ).fetchall()
        return [
            Reminder(
                id=r[0],
                user_id=r[1],
                content=r[2],
                remind_at=datetime.fromisoformat(r[3]),
                repeat=r[4],
            )
            for r in rows
        ]

    def cancel(self, user_id: str, reminder_id: int) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE reminders
                SET active = 0
                WHERE id = ? AND user_id = ? AND active = 1
                """,
                (reminder_id, user_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def pop_due_reminders(self, now: Optional[datetime] = None) -> List[Reminder]:
        """取得所有已到期的提醒；若為重複提醒則自動排入下一次，單次則標記為已完成。"""
        current = now or datetime.now()
        now_str = current.isoformat(timespec="seconds")

        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, user_id, content, remind_at, repeat
                FROM reminders
                WHERE active = 1 AND remind_at <= ?
                ORDER BY remind_at ASC
                """,
                (now_str,),
            ).fetchall()

            due: List[Reminder] = []
            for r_id, user_id, content, remind_at_str, repeat in rows:
                remind_dt = datetime.fromisoformat(remind_at_str)
                due.append(
                    Reminder(
                        id=r_id,
                        user_id=user_id,
                        content=content,
                        remind_at=remind_dt,
                        repeat=repeat,
                    )
                )
                if repeat == "daily":
                    next_dt = remind_dt + timedelta(days=1)
                    while next_dt <= current:
                        next_dt += timedelta(days=1)
                    conn.execute(
                        "UPDATE reminders SET remind_at = ? WHERE id = ?",
                        (next_dt.isoformat(timespec="seconds"), r_id),
                    )
                elif repeat == "weekly":
                    next_dt = remind_dt + timedelta(weeks=1)
                    while next_dt <= current:
                        next_dt += timedelta(weeks=1)
                    conn.execute(
                        "UPDATE reminders SET remind_at = ? WHERE id = ?",
                        (next_dt.isoformat(timespec="seconds"), r_id),
                    )
                else:
                    conn.execute(
                        "UPDATE reminders SET active = 0 WHERE id = ?",
                        (r_id,),
                    )
            conn.commit()
        return due
