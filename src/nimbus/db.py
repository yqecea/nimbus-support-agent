"""SQLite account store seeded from data/accounts.json."""

from __future__ import annotations

import json
import sqlite3
import uuid
from datetime import date
from pathlib import Path

from .config import DATA_DIR

ACCOUNTS_SEED = DATA_DIR / "accounts.json"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY,
    org TEXT NOT NULL,
    plan TEXT NOT NULL,
    seats INTEGER NOT NULL,
    storage_used_gb REAL NOT NULL,
    storage_limit_gb REAL NOT NULL,
    renews_on TEXT,
    status TEXT NOT NULL,
    payment_method TEXT,
    last_payment_date TEXT,
    last_payment_amount REAL,
    refunds_issued INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS refunds (
    refund_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    amount REAL NOT NULL,
    reason TEXT NOT NULL,
    approved_by TEXT NOT NULL,
    approved_at TEXT NOT NULL
);
"""


def init_db(path: Path, *, force: bool = False) -> Path:
    """Create tables and seed accounts from JSON when the accounts table is empty."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if force and path.exists():
        path.unlink()
    conn = sqlite3.connect(path)
    try:
        conn.executescript(_SCHEMA)
        count = conn.execute("SELECT COUNT(*) FROM accounts").fetchone()[0]
        if count == 0:
            seed = json.loads(ACCOUNTS_SEED.read_text(encoding="utf-8"))["accounts"]
            conn.executemany(
                """INSERT INTO accounts (
                    account_id, org, plan, seats, storage_used_gb, storage_limit_gb, renews_on,
                    status, payment_method, last_payment_date, last_payment_amount, refunds_issued
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        a["account_id"],
                        a["org"],
                        a["plan"],
                        a["seats"],
                        a["storage_used_gb"],
                        a["storage_limit_gb"],
                        a["renews_on"],
                        a["status"],
                        a["payment_method"],
                        a["last_payment_date"],
                        a["last_payment_amount"],
                        a["refunds_issued"],
                    )
                    for a in seed
                ],
            )
        conn.commit()
    finally:
        conn.close()
    return path


def lookup_account(path: Path, account_id: str) -> dict | None:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute(
            "SELECT * FROM accounts WHERE UPPER(account_id) = UPPER(?)", (account_id.strip(),)
        ).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def refund_eligibility(account: dict, as_of: date) -> dict:
    """Apply the refund policy in code so the LLM cannot invent eligibility."""
    if not account.get("last_payment_date") or account.get("last_payment_amount") is None:
        return {"eligible": False, "reason": "The account has no charge on record."}
    charge_date = date.fromisoformat(account["last_payment_date"])
    age_days = (as_of - charge_date).days
    if age_days < 0:
        return {"eligible": False, "reason": "The charge date is in the future."}
    if age_days > 14:
        return {
            "eligible": False,
            "reason": f"The charge is {age_days} days old; refunds are limited to 14 days.",
        }
    if account.get("refunds_issued", 0) > 2:
        return {
            "eligible": False,
            "reason": "The account already received more than two refunds this year.",
        }
    return {
        "eligible": True,
        "amount": float(account["last_payment_amount"]),
        "charge_date": account["last_payment_date"],
        "age_days": age_days,
    }


def record_refund(
    path: Path, account_id: str, amount: float, reason: str, *, approved_by: str, as_of: date
) -> str:
    refund_id = f"RF-{uuid.uuid4().hex[:8].upper()}"
    conn = sqlite3.connect(path)
    try:
        conn.execute(
            "INSERT INTO refunds (refund_id, account_id, amount, reason, approved_by, approved_at) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (refund_id, account_id, amount, reason, approved_by, as_of.isoformat()),
        )
        conn.execute(
            "UPDATE accounts SET refunds_issued = refunds_issued + 1 WHERE account_id = ?",
            (account_id,),
        )
        conn.commit()
    finally:
        conn.close()
    return refund_id


def list_refunds(path: Path, account_id: str) -> list[dict]:
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM refunds WHERE account_id = ? ORDER BY approved_at", (account_id,)
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
