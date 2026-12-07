"""
accounts.py

Optional accounts so a person can sign in and keep named plans. Everything
is optional: the simulator works for guests exactly the same way.

Passwords are never stored. Each account keeps a random salt and a
PBKDF2-SHA256 hash of the password with 200,000 rounds; sign-in compares
hashes in constant time. Accounts and saved plans live in one small SQLite
file (standard library, no extra install).

The file sits on the machine running the app. On a free hosting plan that
disk can be reset when the app restarts, so the page also offers a plan
download for a permanent copy.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import re
import secrets
import sqlite3
from pathlib import Path

ITERATIONS = 200_000
MIN_PASSWORD = 8
MAX_FAILED = 5                      # wrong passwords in a row before a short lock
USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,30}$")
PLAN_NAME_MAX = 60
MAX_PLANS = 25


class AccountError(ValueError):
    """A problem the person can fix, with a message that says how."""


def default_db_path() -> Path:
    return Path(os.environ.get("RETIRESIM_DB", Path(__file__).resolve().parent.parent / "user_data" / "retiresim.db"))


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS)


def normalize_username(username: str) -> str:
    name = (username or "").strip().lower()
    if not USERNAME_RE.match(name):
        raise AccountError("Choose a username of 3 to 30 letters, numbers, dots, dashes or underscores.")
    return name


def check_password(password: str) -> None:
    if len(password or "") < MIN_PASSWORD:
        raise AccountError(f"Use a password of at least {MIN_PASSWORD} characters.")
    if len(password) > 200:
        raise AccountError("That password is too long.")


class AccountStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else default_db_path()
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._memory = sqlite3.connect(":memory:") if str(self.path) == ":memory:" else None
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS users(
                username TEXT PRIMARY KEY, display_name TEXT NOT NULL,
                salt BLOB NOT NULL, hash BLOB NOT NULL,
                failed INTEGER NOT NULL DEFAULT 0, created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP)""")
            c.execute("""CREATE TABLE IF NOT EXISTS plans(
                username TEXT NOT NULL, name TEXT NOT NULL, body TEXT NOT NULL,
                saved TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY(username, name))""")

    def _conn(self):
        return self._memory if self._memory is not None else sqlite3.connect(self.path)

    # -- accounts ----------------------------------------------------------
    def create_account(self, username: str, password: str, display_name: str = "") -> str:
        name = normalize_username(username)
        check_password(password)
        shown = (display_name or "").strip()[:40] or name
        salt = secrets.token_bytes(16)
        try:
            with self._conn() as c:
                c.execute("INSERT INTO users(username, display_name, salt, hash) VALUES (?,?,?,?)",
                          (name, shown, salt, _hash(password, salt)))
        except sqlite3.IntegrityError:
            raise AccountError("That username is taken. Pick another one.") from None
        return name

    def sign_in(self, username: str, password: str) -> dict:
        """Returns {'username', 'name'}; raises AccountError with one message for any bad login."""
        bad = AccountError("That username and password do not match.")
        try:
            name = normalize_username(username)
        except AccountError:
            raise bad from None
        with self._conn() as c:
            row = c.execute("SELECT display_name, salt, hash, failed FROM users WHERE username=?", (name,)).fetchone()
        if row is None:
            _hash(password or "", b"\0" * 16)                # same work whether or not the name exists
            raise bad
        shown, salt, stored, failed = row
        if failed >= MAX_FAILED:
            raise AccountError("Too many wrong passwords. Restart the app or try again later.")
        matches = hmac.compare_digest(_hash(password or "", salt), stored)
        with self._conn() as c:                              # saved before any error is raised
            c.execute("UPDATE users SET failed=? WHERE username=?", (0 if matches else failed + 1, name))
        if not matches:
            raise bad
        return {"username": name, "name": shown}

    def delete_account(self, username: str, password: str) -> None:
        self.sign_in(username, password)
        with self._conn() as c:
            c.execute("DELETE FROM plans WHERE username=?", (username.strip().lower(),))
            c.execute("DELETE FROM users WHERE username=?", (username.strip().lower(),))

    # -- saved plans ---------------------------------------------------------
    def save_plan(self, username: str, plan_name: str, body: str) -> None:
        label = (plan_name or "").strip()
        if not label:
            raise AccountError("Give the plan a name first.")
        if len(label) > PLAN_NAME_MAX:
            raise AccountError(f"Keep the plan name under {PLAN_NAME_MAX} characters.")
        with self._conn() as c:
            exists = c.execute("SELECT 1 FROM plans WHERE username=? AND name=?", (username, label)).fetchone()
            count = c.execute("SELECT COUNT(*) FROM plans WHERE username=?", (username,)).fetchone()[0]
            if not exists and count >= MAX_PLANS:
                raise AccountError(f"You can keep {MAX_PLANS} plans. Delete one to save another.")
            c.execute("INSERT INTO plans(username, name, body) VALUES (?,?,?) "
                      "ON CONFLICT(username, name) DO UPDATE SET body=excluded.body, saved=CURRENT_TIMESTAMP",
                      (username, label, body))

    def list_plans(self, username: str) -> list[str]:
        with self._conn() as c:
            return [r[0] for r in c.execute("SELECT name FROM plans WHERE username=? ORDER BY saved DESC, name",
                                            (username,))]

    def load_plan(self, username: str, plan_name: str) -> str:
        with self._conn() as c:
            row = c.execute("SELECT body FROM plans WHERE username=? AND name=?", (username, plan_name)).fetchone()
        if row is None:
            raise AccountError("That saved plan no longer exists.")
        return row[0]

    def delete_plan(self, username: str, plan_name: str) -> None:
        with self._conn() as c:
            c.execute("DELETE FROM plans WHERE username=? AND name=?", (username, plan_name))
