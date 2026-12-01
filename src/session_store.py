"""
Almacenamiento Persistente de Sesiones de Usuario en SQLite (WAL Mode) con Caché LRU Acotada (v8.0).
Mejoras de ingeniería:
1. Caché en RAM tipo LRU (OrderedDict con cota máxima max_cache_size=256) que evita fugas de memoria (memory leaks).
2. Sincronización segura entre múltiples hilos/procesos mediante SQLite WAL y transacciones cortas.
3. Contabilización real de impresiones expuestas vs. recompensas en los brazos del Contextual Bandit (CTR real).
"""

from collections import OrderedDict
import json
import sqlite3
import threading
from pathlib import Path

import sys
sys.path.append(str(Path(__file__).resolve().parent.parent))
from config import DATA_DIR


DEFAULT_PROFILE_TEMPLATE = {
    "genres": {},
    "countries": {},
    "actors": {},
    "suggested_actors": {},
    "bandit_arms": {
        "actor_focus": {"pulls": 2, "rewards": 1.0},
        "genre_focus": {"pulls": 2, "rewards": 1.0},
        "global_hit": {"pulls": 2, "rewards": 1.0}
    },
    "active_bandit_arm": "global_hit",
    "interacted_tconsts": [],
    "liked_tconsts": [],
    "disliked_tconsts": [],
    "continue_watching": [],
    "my_list": [],
    "signal_score": 0.0,
    "interaction_count": 0,
    "recent_actions": []
}


def sanitize_session_id(raw_id: str) -> str:
    """Normaliza y acota session_id para evitar claves malformadas o arbitrariamente largas."""
    cleaned = "".join(ch for ch in str(raw_id or "default_user") if ch.isalnum() or ch in ("_", "-"))[:64]
    return cleaned or "default_user"


class SessionStore:
    def __init__(self, db_path: Path | None = None, max_cache_size: int = 256):
        self.db_path = db_path or (DATA_DIR / "user_sessions.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_cache_size = max(16, int(max_cache_size))
        self._lock = threading.Lock()
        self._cache: OrderedDict[str, dict] = OrderedDict()
        self._init_db()

    def _init_db(self):
        with self._lock:
            con = sqlite3.connect(str(self.db_path), timeout=10.0)
            try:
                con.execute("PRAGMA journal_mode=WAL;")
                con.execute("PRAGMA synchronous=NORMAL;")
                con.execute("""
                    CREATE TABLE IF NOT EXISTS user_profiles (
                        session_id TEXT PRIMARY KEY,
                        profile_json TEXT NOT NULL,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                con.commit()
            finally:
                con.close()

    def _put_lru(self, sid: str, profile: dict):
        if sid in self._cache:
            self._cache.move_to_end(sid)
        self._cache[sid] = profile
        while len(self._cache) > self.max_cache_size:
            self._cache.popitem(last=False)

    def get_or_create(self, session_id: str) -> dict:
        sid = sanitize_session_id(session_id)
        with self._lock:
            if sid in self._cache:
                self._cache.move_to_end(sid)
                return self._cache[sid]

            con = sqlite3.connect(str(self.db_path), timeout=10.0)
            try:
                row = con.execute(
                    "SELECT profile_json FROM user_profiles WHERE session_id = ?",
                    (sid,)
                ).fetchone()
                if row:
                    profile = json.loads(row[0])
                else:
                    profile = json.loads(json.dumps(DEFAULT_PROFILE_TEMPLATE))
                    con.execute(
                        "INSERT INTO user_profiles (session_id, profile_json) VALUES (?, ?)",
                        (sid, json.dumps(profile, ensure_ascii=False))
                    )
                    con.commit()
            finally:
                con.close()

            for k, default_val in DEFAULT_PROFILE_TEMPLATE.items():
                if k not in profile:
                    profile[k] = json.loads(json.dumps(default_val))

            self._put_lru(sid, profile)
            return profile

    def save(self, session_id: str, profile: dict):
        sid = sanitize_session_id(session_id)
        payload = json.dumps(profile, ensure_ascii=False)
        with self._lock:
            self._put_lru(sid, profile)
            con = sqlite3.connect(str(self.db_path), timeout=10.0)
            try:
                con.execute("""
                    INSERT INTO user_profiles (session_id, profile_json, updated_at)
                    VALUES (?, ?, CURRENT_TIMESTAMP)
                    ON CONFLICT(session_id) DO UPDATE SET
                        profile_json = excluded.profile_json,
                        updated_at = CURRENT_TIMESTAMP;
                """, (sid, payload))
                con.commit()
            finally:
                con.close()

    def reset(self, session_id: str) -> dict:
        sid = sanitize_session_id(session_id)
        fresh = json.loads(json.dumps(DEFAULT_PROFILE_TEMPLATE))
        self.save(sid, fresh)
        return fresh
