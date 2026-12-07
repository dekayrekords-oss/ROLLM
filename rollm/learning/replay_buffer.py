"""SQLite-backed Prioritized Experience Replay & Weight/Self-Heal Audit Ledgers."""

from __future__ import annotations

import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional


class ExperienceReplayBuffer:
    """Persistent prioritized experience buffer for continual self-improvement.

    Stores:
      - `text_experiences`: dialogue turns, user ratings/corrections, and verified code fixes
      - `trajectory_experiences`: multimodal (instruction, state, next_state, action_chunk, reward)
      - `weight_ledger`: every weight improvement run, metrics before/after, and checkpoint paths
      - `heal_ledger`: every self-healing code diagnosis, sandbox test result, and patch/rollback
    """

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=15.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS text_experiences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    response TEXT NOT NULL,
                    intent TEXT NOT NULL DEFAULT 'chat_qa',
                    reward REAL NOT NULL DEFAULT 1.0,
                    source TEXT NOT NULL DEFAULT 'chat',
                    consumed INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trajectory_experiences (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    instruction TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    next_state_json TEXT NOT NULL,
                    action_chunk_json TEXT NOT NULL,
                    reward REAL NOT NULL,
                    collided INTEGER NOT NULL DEFAULT 0,
                    source TEXT NOT NULL DEFAULT 'sim',
                    consumed INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                CREATE TABLE IF NOT EXISTS weight_ledger (
                    version INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    trigger TEXT NOT NULL,
                    prev_lm_loss REAL NOT NULL,
                    new_lm_loss REAL NOT NULL,
                    prev_action_mse REAL NOT NULL,
                    new_action_mse REAL NOT NULL,
                    ewc_penalty REAL NOT NULL,
                    lora_delta_norm REAL NOT NULL,
                    promoted INTEGER NOT NULL,
                    weight_fingerprint TEXT NOT NULL,
                    checkpoint_path TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS heal_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    target_file TEXT NOT NULL,
                    bug_summary TEXT NOT NULL,
                    patch_summary TEXT NOT NULL,
                    sandbox_passed INTEGER NOT NULL,
                    applied INTEGER NOT NULL,
                    rolled_back INTEGER NOT NULL DEFAULT 0,
                    details_json TEXT NOT NULL DEFAULT '{}'
                );
                """
            )

    def add_text_experience(
        self,
        prompt: str,
        response: str,
        intent: str = "chat_qa",
        reward: float = 1.0,
        source: str = "chat",
    ) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO text_experiences (prompt, response, intent, reward, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (prompt, response, intent, float(reward), source, time.time()),
            )
            return int(cur.lastrowid)

    def update_text_feedback(
        self,
        experience_id: int,
        reward: float,
        corrected_response: Optional[str] = None,
    ) -> bool:
        with self._lock, self._connect() as conn:
            if corrected_response:
                cur = conn.execute(
                    """
                    UPDATE text_experiences
                    SET reward = ?, response = ?, source = 'user_correction', consumed = 0
                    WHERE id = ?
                    """,
                    (float(reward), corrected_response, int(experience_id)),
                )
            else:
                cur = conn.execute(
                    """
                    UPDATE text_experiences
                    SET reward = ?, consumed = 0
                    WHERE id = ?
                    """,
                    (float(reward), int(experience_id)),
                )
            return cur.rowcount > 0

    def sample_text_experiences(
        self, limit: int = 48, include_negative: bool = True
    ) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            where = "" if include_negative else "WHERE reward > 0"
            rows = conn.execute(
                f"""
                SELECT * FROM text_experiences
                {where}
                ORDER BY consumed ASC, ABS(reward) DESC, created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_learned_corrections(self, limit: int = 32) -> List[Dict[str, Any]]:
        """Return high-reward user teachings/corrections & code fixes for episodic grounding."""
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT id, prompt, response, intent, reward, source, created_at
                FROM text_experiences
                WHERE reward >= 1.2 AND source IN ('user_correction', 'user_teach', 'self_heal', 'chat_positive')
                ORDER BY reward DESC, created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_trajectory(
        self,
        instruction: str,
        state: List[float],
        next_state: List[float],
        action_chunk: List[List[float]],
        reward: float,
        collided: bool = False,
        source: str = "sim",
    ) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO trajectory_experiences
                (instruction, state_json, next_state_json, action_chunk_json, reward, collided, source, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    instruction,
                    json.dumps(state),
                    json.dumps(next_state),
                    json.dumps(action_chunk),
                    float(reward),
                    1 if collided else 0,
                    source,
                    time.time(),
                ),
            )
            return int(cur.lastrowid)

    def sample_trajectories(self, limit: int = 64) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM trajectory_experiences
                ORDER BY consumed ASC, reward DESC, created_at DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()
            out: List[Dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                d["state"] = json.loads(d.pop("state_json"))
                d["next_state"] = json.loads(d.pop("next_state_json"))
                d["action_chunk"] = json.loads(d.pop("action_chunk_json"))
                d["collided"] = bool(d["collided"])
                out.append(d)
            return out

    def mark_consumed(self, text_ids: List[int], traj_ids: List[int]) -> None:
        with self._lock, self._connect() as conn:
            if text_ids:
                conn.executemany(
                    "UPDATE text_experiences SET consumed = 1 WHERE id = ?",
                    [(i,) for i in text_ids],
                )
            if traj_ids:
                conn.executemany(
                    "UPDATE trajectory_experiences SET consumed = 1 WHERE id = ?",
                    [(i,) for i in traj_ids],
                )

    def count_unconsumed(self) -> Dict[str, int]:
        with self._lock, self._connect() as conn:
            t_new = conn.execute(
                "SELECT COUNT(*) FROM text_experiences WHERE consumed = 0"
            ).fetchone()[0]
            tr_new = conn.execute(
                "SELECT COUNT(*) FROM trajectory_experiences WHERE consumed = 0"
            ).fetchone()[0]
            t_all = conn.execute("SELECT COUNT(*) FROM text_experiences").fetchone()[0]
            tr_all = conn.execute("SELECT COUNT(*) FROM trajectory_experiences").fetchone()[0]
            return {
                "unconsumed_text": int(t_new),
                "unconsumed_trajectories": int(tr_new),
                "total_text": int(t_all),
                "total_trajectories": int(tr_all),
            }

    def record_weight_version(
        self,
        trigger: str,
        prev_lm_loss: float,
        new_lm_loss: float,
        prev_action_mse: float,
        new_action_mse: float,
        ewc_penalty: float,
        lora_delta_norm: float,
        promoted: bool,
        weight_fingerprint: str,
        checkpoint_path: str,
        notes: str = "",
    ) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO weight_ledger (
                    created_at, trigger, prev_lm_loss, new_lm_loss,
                    prev_action_mse, new_action_mse, ewc_penalty, lora_delta_norm,
                    promoted, weight_fingerprint, checkpoint_path, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    trigger,
                    float(prev_lm_loss),
                    float(new_lm_loss),
                    float(prev_action_mse),
                    float(new_action_mse),
                    float(ewc_penalty),
                    float(lora_delta_norm),
                    1 if promoted else 0,
                    weight_fingerprint,
                    checkpoint_path,
                    notes,
                ),
            )
            return int(cur.lastrowid)

    def get_weight_history(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM weight_ledger ORDER BY version DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["promoted"] = bool(d["promoted"])
                out.append(d)
            return list(reversed(out))

    def record_heal_event(
        self,
        target_file: str,
        bug_summary: str,
        patch_summary: str,
        sandbox_passed: bool,
        applied: bool,
        rolled_back: bool = False,
        details: Optional[Dict[str, Any]] = None,
    ) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO heal_ledger (
                    created_at, target_file, bug_summary, patch_summary,
                    sandbox_passed, applied, rolled_back, details_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    target_file,
                    bug_summary,
                    patch_summary,
                    1 if sandbox_passed else 0,
                    1 if applied else 0,
                    1 if rolled_back else 0,
                    json.dumps(details or {}),
                ),
            )
            return int(cur.lastrowid)

    def get_heal_history(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM heal_ledger ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["sandbox_passed"] = bool(d["sandbox_passed"])
                d["applied"] = bool(d["applied"])
                d["rolled_back"] = bool(d["rolled_back"])
                d["details"] = json.loads(d.pop("details_json"))
                out.append(d)
            return out
