"""SQLite persistence for RSITree runs, evolution tree nodes, and editor-swap probes."""
from __future__ import annotations

import json
import os
import sqlite3
import time
from typing import Any, Dict, List, Optional

from .models import AgentNode


class RSITreeStore:
    def __init__(self, db_path: str):
        self.db_path = db_path
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        with self._conn() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    task_name TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    summary_json TEXT NOT NULL DEFAULT '{}'
                );
                CREATE TABLE IF NOT EXISTS nodes (
                    node_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    parent_id TEXT,
                    generation INTEGER NOT NULL,
                    branch_label TEXT NOT NULL,
                    merge_mode TEXT NOT NULL,
                    train_score REAL NOT NULL,
                    val_score REAL NOT NULL,
                    test_score REAL,
                    avg_tokens REAL NOT NULL,
                    prompt_chars INTEGER NOT NULL,
                    created_at REAL NOT NULL,
                    payload_json TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES runs(run_id)
                );
                CREATE TABLE IF NOT EXISTS editor_swaps (
                    swap_id TEXT PRIMARY KEY,
                    run_id TEXT NOT NULL,
                    target_node_id TEXT NOT NULL,
                    evolved_node_id TEXT NOT NULL,
                    seed_node_id TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    result_json TEXT NOT NULL
                );
                """
            )

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        return conn

    def save_run(
        self,
        run_id: str,
        title: str,
        task_name: str,
        model_name: str,
        mode: str,
        summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO runs(run_id, title, task_name, model_name, mode, created_at, summary_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (run_id, title, task_name, model_name, mode, time.time(), json.dumps(summary or {})),
            )

    def list_runs(self) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM runs ORDER BY created_at DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["summary"] = json.loads(d.pop("summary_json", "{}"))
            out.append(d)
        return out

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._conn() as conn:
            r = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if not r:
            return None
        d = dict(r)
        d["summary"] = json.loads(d.pop("summary_json", "{}"))
        return d

    def save_node(self, node: AgentNode) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO nodes("
                "node_id, run_id, parent_id, generation, branch_label, merge_mode, "
                "train_score, val_score, test_score, avg_tokens, prompt_chars, created_at, payload_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    node.node_id,
                    node.run_id,
                    node.parent_id,
                    node.generation,
                    node.branch_label,
                    node.merge_mode,
                    node.train_score,
                    node.val_score,
                    node.test_score,
                    node.avg_tokens,
                    node.prompt_chars,
                    node.created_at,
                    json.dumps(node.to_dict()),
                ),
            )

    def list_nodes(self, run_id: str) -> List[AgentNode]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM nodes WHERE run_id = ? ORDER BY generation ASC, created_at ASC",
                (run_id,),
            ).fetchall()
        return [AgentNode.from_dict(json.loads(r["payload_json"])) for r in rows]

    def get_node(self, node_id: str) -> Optional[AgentNode]:
        with self._conn() as conn:
            r = conn.execute("SELECT payload_json FROM nodes WHERE node_id = ?", (node_id,)).fetchone()
        if not r:
            return None
        return AgentNode.from_dict(json.loads(r["payload_json"]))

    def save_editor_swap(
        self,
        swap_id: str,
        run_id: str,
        target_node_id: str,
        evolved_node_id: str,
        seed_node_id: str,
        result: Dict[str, Any],
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO editor_swaps("
                "swap_id, run_id, target_node_id, evolved_node_id, seed_node_id, created_at, result_json"
                ") VALUES (?, ?, ?, ?, ?, ?, ?)",
                (swap_id, run_id, target_node_id, evolved_node_id, seed_node_id, time.time(), json.dumps(result)),
            )

    def list_editor_swaps(self, run_id: str) -> List[Dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM editor_swaps WHERE run_id = ? ORDER BY created_at DESC", (run_id,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["result"] = json.loads(d.pop("result_json", "{}"))
            out.append(d)
        return out
