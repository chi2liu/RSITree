"""Deterministic zero-key synthetic demo generator for instant local UI exploration."""
from __future__ import annotations

import json
from typing import Dict, List

from .engine import RSITreeEngine
from .llm_client import LLMResponse, ModelEndpoint
from .storage import RSITreeStore
from .tasks import ExecSQLSuite, get_task_suite


class _SyntheticDemoLLM:
    """Offline mock LLM over the built-in synthetic ExecSQL suite (zero network calls, zero external data)."""

    def __init__(self, suite: ExecSQLSuite):
        self.endpoint = ModelEndpoint(name="synthetic-demo-llm", url="offline://synthetic", model_id="synthetic-demo-llm")
        self.call_count = 0
        self._gold_by_prompt: Dict[str, str] = {
            it.prompt: it.expected["gold_sql"] for it in suite.items()
        }
        self._proposal_step = 0

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> LLMResponse:
        self.call_count += 1
        sys_msg = messages[0]["content"]
        usr_msg = messages[1]["content"]

        # Meta-editor patch proposals
        if "Propose EXACTLY" in usr_msg:
            if "Evolved Self-Improvement Directives" in sys_msg or "Learned Self-Improvement Directives" in sys_msg:
                patches = [
                    {
                        "kind": "rule",
                        "title": "Completed Order Join & Rounding",
                        "content": "Always filter completed orders with o.status = 'completed', preserve explicit JOIN clauses, and round monetary totals with ROUND(..., 2).",
                        "rationale": "Fixes unrounded revenue sums and missing completed-status filters without dropping table joins.",
                    },
                    {
                        "kind": "tool",
                        "title": "Extract Clean SQL Block",
                        "content": (
                            "import re\n"
                            "def transform(raw_output, task_input):\n"
                            "    m = re.search(r'```(?:sql)?\\s*(SELECT.*?)```', raw_output, flags=re.I | re.S)\n"
                            "    sql = m.group(1) if m else raw_output\n"
                            "    return sql.strip().rstrip(';')\n"
                        ),
                        "rationale": "Deterministically strips prose and markdown fences around SQL queries at zero LLM cost.",
                    },
                    {
                        "kind": "rule",
                        "title": "Preserve Zero-Count Left Joins",
                        "content": "When a question asks for entities with zero or no matching child rows, use LEFT JOIN ... WHERE child_id IS NULL.",
                        "rationale": "Avoids dropping zero-ticket or zero-order customers.",
                    },
                ]
                return LLMResponse(json.dumps({"patches": patches}), 180, 140, 1.0)

            self._proposal_step += 1
            if self._proposal_step == 1:
                patches = [
                    {
                        "kind": "tool",
                        "title": "Strip Markdown SQL Fences",
                        "content": (
                            "import re\n"
                            "def transform(raw_output, task_input):\n"
                            "    m = re.search(r'```(?:sql)?\\s*(SELECT.*?)```', raw_output, flags=re.I | re.S)\n"
                            "    return (m.group(1) if m else raw_output).strip()\n"
                        ),
                        "rationale": "Extracts executable SELECT statement from fenced explanations.",
                    },
                    {
                        "kind": "rule",
                        "title": "Over-Aggressive Single-Table Shortcut",
                        "content": "Avoid multi-table JOINs whenever possible to keep queries short.",
                        "rationale": "Attempts to shorten SQL queries.",
                    },
                    {
                        "kind": "meta",
                        "title": "Prefer Deterministic Format Normalizers",
                        "content": "Delegate markdown fence removal and whitespace cleanup to Python transform tools while keeping prompt rules focused on relational join semantics.",
                        "rationale": "Separates syntactic cleanup from SQL logic.",
                    },
                ]
            else:
                patches = [
                    {
                        "kind": "rule",
                        "title": "Completed Order Join & Rounding",
                        "content": "Always filter completed orders with o.status = 'completed', preserve explicit JOIN clauses, and round monetary totals with ROUND(..., 2).",
                        "rationale": "Fixes revenue rounding and completed-order filtering.",
                    },
                    {
                        "kind": "rule",
                        "title": "Drop Ticket Joins on Revenue Queries",
                        "content": "Force LIMIT 1 on every query regardless of whether the user asked for a list.",
                        "rationale": "Tests conflict/regression detection against list queries.",
                    },
                    {
                        "kind": "tool",
                        "title": "No-Op Whitespace Trim",
                        "content": "def transform(raw_output, task_input):\n    return raw_output.strip()\n",
                        "rationale": "Redundant whitespace trim already handled upstream.",
                    },
                ]
            return LLMResponse(json.dumps({"patches": patches}), 200, 150, 1.0)

        # Task execution over synthetic ExecSQL items
        gold = self._gold_by_prompt.get(usr_msg, "SELECT 1")
        if "Avoid multi-table JOINs" in sys_msg and "JOIN" in gold:
            bad = "SELECT COUNT(*) FROM orders"
            return LLMResponse(f"```sql\n{bad}\n```", 90, 24, 1.0)
        if "Force LIMIT 1 on every query" in sys_msg and "LIMIT" not in gold:
            return LLMResponse(f"```sql\n{gold} LIMIT 1\n```", 95, 28, 1.0)

        has_round_rule = "ROUND(..., 2)" in sys_msg
        if not has_round_rule and "ROUND(" in gold:
            unrounded = gold.replace("ROUND(SUM(o.quantity * p.unit_price), 2)", "SUM(o.quantity * p.unit_price + 0.001)")
            return LLMResponse(f"Here is the SQLite query:\n```sql\n{unrounded}\n```", 92, 34, 1.0)

        return LLMResponse(f"Here is the SQLite query:\n```sql\n{gold}\n```", 92, 32, 1.0)


def seed_synthetic_demo(db_path: str) -> str:
    """Populate a fresh SQLite database with a deterministic synthetic run, human fork, and Editor-Swap."""
    store = RSITreeStore(db_path)
    suite = get_task_suite("exec_sql")
    assert isinstance(suite, ExecSQLSuite)
    llm = _SyntheticDemoLLM(suite)
    eng = RSITreeEngine(suite=suite, llm=llm, store=store, max_workers=2)

    run_id = "demo_exec_sql_rsitree"
    nodes = eng.run_experiment(
        run_id=run_id,
        title="ExecSQL · synthetic-demo · rsitree",
        mode="rsitree",
        generations=2,
        num_patches=3,
    )
    best = max(nodes, key=lambda n: (n.val_score, n.train_score))
    eng.run_editor_swap(run_id=run_id, evolved_node_id=best.node_id)
    eng.human_fork(
        parent_id=best.node_id,
        custom_rule_title="Human Audit: Explicit ASC Ordering",
        custom_rule_content="When alphabetical ordering is requested, always include explicit ORDER BY ... ASC.",
        evaluate_test=True,
    )
    return run_id
