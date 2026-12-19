"""Unit and integration tests for RSITree."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import urllib.request
from dataclasses import replace
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rsitree.demo_seed import seed_synthetic_demo
from rsitree.engine import RSITreeEngine
from rsitree.llm_client import LLMClient, LLMResponse, resolve_api_key, resolve_chat_url, resolve_endpoint
from rsitree.models import AgentNode, Patch
from rsitree.sandbox import run_tools_sandboxed, validate_tool_code
from rsitree.server import RSITreeApp, make_handler
from rsitree.storage import RSITreeStore
from rsitree.tasks import get_task_suite


def test_sandbox_safety_and_execution():
    bad_code = "import os\ndef transform(raw_output, task_input):\n    return str(os.listdir('.'))"
    ok, msg = validate_tool_code(bad_code)
    assert not ok and "Disallowed import" in msg

    good_code = (
        "import re\n"
        "def transform(raw_output, task_input):\n"
        "    return re.sub(r'^```(?:json|sql)?\\s*|\\s*```$', '', raw_output.strip())"
    )
    ok, msg = validate_tool_code(good_code)
    assert ok, msg
    out, applied, err = run_tools_sandboxed([good_code], "```sql\nSELECT 1\n```", "q")
    assert err is None
    assert applied is True
    assert out == "SELECT 1"


def test_all_builtin_and_jsonl_suites():
    for name in ("struct_ie", "rule_nlg", "exec_sql"):
        suite = get_task_suite(name)
        assert len(suite.items("train")) == 16
        assert len(suite.items("val")) == 12
        assert len(suite.items("test")) == 24

    with tempfile.TemporaryDirectory() as td:
        jpath = os.path.join(td, "custom.jsonl")
        with open(jpath, "w", encoding="utf-8") as f:
            f.write(json.dumps({"base_prompt": "Return JSON."}) + "\n")
            f.write(json.dumps({"item_id": "i1", "split": "train", "prompt": "p1", "expected": {"ok": 1}}) + "\n")
            f.write(json.dumps({"item_id": "i2", "split": "val", "prompt": "p2", "expected": {"ok": 2}}) + "\n")
        custom = get_task_suite(jpath)
        assert custom.base_prompt == "Return JSON."
        ok, _ = custom.evaluate_item(custom.items("train")[0], '{"ok": 1}')
        assert ok


def test_sqlite_store_roundtrip():
    with tempfile.TemporaryDirectory() as td:
        store = RSITreeStore(os.path.join(td, "test.sqlite3"))
        store.save_run("r1", "Test Run", "exec_sql", "gpt-4o-mini", "rsitree", {"best_val": 0.75})
        node = AgentNode(
            node_id="n0",
            run_id="r1",
            parent_id=None,
            generation=0,
            branch_label="seed",
            merge_mode="seed",
            base_prompt="base",
            meta_prompt="meta",
            val_score=0.5,
        )
        store.save_node(node)
        loaded = store.get_node("n0")
        assert loaded is not None and loaded.val_score == 0.5
        assert len(store.list_runs()) == 1


def test_preview_matches_saved_rule_prompt():
    class Recorder:
        call_count = 0

        def __init__(self):
            self.prompts = set()

        def chat(self, messages, **kwargs):
            self.prompts.add(messages[0]["content"])
            return LLMResponse("{}", 1, 1, 0)

    with tempfile.TemporaryDirectory() as td:
        store = RSITreeStore(os.path.join(td, "preview.sqlite3"))
        llm = Recorder()
        engine = RSITreeEngine(get_task_suite("struct_ie"), llm, store, max_workers=1)
        parent = AgentNode("root", "run", None, 0, "main", "seed", " seed ", "editor")
        engine.evaluate_node(parent)
        for generation in (1, 2):
            rule = Patch(str(generation), "rule", "Format", f" check field {generation} ")
            llm.prompts.clear()
            engine.attribute_patch(parent, rule)
            preview = llm.prompts.copy()
            assert len(parent.prompt_rules) == generation - 1
            llm.prompts.clear()
            child = engine._build_child(parent, [rule], [rule], "rsitree", "main", generation)
            store.save_node(child)
            parent = store.get_node(child.node_id)
            assert preview == llm.prompts == {parent.active_system_prompt()}


def test_endpoint_env_resolution():
    old_base = os.environ.get("OPENAI_BASE_URL")
    old_key = os.environ.get("OPENAI_API_KEY")
    try:
        os.environ.pop("OPENAI_BASE_URL", None)
        os.environ.pop("OPENAI_API_KEY", None)
        assert resolve_chat_url("any-model") == "http://127.0.0.1:8000/v1/chat/completions"
        assert resolve_api_key("any-model") == ""

        os.environ["OPENAI_BASE_URL"] = "https://api.example.com/v1/"
        os.environ["OPENAI_API_KEY"] = "sk_example_123"
        ep = resolve_endpoint("custom-open-model")
        assert ep.url == "https://api.example.com/v1/chat/completions"
        assert ep.api_key == "sk_example_123"
        assert ep.model_id == "custom-open-model"

        c1 = LLMClient(ep)
        c2 = LLMClient(replace(ep, url="http://127.0.0.1:9000/v1/chat/completions"))
        msgs = [{"role": "user", "content": "hello"}]
        assert c1._cache_key(msgs, 0.0, 256) == c2._cache_key(msgs, 0.0, 256)
    finally:
        if old_base is None:
            os.environ.pop("OPENAI_BASE_URL", None)
        else:
            os.environ["OPENAI_BASE_URL"] = old_base
        if old_key is None:
            os.environ.pop("OPENAI_API_KEY", None)
        else:
            os.environ["OPENAI_API_KEY"] = old_key


def test_synthetic_demo_seed_and_http_server():
    with tempfile.TemporaryDirectory() as td:
        db_path = os.path.join(td, "demo.sqlite3")
        cache_path = os.path.join(td, "cache.sqlite3")
        run_id = seed_synthetic_demo(db_path)
        assert run_id == "demo_exec_sql_rsitree"

        app = RSITreeApp(db_path=db_path, cache_path=cache_path)
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(app))
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs", timeout=5) as r:
                runs = json.loads(r.read().decode("utf-8"))["runs"]
            assert len(runs) == 1 and runs[0]["run_id"] == run_id

            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/runs/{run_id}/tree", timeout=5) as r:
                tree = json.loads(r.read().decode("utf-8"))
            assert len(tree["nodes"]) >= 4
            assert len(tree["editor_swaps"]) == 1
            assert tree["nodes"][-1]["merge_mode"] == "human_fork"
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    test_sandbox_safety_and_execution()
    test_all_builtin_and_jsonl_suites()
    test_sqlite_store_roundtrip()
    test_preview_matches_saved_rule_prompt()
    test_endpoint_env_resolution()
    test_synthetic_demo_seed_and_http_server()
    print("ALL UNIT & INTEGRATION TESTS PASSED!")
