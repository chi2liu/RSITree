"""Lightweight stdlib HTTP server + REST API for the RSITree interactive workbench."""
from __future__ import annotations

import json
import os
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import urlparse

from .demo_seed import seed_synthetic_demo
from .engine import RSITreeEngine
from .llm_client import DEFAULT_ENDPOINTS, LLMClient, resolve_endpoint
from .storage import RSITreeStore
from .tasks import get_task_suite, list_task_suites


class RSITreeApp:
    def __init__(self, db_path: str, cache_path: str, base_url: Optional[str] = None, api_key: Optional[str] = None):
        self.store = RSITreeStore(db_path)
        self.cache_path = cache_path
        self.base_url = base_url
        self.api_key = api_key
        self.web_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")

    def _make_engine(self, task_name: str, model_name: str) -> RSITreeEngine:
        suite = get_task_suite(task_name)
        ep = resolve_endpoint(model_name, base_url=self.base_url, api_key=self.api_key)
        llm = LLMClient(ep, cache_db=self.cache_path)
        return RSITreeEngine(suite=suite, llm=llm, store=self.store, max_workers=6)


def make_handler(app: RSITreeApp):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            pass

        def _send_json(self, payload, status=200):
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, filepath: str, ctype: str):
            if not os.path.exists(filepath):
                self.send_error(404)
                return
            with open(filepath, "rb") as f:
                data = f.read()
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _read_json(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            return json.loads(raw.decode("utf-8") or "{}")

        def do_OPTIONS(self):
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()

        def do_GET(self):
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                return self._send_file(os.path.join(app.web_dir, "index.html"), "text/html; charset=utf-8")
            if path == "/styles.css":
                return self._send_file(os.path.join(app.web_dir, "styles.css"), "text/css; charset=utf-8")
            if path == "/app.js":
                return self._send_file(os.path.join(app.web_dir, "app.js"), "application/javascript; charset=utf-8")

            if path == "/api/meta":
                return self._send_json({
                    "tasks": list_task_suites(),
                    "models": list(DEFAULT_ENDPOINTS.keys()),
                })

            if path == "/api/runs":
                return self._send_json({"runs": app.store.list_runs()})

            if path.startswith("/api/runs/") and path.endswith("/tree"):
                run_id = path.split("/")[3]
                run = app.store.get_run(run_id)
                if not run:
                    return self._send_json({"error": "Run not found"}, 404)
                nodes = [n.to_dict() for n in app.store.list_nodes(run_id)]
                swaps = app.store.list_editor_swaps(run_id)
                return self._send_json({"run": run, "nodes": nodes, "editor_swaps": swaps})

            if path.startswith("/api/nodes/"):
                node_id = path.split("/")[3]
                node = app.store.get_node(node_id)
                if not node:
                    return self._send_json({"error": "Node not found"}, 404)
                return self._send_json({"node": node.to_dict()})

            self.send_error(404)

        def do_POST(self):
            parsed = urlparse(self.path)
            path = parsed.path
            try:
                body = self._read_json()

                if path == "/api/seed-demo":
                    run_id = seed_synthetic_demo(app.store.db_path)
                    return self._send_json({"run_id": run_id})

                if path == "/api/step":
                    run_id = body["run_id"]
                    parent_id = body["parent_id"]
                    run = app.store.get_run(run_id)
                    parent = app.store.get_node(parent_id)
                    if not run or not parent:
                        return self._send_json({"error": "Invalid run_id or parent_id"}, 404)
                    eng = app._make_engine(run["task_name"], run["model_name"])
                    child = eng.step_rsitree(
                        parent=parent,
                        generation=parent.generation + 1,
                        branch_label=body.get("branch_label", f"live-g{parent.generation + 1}"),
                        num_patches=int(body.get("num_patches", 3)),
                    )
                    eng.evaluate_node(child, splits=("test",))
                    app.store.save_node(child)
                    return self._send_json({"node": child.to_dict()})

                if path == "/api/fork":
                    parent_id = body["parent_id"]
                    parent = app.store.get_node(parent_id)
                    if not parent:
                        return self._send_json({"error": "Invalid parent_id"}, 404)
                    run = app.store.get_run(parent.run_id)
                    eng = app._make_engine(run["task_name"], run["model_name"])
                    child = eng.human_fork(
                        parent_id=parent_id,
                        selected_patch_ids=body.get("selected_patch_ids"),
                        custom_rule_title=body.get("custom_rule_title", ""),
                        custom_rule_content=body.get("custom_rule_content", ""),
                        custom_tool_title=body.get("custom_tool_title", ""),
                        custom_tool_code=body.get("custom_tool_code", ""),
                        evaluate_test=True,
                    )
                    return self._send_json({"node": child.to_dict()})

                if path == "/api/editor-swap":
                    run_id = body["run_id"]
                    evolved_node_id = body["evolved_node_id"]
                    target_node_id = body.get("target_node_id")
                    run = app.store.get_run(run_id)
                    if not run:
                        return self._send_json({"error": "Run not found"}, 404)
                    eng = app._make_engine(run["task_name"], run["model_name"])
                    res = eng.run_editor_swap(run_id, evolved_node_id, target_node_id)
                    return self._send_json({"swap": res})

                return self._send_json({"error": "Unknown endpoint"}, 404)
            except Exception as exc:
                traceback.print_exc()
                return self._send_json({"error": str(exc)}, 500)

    return Handler


def serve(
    db_path: str = "data/rsitree.sqlite3",
    cache_path: str = "data/llm_cache.sqlite3",
    host: str = "127.0.0.1",
    port: int = 8765,
    seed_if_empty: bool = False,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
) -> None:
    app = RSITreeApp(db_path=db_path, cache_path=cache_path, base_url=base_url, api_key=api_key)
    if seed_if_empty and not app.store.list_runs():
        run_id = seed_synthetic_demo(db_path)
        print(f"Seeded offline synthetic demo trajectory '{run_id}' into {db_path}", flush=True)
    httpd = ThreadingHTTPServer((host, port), make_handler(app))
    print(f"RSITree workbench listening on http://{host}:{port} (db={db_path})", flush=True)
    httpd.serve_forever()
