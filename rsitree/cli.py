"""CLI entry point for RSITree."""
from __future__ import annotations

import argparse

from .demo_seed import seed_synthetic_demo
from .engine import RSITreeEngine
from .llm_client import LLMClient, resolve_endpoint
from .server import serve
from .storage import RSITreeStore
from .tasks import get_task_suite


def main() -> None:
    parser = argparse.ArgumentParser(
        description="RSITree: Reviewing Recursive Self-Improvement in Language Agents One Patch at a Time"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_srv = sub.add_parser("serve", help="Start the interactive RSITree Web UI")
    p_srv.add_argument("--db", default="data/rsitree.sqlite3", help="SQLite trajectory database path")
    p_srv.add_argument("--cache", default="data/llm_cache.sqlite3", help="SQLite LLM response cache path")
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    p_srv.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    p_srv.add_argument("--seed-if-empty", action="store_true", help="Populate an offline synthetic demo run if DB is empty")
    p_srv.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (overrides OPENAI_BASE_URL)")
    p_srv.add_argument("--api-key", default=None, help="API key (overrides OPENAI_API_KEY)")

    p_seed = sub.add_parser("seed-demo", help="Populate an offline deterministic demo run (zero API keys)")
    p_seed.add_argument("--db", default="data/rsitree.sqlite3", help="SQLite trajectory database path")

    p_run = sub.add_parser("run", help="Run a multi-generation RSI experiment")
    p_run.add_argument("--run-id", required=True, help="Unique identifier for this RSI trajectory")
    p_run.add_argument("--title", default="", help="Display title in the workbench")
    p_run.add_argument("--task", required=True, help="Built-in task (struct_ie, rule_nlg, exec_sql) or path to a .jsonl file")
    p_run.add_argument("--model", default="gpt-4o-mini", help="Any OpenAI-compatible model ID")
    p_run.add_argument(
        "--mode",
        choices=["seed", "linear", "whole_val", "rsitree", "rsitree_noneg"],
        default="rsitree",
    )
    p_run.add_argument("--generations", type=int, default=4)
    p_run.add_argument("--num-patches", type=int, default=3)
    p_run.add_argument("--db", default="data/rsitree.sqlite3")
    p_run.add_argument("--cache", default="data/llm_cache.sqlite3")
    p_run.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (overrides OPENAI_BASE_URL)")
    p_run.add_argument("--api-key", default=None, help="API key (overrides OPENAI_API_KEY)")

    args = parser.parse_args()
    if args.cmd == "serve":
        serve(
            db_path=args.db,
            cache_path=args.cache,
            host=args.host,
            port=args.port,
            seed_if_empty=args.seed_if_empty,
            base_url=args.base_url,
            api_key=args.api_key,
        )
    elif args.cmd == "seed-demo":
        run_id = seed_synthetic_demo(args.db)
        print(f"Seeded deterministic demo trajectory '{run_id}' into {args.db}")
    elif args.cmd == "run":
        store = RSITreeStore(args.db)
        endpoint = resolve_endpoint(args.model, base_url=args.base_url, api_key=args.api_key)
        llm = LLMClient(endpoint, cache_db=args.cache)
        suite = get_task_suite(args.task)
        eng = RSITreeEngine(suite, llm, store)
        title = args.title or f"{suite.name} | {args.model} | {args.mode}"
        nodes = eng.run_experiment(
            args.run_id,
            title,
            args.mode,
            generations=args.generations,
            num_patches=args.num_patches,
        )
        best = max(nodes, key=lambda n: (n.val_score, n.train_score))
        print(
            f"Finished {args.run_id}: G0 test={nodes[0].test_score:.1%} -> "
            f"Best({best.node_id}) val={best.val_score:.1%}, test={best.test_score:.1%}"
        )


if __name__ == "__main__":
    main()
