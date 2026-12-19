"""AST-checked, subprocess-isolated sandbox for agent-authored Python helper tools."""
from __future__ import annotations

import ast
import json
import subprocess
import sys
from typing import Optional, Tuple

ALLOWED_MODULES = {"re", "json", "math", "datetime", "collections", "string", "statistics", "itertools"}
FORBIDDEN_CALLS = {"open", "exec", "eval", "compile", "__import__", "input", "breakpoint", "globals", "locals", "vars", "getattr", "setattr", "delattr"}
FORBIDDEN_ATTRS = {"__subclasses__", "__globals__", "__builtins__", "__import__", "__code__", "__class__"}


def validate_tool_code(code: str) -> Tuple[bool, str]:
    """Static AST check ensuring the tool defines transform(raw_output, task_input) safely."""
    if not code or not code.strip():
        return False, "Empty tool code"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"

    has_transform = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "transform":
            has_transform = True
        elif isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in ALLOWED_MODULES:
                    return False, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in ALLOWED_MODULES:
                return False, f"Disallowed import from: {node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_CALLS:
                return False, f"Disallowed builtin call: {node.func.id}"
        elif isinstance(node, ast.Attribute) and node.attr in FORBIDDEN_ATTRS:
            return False, f"Disallowed attribute access: {node.attr}"

    if not has_transform:
        return False, "Tool code must define def transform(raw_output, task_input)"
    return True, "ok"


_RUNNER_SCRIPT = r"""
import json, sys, traceback

payload = json.loads(sys.stdin.read())
codes = payload["codes"]
text = payload["raw_output"]
task_input = payload["task_input"]

safe_builtins = {
    "abs": abs, "all": all, "any": any, "bool": bool, "dict": dict,
    "enumerate": enumerate, "filter": filter, "float": float, "int": int,
    "isinstance": isinstance, "len": len, "list": list, "map": map,
    "max": max, "min": min, "range": range, "reversed": reversed,
    "round": round, "set": set, "sorted": sorted, "str": str,
    "sum": sum, "tuple": tuple, "zip": zip, "Exception": Exception,
    "ValueError": ValueError, "TypeError": TypeError, "KeyError": KeyError,
    "IndexError": IndexError, "__import__": __import__,
}

applied = False
errors = []
current = text

for idx, code in enumerate(codes):
    ns = {"__builtins__": safe_builtins}
    try:
        exec(code, ns, ns)
        fn = ns.get("transform")
        if callable(fn):
            out = fn(current, task_input)
            if isinstance(out, str) and out.strip():
                if out != current:
                    applied = True
                current = out
    except Exception as exc:
        errors.append(f"tool_{idx}: {type(exc).__name__}: {exc}")

print(json.dumps({"output": current, "applied": applied, "errors": errors}))
"""


def run_tools_sandboxed(
    codes: list[str],
    raw_output: str,
    task_input: str,
    timeout_sec: float = 1.5,
) -> Tuple[str, bool, Optional[str]]:
    """Run a sequence of validated Python transform tools in an isolated subprocess."""
    if not codes:
        return raw_output, False, None

    valid_codes = []
    for c in codes:
        ok, msg = validate_tool_code(c)
        if not ok:
            return raw_output, False, msg
        valid_codes.append(c)

    payload = json.dumps({
        "codes": valid_codes,
        "raw_output": raw_output,
        "task_input": task_input,
    })
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _RUNNER_SCRIPT],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "sandbox failure").strip()[:240]
            return raw_output, False, err
        res = json.loads(proc.stdout.strip())
        err = "; ".join(res["errors"]) if res.get("errors") else None
        return res.get("output", raw_output), bool(res.get("applied")), err
    except subprocess.TimeoutExpired:
        return raw_output, False, f"Timeout after {timeout_sec}s"
    except Exception as exc:
        return raw_output, False, f"Sandbox error: {exc}"
