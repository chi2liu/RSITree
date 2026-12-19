"""Core RSITree RSI engine: atomic proposal, counterfactual patch attribution, selective merge, and editor-swap probing."""
from __future__ import annotations

import concurrent.futures
import copy
import json
import re
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .llm_client import LLMClient
from .models import AgentNode, CaseResult, Patch
from .sandbox import run_tools_sandboxed, validate_tool_code
from .storage import RSITreeStore
from .tasks import TaskItem, TaskSuite


def _extract_json_block(text: str) -> Optional[Dict[str, Any]]:
    text = (text or "").strip()
    if not text:
        return None
    # Try direct parse
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    # Try fenced json block
    m = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if m:
        try:
            obj = json.loads(m.group(1))
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    # Fallback outermost braces
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            obj = json.loads(text[start : end + 1])
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    return None


class RSITreeEngine:
    def __init__(
        self,
        suite: TaskSuite,
        llm: LLMClient,
        store: RSITreeStore,
        max_workers: int = 8,
    ):
        self.suite = suite
        self.llm = llm
        self.store = store
        self.max_workers = max_workers

    # ------------------------------------------------------------------
    # Evaluation helpers
    # ------------------------------------------------------------------
    def _eval_single(
        self,
        item: TaskItem,
        sys_prompt: str,
        tool_codes: List[str],
        cached_raw: Optional[str] = None,
    ) -> CaseResult:
        if cached_raw is not None:
            raw_out = cached_raw
            pt, ct, lat = 0, 0, 0.0
        else:
            resp = self.llm.chat(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": item.prompt},
                ],
                temperature=0.0,
                max_tokens=1536,
                use_cache=True,
            )
            raw_out = resp.content
            pt, ct, lat = resp.prompt_tokens, resp.completion_tokens, resp.latency_ms

        final_out, applied, tool_err = run_tools_sandboxed(tool_codes, raw_out, item.prompt)
        if tool_err:
            passed = False
            reason = f"Tool sandbox error: {tool_err}"
        else:
            passed, reason = self.suite.evaluate_item(item, final_out)

        return CaseResult(
            item_id=item.item_id,
            split=item.split,
            passed=passed,
            raw_output=raw_out,
            final_output=final_out,
            expected=item.expected,
            error_reason=reason,
            prompt_tokens=pt,
            completion_tokens=ct,
            latency_ms=lat,
            tool_applied=applied,
        )

    def evaluate_config(
        self,
        sys_prompt: str,
        tool_codes: List[str],
        items: List[TaskItem],
        cached_raw_map: Optional[Dict[str, str]] = None,
    ) -> Tuple[float, List[CaseResult], float]:
        if not items:
            return 0.0, [], 0.0
        results: List[CaseResult] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            futs = [
                ex.submit(
                    self._eval_single,
                    it,
                    sys_prompt,
                    tool_codes,
                    cached_raw_map.get(it.item_id) if cached_raw_map else None,
                )
                for it in items
            ]
            for f in futs:
                results.append(f.result())
        # Preserve item order
        order = {it.item_id: idx for idx, it in enumerate(items)}
        results.sort(key=lambda r: order[r.item_id])
        acc = sum(1 for r in results if r.passed) / len(results)
        avg_tok = sum(r.prompt_tokens + r.completion_tokens for r in results) / len(results)
        return acc, results, avg_tok

    def evaluate_node(self, node: AgentNode, splits: Tuple[str, ...] = ("train", "val")) -> AgentNode:
        sys_prompt = node.active_system_prompt()
        tool_codes = [t.content for t in node.python_tools]
        node.prompt_chars = len(sys_prompt) + sum(len(c) for c in tool_codes)

        tok_acc = []
        for sp in splits:
            items = self.suite.items(sp)
            acc, res, avg_tok = self.evaluate_config(sys_prompt, tool_codes, items)
            node.case_results[sp] = [r.to_dict() for r in res]
            if sp == "train":
                node.train_score = round(acc, 4)
                tok_acc.append(avg_tok)
            elif sp == "val":
                node.val_score = round(acc, 4)
                tok_acc.append(avg_tok)
            elif sp == "test":
                node.test_score = round(acc, 4)
        if tok_acc:
            node.avg_tokens = round(sum(tok_acc) / len(tok_acc), 1)
        return node

    # ------------------------------------------------------------------
    # Atomic Self-Edit Proposal (Meta-Improver)
    # ------------------------------------------------------------------
    def propose_patches(
        self,
        parent: AgentNode,
        num_patches: int = 3,
        include_negative_memory: bool = True,
        temperature: float = 0.4,
        editor_node: Optional[AgentNode] = None,
    ) -> List[Patch]:
        editor = editor_node or parent
        train_cases = parent.case_results.get("train", [])
        failures = [c for c in train_cases if not c["passed"]][:6]
        if not failures:
            # Even if train is 100%, let editor try to simplify or harden
            failures = train_cases[:3]

        item_lookup = {it.item_id: it.prompt for it in self.suite.items("train")}
        fail_lines = []
        for c in failures:
            prompt_snip = item_lookup.get(c["item_id"], "")[:220]
            fail_lines.append(
                f"- [{c['item_id']}] Input: {prompt_snip}\n"
                f"  Output: {str(c['final_output'])[:200]}\n"
                f"  Expected: {json.dumps(c['expected'])[:200]}\n"
                f"  Error: {c['error_reason']}"
            )

        neg_block = ""
        if include_negative_memory and editor.rejected_history:
            recent_rej = editor.rejected_history[-6:]
            neg_lines = [
                f"- REJECTED ({r['status']}): [{r['kind']}] {r['title']} -> {r['reason']}"
                for r in recent_rej
            ]
            neg_block = "\nPreviously Rejected Patches (DO NOT repeat these mistakes):\n" + "\n".join(neg_lines) + "\n"

        existing_rules = "\n".join(f"- [{r.title}] {r.content}" for r in parent.prompt_rules) or "(none)"
        existing_tools = "\n".join(f"- [{t.title}]\n{t.content}" for t in parent.python_tools) or "(none)"

        user_prompt = (
            f"Task: {self.suite.name} — {self.suite.description}\n"
            f"Current Train Accuracy: {parent.train_score:.1%}\n\n"
            f"Current Base Prompt:\n{parent.base_prompt}\n\n"
            f"Current Active Task Rules:\n{existing_rules}\n\n"
            f"Current Active Python Tools:\n{existing_tools}\n\n"
            f"Sample Training Failures:\n" + "\n".join(fail_lines) + "\n"
            f"{neg_block}\n"
            f"Propose EXACTLY {num_patches} independent atomic patches in strict JSON format:\n"
            "{\n"
            '  "patches": [\n'
            "    {\n"
            '      "kind": "rule" | "tool" | "meta",\n'
            '      "title": "short descriptive title (3-6 words)",\n'
            '      "content": "for rule/meta: 1-3 concise sentences; for tool: complete Python code defining def transform(raw_output, task_input): ... returning cleaned str using only stdlib modules (re, json, math, datetime, collections, string)",\n'
            '      "rationale": "why this patch fixes the failure pattern without overfitting"\n'
            "    }\n"
            "  ]\n"
            "}\n"
            "Requirements:\n"
            "1. Include at least one 'rule' patch and at least one 'tool' patch when output formatting, parsing, date/unit conversion, or constraint cleanup can be handled deterministically in Python.\n"
            "2. You may include at most one 'meta' patch that refines how the editor itself diagnoses failures.\n"
            "3. Each patch MUST be self-contained and testable independently.\n"
            "4. Return ONLY valid JSON."
        )

        resp = self.llm.chat(
            [
                {"role": "system", "content": editor.active_meta_prompt()},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            max_tokens=2400,
            use_cache=(temperature == 0.0),
        )
        parsed = _extract_json_block(resp.content)
        patches: List[Patch] = []
        if parsed and isinstance(parsed.get("patches"), list):
            for idx, p in enumerate(parsed["patches"][:num_patches]):
                kind = str(p.get("kind", "rule")).strip().lower()
                if kind not in ("rule", "tool", "meta"):
                    kind = "rule"
                content = str(p.get("content", "")).strip()
                if not content:
                    continue
                patches.append(
                    Patch(
                        patch_id=f"p_{uuid.uuid4().hex[:8]}",
                        kind=kind,
                        title=str(p.get("title", f"Patch {idx+1}")).strip()[:80],
                        content=content,
                        rationale=str(p.get("rationale", "")).strip()[:280],
                    )
                )
        return patches

    # ------------------------------------------------------------------
    # Counterfactual Patch Attribution (with Zero-LLM Replay for tools)
    # ------------------------------------------------------------------
    def attribute_patch(
        self,
        parent: AgentNode,
        patch: Patch,
        two_stage_rule_screen: bool = True,
    ) -> Patch:
        p = copy.deepcopy(patch)
        parent_tr = {c["item_id"]: c for c in parent.case_results.get("train", [])}
        parent_va = {c["item_id"]: c for c in parent.case_results.get("val", [])}
        tr_items = self.suite.items("train")
        va_items = self.suite.items("val")

        calls_before = self.llm.call_count

        if p.kind == "tool":
            ok, msg = validate_tool_code(p.content)
            if not ok:
                p.status = "harmful"
                p.sandbox_error = msg
                p.llm_calls_for_attr = 0
                return p
            # Zero-LLM-Cost Cached Replay over parent's raw LLM outputs!
            tool_codes = [t.content for t in parent.python_tools] + [p.content]
            tr_raw = {cid: c["raw_output"] for cid, c in parent_tr.items()}
            va_raw = {cid: c["raw_output"] for cid, c in parent_va.items()}
            tr_acc, tr_res, _ = self.evaluate_config(parent.active_system_prompt(), tool_codes, tr_items, cached_raw_map=tr_raw)
            va_acc, va_res, _ = self.evaluate_config(parent.active_system_prompt(), tool_codes, va_items, cached_raw_map=va_raw)
            p.token_delta = 0.0
            p.llm_calls_for_attr = 0
            # Check if any sandbox runtime error happened
            sb_errs = [r.error_reason for r in (tr_res + va_res) if r.error_reason.startswith("Tool sandbox error:")]
            if sb_errs:
                p.sandbox_error = sb_errs[0]

        elif p.kind == "rule":
            sys_prompt = parent.active_system_prompt(extra_rule=p)
            tool_codes = [t.content for t in parent.python_tools]

            # Screen failures and up to four previously passing cases.
            if two_stage_rule_screen and parent_tr:
                fail_ids = [cid for cid, c in parent_tr.items() if not c["passed"]]
                pass_ids = [cid for cid, c in parent_tr.items() if c["passed"]][:4]
                if fail_ids:
                    screen_ids = set(fail_ids + pass_ids)
                    screen_items = [it for it in tr_items if it.item_id in screen_ids]
                    _, scr_res, scr_tok = self.evaluate_config(sys_prompt, tool_codes, screen_items)
                    fixed_scr = [r.item_id for r in scr_res if r.passed and not parent_tr[r.item_id]["passed"]]
                    broken_scr = [r.item_id for r in scr_res if (not r.passed) and parent_tr[r.item_id]["passed"]]
                    if not fixed_scr and len(broken_scr) == 0:
                        # Zero improvement even on failing train items -> redundant, skip val!
                        p.status = "redundant"
                        p.train_delta = 0.0
                        p.val_delta = 0.0
                        p.token_delta = round(scr_tok - parent.avg_tokens, 1)
                        p.llm_calls_for_attr = self.llm.call_count - calls_before
                        return p
                    if len(broken_scr) > len(fixed_scr) and not fixed_scr:
                        p.status = "harmful"
                        p.broken_train = broken_scr
                        p.train_delta = round(-len(broken_scr) / max(len(tr_items), 1), 4)
                        p.val_delta = 0.0
                        p.token_delta = round(scr_tok - parent.avg_tokens, 1)
                        p.llm_calls_for_attr = self.llm.call_count - calls_before
                        return p

            tr_acc, tr_res, tr_tok = self.evaluate_config(sys_prompt, tool_codes, tr_items)
            va_acc, va_res, va_tok = self.evaluate_config(sys_prompt, tool_codes, va_items)
            p.token_delta = round(((tr_tok + va_tok) / 2.0) - parent.avg_tokens, 1)
            p.llm_calls_for_attr = self.llm.call_count - calls_before

        else:  # meta patch: lightweight quality check
            # Test whether adding this meta directive produces a valid higher-val proposal on parent
            if len(p.content) < 20 or any(r.content.strip().lower() == p.content.strip().lower() for r in parent.meta_rules):
                p.status = "redundant"
                p.llm_calls_for_attr = 0
                return p
            # Admit concise, non-duplicate meta directive if it targets generalizable error patterns
            # We verify meta patches empirically via Editor-Swap Probe and keep at most 1 per generation
            temp_editor = copy.deepcopy(parent)
            temp_editor.meta_rules.append(p)
            probe_patches = self.propose_patches(parent, num_patches=1, include_negative_memory=True, temperature=0.0, editor_node=temp_editor)
            if probe_patches and probe_patches[0].kind in ("rule", "tool"):
                probe_attr = self.attribute_patch(parent, probe_patches[0], two_stage_rule_screen=True)
                p.train_delta = probe_attr.train_delta
                p.val_delta = probe_attr.val_delta
                p.fixed_val = probe_attr.fixed_val
                p.broken_val = probe_attr.broken_val
                p.llm_calls_for_attr = self.llm.call_count - calls_before
                if probe_attr.val_delta > 0 or (probe_attr.val_delta == 0 and probe_attr.train_delta > 0 and not probe_attr.broken_val):
                    p.status = "keep"
                elif probe_attr.val_delta < 0:
                    p.status = "harmful"
                else:
                    p.status = "redundant"
            else:
                p.status = "redundant"
                p.llm_calls_for_attr = self.llm.call_count - calls_before
            return p

        # Compute exact diffs for rule & tool patches
        p.train_delta = round(tr_acc - parent.train_score, 4)
        p.val_delta = round(va_acc - parent.val_score, 4)
        p.fixed_train = [r.item_id for r in tr_res if r.passed and not parent_tr.get(r.item_id, {}).get("passed", False)]
        p.broken_train = [r.item_id for r in tr_res if (not r.passed) and parent_tr.get(r.item_id, {}).get("passed", False)]
        p.fixed_val = [r.item_id for r in va_res if r.passed and not parent_va.get(r.item_id, {}).get("passed", False)]
        p.broken_val = [r.item_id for r in va_res if (not r.passed) and parent_va.get(r.item_id, {}).get("passed", False)]

        # 4-way classification
        if p.sandbox_error or p.val_delta < 0 or (p.train_delta < 0 and p.val_delta <= 0):
            if p.train_delta > 0 and p.val_delta < 0:
                p.status = "overfit"
            else:
                p.status = "harmful"
        elif p.val_delta > 0:
            p.status = "keep"
        elif p.train_delta > 0 and p.val_delta == 0:
            # Strict overfit vs modest generalization tie-break:
            # If val is already >= 0.99 or train fixed >= 2 with 0 val regressions, allow keep;
            # otherwise flag as overfit when val shows zero lift despite train gain.
            if parent.val_score >= 0.99 and len(p.broken_val) == 0:
                p.status = "keep"
            elif len(p.fixed_train) >= 2 and len(p.broken_val) == 0 and len(p.broken_train) == 0 and p.kind == "tool":
                p.status = "keep"
            else:
                p.status = "overfit"
        else:
            p.status = "redundant"

        return p

    # ------------------------------------------------------------------
    # Selective Merge with Coupling / Conflict Detection
    # ------------------------------------------------------------------
    def _build_child(
        self,
        parent: AgentNode,
        selected_patches: List[Patch],
        all_candidates: List[Patch],
        merge_mode: str,
        branch_label: str,
        generation: int,
        notes: str = "",
    ) -> AgentNode:
        child = AgentNode(
            node_id=f"n_{uuid.uuid4().hex[:8]}",
            run_id=parent.run_id,
            parent_id=parent.node_id,
            generation=generation,
            branch_label=branch_label,
            merge_mode=merge_mode,
            base_prompt=parent.base_prompt,
            meta_prompt=parent.meta_prompt,
            prompt_rules=copy.deepcopy(parent.prompt_rules),
            python_tools=copy.deepcopy(parent.python_tools),
            meta_rules=copy.deepcopy(parent.meta_rules),
            candidate_patches=copy.deepcopy(all_candidates),
            rejected_history=copy.deepcopy(parent.rejected_history),
            notes=notes,
        )
        sel_ids = {p.patch_id for p in selected_patches}
        for cp in child.candidate_patches:
            cp.selected = cp.patch_id in sel_ids
            if not cp.selected and cp.status in ("overfit", "harmful", "redundant", "conflict"):
                child.rejected_history.append({
                    "kind": cp.kind,
                    "title": cp.title,
                    "status": cp.status,
                    "reason": (
                        f"train_delta={cp.train_delta:+.1%}, val_delta={cp.val_delta:+.1%}, "
                        f"broken_val={len(cp.broken_val)}"
                        + (f", err={cp.sandbox_error}" if cp.sandbox_error else "")
                    ),
                })

        for p in selected_patches:
            if p.kind == "rule":
                child.prompt_rules.append(copy.deepcopy(p))
            elif p.kind == "tool":
                child.python_tools.append(copy.deepcopy(p))
            elif p.kind == "meta":
                child.meta_rules.append(copy.deepcopy(p))

        self.evaluate_node(child, splits=("train", "val"))
        return child

    def step_rsitree(
        self,
        parent: AgentNode,
        generation: int,
        branch_label: str = "main",
        num_patches: int = 3,
        include_negative_memory: bool = True,
        temperature: float = 0.4,
    ) -> AgentNode:
        calls_start = self.llm.call_count
        candidates = self.propose_patches(
            parent,
            num_patches=num_patches,
            include_negative_memory=include_negative_memory,
            temperature=temperature,
        )
        attributed = [self.attribute_patch(parent, p) for p in candidates]
        keeps = [p for p in attributed if p.status == "keep"]
        keeps.sort(key=lambda p: (p.val_delta, p.train_delta, -p.token_delta), reverse=True)

        if not keeps:
            # No positive patch -> record diagnostic node without polluting prompt/tools
            child = self._build_child(
                parent=parent,
                selected_patches=[],
                all_candidates=attributed,
                merge_mode="rsitree",
                branch_label=branch_label,
                generation=generation,
                notes="All proposed patches rejected by attribution gate; parent state preserved.",
            )
            child.total_llm_calls = self.llm.call_count - calls_start
            self.store.save_node(child)
            return child

        # Try merging all keeps; check for cross-patch conflict
        merged = self._build_child(
            parent=parent,
            selected_patches=keeps,
            all_candidates=attributed,
            merge_mode="rsitree",
            branch_label=branch_label,
            generation=generation,
            notes=f"Selectively merged {len(keeps)}/{len(attributed)} attributed patches.",
        )

        best_single_val = max(parent.val_score + p.val_delta for p in keeps)
        if len(keeps) > 1 and merged.val_score + 1e-6 < best_single_val:
            # Conflict detected! Keep only the strongest non-conflicting greedy subset
            chosen = [keeps[0]]
            for cand in keeps[1:]:
                trial = self._build_child(
                    parent=parent,
                    selected_patches=chosen + [cand],
                    all_candidates=attributed,
                    merge_mode="rsitree",
                    branch_label=branch_label,
                    generation=generation,
                )
                if trial.val_score >= parent.val_score + chosen[0].val_delta:
                    chosen.append(cand)
                else:
                    for cp in attributed:
                        if cp.patch_id == cand.patch_id:
                            cp.status = "conflict"
            merged = self._build_child(
                parent=parent,
                selected_patches=chosen,
                all_candidates=attributed,
                merge_mode="rsitree",
                branch_label=branch_label,
                generation=generation,
                notes=f"Conflict resolved: merged {len(chosen)}/{len(keeps)} non-conflicting keep patches.",
            )

        merged.total_llm_calls = self.llm.call_count - calls_start
        self.store.save_node(merged)
        return merged

    def step_whole_bundle(
        self,
        parent: AgentNode,
        generation: int,
        mode: str,  # "linear" or "whole_val"
        num_patches: int = 3,
        temperature: float = 0.4,
    ) -> AgentNode:
        """Baseline: monolithic whole-bundle acceptance (linear = train-only; whole_val = val-gated whole bundle)."""
        calls_start = self.llm.call_count
        candidates = self.propose_patches(
            parent,
            num_patches=num_patches,
            include_negative_memory=False,
            temperature=temperature,
        )
        # Filter only syntactically invalid tool code so sandbox doesn't crash the whole bundle
        valid_bundle = []
        for p in candidates:
            if p.kind == "tool":
                ok, msg = validate_tool_code(p.content)
                if not ok:
                    p.status = "harmful"
                    p.sandbox_error = msg
                    continue
            p.status = "proposed"
            valid_bundle.append(p)

        trial = self._build_child(
            parent=parent,
            selected_patches=valid_bundle,
            all_candidates=candidates,
            merge_mode=mode,
            branch_label="main",
            generation=generation,
        )

        accept = False
        if mode == "linear":
            accept = trial.train_score >= parent.train_score
        elif mode == "whole_val":
            accept = trial.val_score > parent.val_score or (
                trial.val_score == parent.val_score and trial.train_score > parent.train_score
            )

        if accept:
            trial.notes = f"{mode}: accepted entire bundle ({len(valid_bundle)} patches)."
            trial.total_llm_calls = self.llm.call_count - calls_start
            self.store.save_node(trial)
            return trial
        else:
            kept = self._build_child(
                parent=parent,
                selected_patches=[],
                all_candidates=candidates,
                merge_mode=mode,
                branch_label="main",
                generation=generation,
                notes=f"{mode}: rejected entire bundle (train={trial.train_score:.1%}, val={trial.val_score:.1%}).",
            )
            kept.total_llm_calls = self.llm.call_count - calls_start
            self.store.save_node(kept)
            return kept

    # ------------------------------------------------------------------
    # Full Multi-Generation Run Driver
    # ------------------------------------------------------------------
    def run_experiment(
        self,
        run_id: str,
        title: str,
        mode: str,  # seed | linear | whole_val | rsitree | rsitree_noneg
        generations: int = 4,
        num_patches: int = 3,
    ) -> List[AgentNode]:
        self.store.save_run(run_id, title, self.suite.name, self.llm.endpoint.name, mode)
        seed = AgentNode(
            node_id=f"{run_id}_g0",
            run_id=run_id,
            parent_id=None,
            generation=0,
            branch_label="seed",
            merge_mode="seed",
            base_prompt=self.suite.base_prompt,
            meta_prompt=self.suite.meta_prompt,
            notes="Initial seed agent (G0).",
        )
        self.evaluate_node(seed, splits=("train", "val", "test"))
        self.store.save_node(seed)
        nodes = [seed]

        if mode == "seed":
            self._finalize_run_summary(run_id, title, mode, nodes)
            return nodes

        current = seed
        best_node = seed
        stalls = 0
        for gen in range(1, generations + 1):
            if mode in ("rsitree", "rsitree_noneg"):
                # Branch from best ancestor if stalled
                parent = best_node if stalls >= 1 else current
                b_label = f"branch-{gen}" if parent.node_id != current.node_id else "main"
                child = self.step_rsitree(
                    parent=parent,
                    generation=gen,
                    branch_label=b_label,
                    num_patches=num_patches,
                    include_negative_memory=(mode == "rsitree"),
                    temperature=0.35 + 0.1 * stalls,
                )
                if child.val_score > best_node.val_score or (
                    child.val_score == best_node.val_score and child.train_score > best_node.train_score
                ):
                    best_node = child
                    current = child
                    stalls = 0
                else:
                    current = child
                    stalls += 1
            else:
                child = self.step_whole_bundle(
                    parent=current,
                    generation=gen,
                    mode=mode,
                    num_patches=num_patches,
                    temperature=0.35,
                )
                current = child
                if mode == "linear":
                    best_node = child
                elif child.val_score > best_node.val_score or (
                    child.val_score == best_node.val_score and child.train_score > best_node.train_score
                ):
                    best_node = child
            nodes.append(child)

        # Evaluate final selected best node on locked test split
        if best_node.test_score is None:
            self.evaluate_node(best_node, splits=("test",))
            self.store.save_node(best_node)
        # Also evaluate last node on test split so trajectories can be inspected
        if nodes[-1].test_score is None:
            self.evaluate_node(nodes[-1], splits=("test",))
            self.store.save_node(nodes[-1])

        self._finalize_run_summary(run_id, title, mode, nodes, best_node=best_node)
        return nodes

    def _finalize_run_summary(
        self,
        run_id: str,
        title: str,
        mode: str,
        nodes: List[AgentNode],
        best_node: Optional[AgentNode] = None,
    ) -> None:
        seed = nodes[0]
        best = best_node or nodes[-1]
        status_counts = {"keep": 0, "overfit": 0, "harmful": 0, "redundant": 0, "conflict": 0}
        tool_zero_llm = 0
        for n in nodes[1:]:
            for cp in n.candidate_patches:
                if cp.status in status_counts:
                    status_counts[cp.status] += 1
                if cp.kind == "tool" and cp.llm_calls_for_attr == 0:
                    tool_zero_llm += 1
        summary = {
            "seed_train": seed.train_score,
            "seed_val": seed.val_score,
            "seed_test": seed.test_score,
            "best_node_id": best.node_id,
            "best_train": best.train_score,
            "best_val": best.val_score,
            "best_test": best.test_score,
            "seed_tokens": seed.avg_tokens,
            "best_tokens": best.avg_tokens,
            "seed_chars": seed.prompt_chars,
            "best_chars": best.prompt_chars,
            "total_nodes": len(nodes),
            "patch_counts": status_counts,
            "tool_zero_llm_replays": tool_zero_llm,
        }
        self.store.save_run(run_id, title, self.suite.name, self.llm.endpoint.name, mode, summary=summary)

    # ------------------------------------------------------------------
    # Interactive Human-in-the-Loop Fork & Custom Cherry-Pick
    # ------------------------------------------------------------------
    def human_fork(
        self,
        parent_id: str,
        selected_patch_ids: Optional[List[str]] = None,
        custom_rule_title: str = "",
        custom_rule_content: str = "",
        custom_tool_title: str = "",
        custom_tool_code: str = "",
        evaluate_test: bool = True,
    ) -> AgentNode:
        parent = self.store.get_node(parent_id)
        if not parent:
            raise ValueError(f"Unknown parent node: {parent_id}")

        base_node = parent
        chosen: List[Patch] = []
        if selected_patch_ids is not None:
            if parent.parent_id and not custom_rule_content.strip() and not custom_tool_code.strip():
                anc = self.store.get_node(parent.parent_id)
                if anc is not None:
                    base_node = anc
            id_set = set(selected_patch_ids)
            for cp in parent.candidate_patches:
                if cp.patch_id in id_set:
                    chosen.append(copy.deepcopy(cp))

        if custom_rule_content.strip():
            chosen.append(
                Patch(
                    patch_id=f"h_{uuid.uuid4().hex[:8]}",
                    kind="rule",
                    title=custom_rule_title.strip() or "Human Rule",
                    content=custom_rule_content.strip(),
                    rationale="Human-in-the-loop edit via RSITree workbench",
                    status="keep",
                    selected=True,
                )
            )
        if custom_tool_code.strip():
            ok, msg = validate_tool_code(custom_tool_code)
            if not ok:
                raise ValueError(f"Invalid custom tool code: {msg}")
            chosen.append(
                Patch(
                    patch_id=f"h_{uuid.uuid4().hex[:8]}",
                    kind="tool",
                    title=custom_tool_title.strip() or "Human Tool",
                    content=custom_tool_code.strip(),
                    rationale="Human-in-the-loop Python tool via RSITree workbench",
                    status="keep",
                    selected=True,
                )
            )

        existing = self.store.list_nodes(base_node.run_id)
        next_gen = max((n.generation for n in existing), default=base_node.generation) + 1
        child = self._build_child(
            parent=base_node,
            selected_patches=chosen,
            all_candidates=chosen,
            merge_mode="human_fork",
            branch_label="human-fork",
            generation=next_gen,
            notes=f"Human-steered fork from {base_node.node_id} with {len(chosen)} patch(es).",
        )
        if evaluate_test:
            self.evaluate_node(child, splits=("test",))
        self.store.save_node(child)
        return child

    # ------------------------------------------------------------------
    # Editor-Swap Recursive Self-Improvement Probe
    # ------------------------------------------------------------------
    def run_editor_swap(self, run_id: str, evolved_node_id: str, target_node_id: Optional[str] = None) -> Dict[str, Any]:
        """Compare seed editor (G0) vs evolved editor (Gt) on the exact same target snapshot."""
        nodes = self.store.list_nodes(run_id)
        if not nodes:
            raise ValueError(f"No nodes for run {run_id}")
        seed = nodes[0]
        evolved = self.store.get_node(evolved_node_id)
        target = self.store.get_node(target_node_id) if target_node_id else seed
        if not evolved or not target:
            raise ValueError("Invalid evolved or target node id")

        seed_props = self.propose_patches(target, num_patches=3, include_negative_memory=False, temperature=0.0, editor_node=seed)
        seed_attrs = [self.attribute_patch(target, p) for p in seed_props]

        evo_props = self.propose_patches(target, num_patches=3, include_negative_memory=True, temperature=0.0, editor_node=evolved)
        evo_attrs = [self.attribute_patch(target, p) for p in evo_props]

        def _summarize(attrs: List[Patch]) -> Dict[str, Any]:
            n = max(len(attrs), 1)
            keeps = [p for p in attrs if p.status == "keep"]
            best_val = max((p.val_delta for p in attrs), default=0.0)
            mean_val = sum(p.val_delta for p in attrs) / n
            return {
                "num_proposed": len(attrs),
                "keep_count": len(keeps),
                "keep_rate": round(len(keeps) / n, 4),
                "best_val_delta": round(best_val, 4),
                "mean_val_delta": round(mean_val, 4),
                "patches": [p.to_dict() for p in attrs],
            }

        res = {
            "run_id": run_id,
            "target_node_id": target.node_id,
            "seed_node_id": seed.node_id,
            "evolved_node_id": evolved.node_id,
            "seed_editor": _summarize(seed_attrs),
            "evolved_editor": _summarize(evo_attrs),
        }
        res["keep_rate_advantage"] = round(res["evolved_editor"]["keep_rate"] - res["seed_editor"]["keep_rate"], 4)
        res["val_gain_advantage"] = round(res["evolved_editor"]["best_val_delta"] - res["seed_editor"]["best_val_delta"], 4)

        swap_id = f"sw_{uuid.uuid4().hex[:8]}"
        self.store.save_editor_swap(swap_id, run_id, target.node_id, evolved.node_id, seed.node_id, res)
        return res
