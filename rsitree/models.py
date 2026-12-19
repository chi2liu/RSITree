from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional


@dataclass
class Patch:
    patch_id: str
    kind: str  # "rule" | "tool" | "meta"
    title: str
    content: str
    rationale: str = ""
    status: str = "proposed"  # proposed | keep | overfit | harmful | redundant | conflict
    train_delta: float = 0.0
    val_delta: float = 0.0
    fixed_train: List[str] = field(default_factory=list)
    broken_train: List[str] = field(default_factory=list)
    fixed_val: List[str] = field(default_factory=list)
    broken_val: List[str] = field(default_factory=list)
    token_delta: float = 0.0
    llm_calls_for_attr: int = 0
    sandbox_error: Optional[str] = None
    selected: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Patch":
        return cls(**d)


@dataclass
class CaseResult:
    item_id: str
    split: str
    passed: bool
    raw_output: str
    final_output: str
    expected: Any
    error_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    tool_applied: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AgentNode:
    node_id: str
    run_id: str
    parent_id: Optional[str]
    generation: int
    branch_label: str
    merge_mode: str  # seed | linear | whole_val | rsitree | human_fork
    base_prompt: str
    meta_prompt: str
    prompt_rules: List[Patch] = field(default_factory=list)
    python_tools: List[Patch] = field(default_factory=list)
    meta_rules: List[Patch] = field(default_factory=list)
    candidate_patches: List[Patch] = field(default_factory=list)
    rejected_history: List[Dict[str, Any]] = field(default_factory=list)
    train_score: float = 0.0
    val_score: float = 0.0
    test_score: Optional[float] = None
    avg_tokens: float = 0.0
    prompt_chars: int = 0
    total_llm_calls: int = 0
    notes: str = ""
    created_at: str = ""
    case_results: Dict[str, List[Dict[str, Any]]] = field(default_factory=dict)

    def active_system_prompt(self, extra_rule: Optional[Patch] = None) -> str:
        rules = self.prompt_rules if extra_rule is None else [*self.prompt_rules, extra_rule]
        parts = [self.base_prompt.strip()]
        if rules:
            parts.append("\nLearned Task Rules:")
            for idx, rule in enumerate(rules, 1):
                parts.append(f"{idx}. [{rule.title}] {rule.content.strip()}")
        return "\n".join(parts)

    def active_meta_prompt(self) -> str:
        parts = [self.meta_prompt.strip()]
        if self.meta_rules:
            parts.append("\nLearned Self-Improvement Directives:")
            for idx, rule in enumerate(self.meta_rules, 1):
                parts.append(f"{idx}. [{rule.title}] {rule.content.strip()}")
        return "\n".join(parts)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "AgentNode":
        d = dict(d)
        for k in ("prompt_rules", "python_tools", "meta_rules", "candidate_patches"):
            d[k] = [Patch.from_dict(p) if isinstance(p, dict) else p for p in d.get(k, [])]
        return cls(**d)
