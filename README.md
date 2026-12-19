# RSITree: Reviewing Recursive Self-Improvement in Language Agents One Patch at a Time

**RSITree** is a zero-dependency Python runtime and browser workbench for testing, attributing, and selectively merging **Recursive Self-Improvement (RSI)** updates in frozen-weight language agents one patch at a time.

Standard frozen-weight RSI loops propose multiple prompt rules, Python post-processors, and editor directives per step, then accept or reject the entire bundle under a single scalar score. Aggregate scores hide which edit fixed target errors and which introduced prompt bloat, cross-patch conflicts, or silent regressions. RSITree decomposes every proposal into independently evaluated patches before conflict-aware merging and exposes per-item counterfactual evidence in an interactive version-tree UI.

---

## Key Features

- **Modality-Specific Isolated Attribution**: Evaluates candidate `rule` (task prompt), `tool` (Python `transform(raw_output, task_input)` post-processor), and `meta` (self-improvement directive) patches individually against the same parent snapshot.
- **Zero-LLM-Call Post-Processor Replay**: Replays candidate Python `tool` patches over cached raw parent completions inside an AST-checked, subprocess-isolated sandbox (`1.5s` timeout) at **zero additional LLM calls**.
- **Five-Label Taxonomy & Conflict-Aware Merging**: Labels every patch as `Keep`, `Overfit`, `Harmful`, `Redundant`, or `Conflict`, merges non-conflicting subsets in $O(k)$ evaluations, and records rejected summaries as negative memory.
- **Interactive Version-Tree Workbench**: Inspect snapshot trees, patch attribution cards, `Raw` vs. `Final` / `Parent` per-item diffs across `Train`, `Val`, and `Locked Test` splits, non-destructive human forks, and fixed-target **Editor-Swap** probes.
- **Zero Third-Party Runtime Dependencies**: Built entirely on the Python 3.10+ standard library (`http.server`, `sqlite3`, `ast`, `subprocess`, `urllib.request`) and vanilla HTML/CSS/JavaScript.

---

## Installation

Requires **Python 3.10+**:

```bash
git clone https://github.com/chi2liu/RSITree.git
cd RSITree
pip install -e .
```

---

## Quickstart

### 1. Instant Offline Workbench Demo (Zero API Keys Required)

Seed a deterministic synthetic `ExecSQL` trajectory (demonstrating zero-call Python tool replay, rejected harmful/redundant edits, a human fork, and an `Editor-Swap` probe) and open the browser workbench:

```bash
rsitree serve --db data/rsitree.sqlite3 --seed-if-empty --port 8765
```

Then open **`http://127.0.0.1:8765`** in your browser.

### 2. Run a Live Multi-Round RSI Experiment

Connect to any OpenAI-compatible API endpoint (OpenAI, `vLLM`, `SGLang`, `Ollama`, OpenRouter, etc.) via standard environment variables:

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"   # or https://api.openai.com/v1
export OPENAI_API_KEY="your-api-key"               # optional for local vLLM/Ollama

# Run 4 rounds of RSITree RSI on Structured Incident Extraction
rsitree run \
  --run-id struct_ie_demo \
  --task struct_ie \
  --model gpt-4o-mini \
  --mode rsitree \
  --generations 4 \
  --db data/rsitree.sqlite3

# Launch the interactive workbench to inspect the trajectory, fork snapshots, or run +1 live steps
rsitree serve --db data/rsitree.sqlite3 --port 8765
```

Compare against whole-bundle baselines on the same database:

```bash
rsitree run --run-id struct_ie_whole_val --task struct_ie --model gpt-4o-mini --mode whole_val --generations 4 --db data/rsitree.sqlite3
rsitree run --run-id struct_ie_linear    --task struct_ie --model gpt-4o-mini --mode linear    --generations 4 --db data/rsitree.sqlite3
```

Per-model endpoints can also be configured via `RSITREE_<MODEL_SLUG>_BASE_URL` and `RSITREE_<MODEL_SLUG>_API_KEY` (or `--base-url` / `--api-key` CLI flags).

### 3. Docker

```bash
docker build -t rsitree .
docker run -p 8765:8765 rsitree
```

---

## Built-In & Custom Task Suites

RSITree includes three deterministic synthetic benchmarks (`16` train / `12` val / `24` locked test items each):

| Suite ID | Task | Deterministic Validator |
| :--- | :--- | :--- |
| `struct_ie` | Structured Incident Extraction | Strict JSON schema, currency normalization (`EUR`/`GBP` $\to$ `USD`), ISO-8601 date, and severity rules |
| `rule_nlg` | Constrained Technical Summarization | Exact bullet count, word-count window, required/forbidden terms, and closing marker |
| `exec_sql` | Multi-Table Analytical Text-to-SQL | Live in-memory SQLite execution result-set equivalence over a 4-table relational schema |

### Custom JSONL Task Onboarding

Pass any `.jsonl` file directly to `--task path/to/my_task.jsonl`. Each line specifies an item (`split` in `train` / `val` / `test`, `prompt`, and string or JSON `expected` output), with an optional header line setting `base_prompt`:

```jsonl
{"base_prompt": "Extract the order ID and status as JSON.", "description": "Order status extraction"}
{"item_id": "tr_01", "split": "train", "prompt": "Order #A104 shipped yesterday.", "expected": {"id": "A104", "status": "shipped"}}
{"item_id": "va_01", "split": "val",   "prompt": "Order #B209 was cancelled.",    "expected": {"id": "B209", "status": "cancelled"}}
{"item_id": "te_01", "split": "test",  "prompt": "Order #C315 is pending.",       "expected": {"id": "C315", "status": "pending"}}
```

---

## Security & Sandboxing Notes

Candidate Python post-processors (`def transform(raw_output, task_input)`) undergo static `ast` validation allowing only pure standard-library modules (`re`, `json`, `math`, `datetime`, `collections`, `string`, `statistics`, `itertools`), blocking file/network/introspection builtins, and run in isolated `python -I` subprocesses under a `1.5s` wall-clock timeout. When connecting RSITree to untrusted inputs or production traffic, pair human code review with container-level isolation and restrict permissions on the local SQLite database.

---

## Running Tests

```bash
pytest -q
# or with stdlib only:
python3 tests/test_rsitree.py
```

---

## License

Licensed under the [Apache License 2.0](LICENSE).
