"""Three deterministic NLP agent benchmarks (StructIE, RuleNLG, ExecSQL) + custom JSONL loader."""
from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple


@dataclass
class TaskItem:
    item_id: str
    split: str  # train | val | test
    prompt: str
    expected: Any
    metadata: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class TaskSuite:
    name: str
    description: str
    base_prompt: str
    meta_prompt: str

    def items(self, split: Optional[str] = None) -> List[TaskItem]:
        raise NotImplementedError

    def evaluate_item(self, item: TaskItem, output: str) -> Tuple[bool, str]:
        raise NotImplementedError


DEFAULT_META_PROMPT = (
    "You are a self-improving agent editor. Analyze the current agent rules, helper Python tools, "
    "recent failure cases on the training split, and previously rejected patches (do NOT repeat rejected patterns). "
    "Propose 3 atomic, independent patches that improve generalization on unseen inputs without hardcoding "
    "training examples or adding redundant verbosity."
)


class StructIESuite(TaskSuite):
    name = "struct_ie"
    description = "Structured incident extraction into normalized JSON (entity, event_type, ISO date, USD amount, severity)."
    base_prompt = (
        "Extract the main corporate or operational incident from the text and return a JSON object with keys: "
        "entity, event_type, date_iso, amount_usd, severity. Return JSON only."
    )
    meta_prompt = DEFAULT_META_PROMPT

    def __init__(self) -> None:
        raw_cases = [
            # --- TRAIN (16) ---
            ("ie_tr_01", "train", "On March 5, 2025, Vertex Cloud suffered a regional outage lasting 6 hours; no financial penalty was reported.", {"entity": "Vertex Cloud", "event_type": "outage", "date_iso": "2025-03-05", "amount_usd": 0, "severity": "medium"}),
            ("ie_tr_02", "train", "Regulators fined Northstar Bank $2.4M on 14/02/2025 (DD/MM/YYYY) for anti-money-laundering lapses.", {"entity": "Northstar Bank", "event_type": "fine", "date_iso": "2025-02-14", "amount_usd": 2400000, "severity": "high"}),
            ("ie_tr_03", "train", "Helios Robotics closed a USD 850k seed funding round on Oct 9th, 2024.", {"entity": "Helios Robotics", "event_type": "funding", "date_iso": "2024-10-09", "amount_usd": 850000, "severity": "low"}),
            ("ie_tr_04", "train", "On 2025.01.22, NovaMed initiated a voluntary recall of 12,000 infusion pumps costing €1.0M (use 1 EUR = 1.10 USD).", {"entity": "NovaMed", "event_type": "recall", "date_iso": "2025-01-22", "amount_usd": 1100000, "severity": "high"}),
            ("ie_tr_05", "train", "Apex Logistics completed its acquisition of DockFlow on April 1, 2025 for $12.5M.", {"entity": "Apex Logistics", "event_type": "acquisition", "date_iso": "2025-04-01", "amount_usd": 12500000, "severity": "low"}),
            ("ie_tr_06", "train", "On 03/06/2024 (DD/MM/YYYY), Cobalt Telecom experienced a minor 15-minute DNS outage with $0 direct loss.", {"entity": "Cobalt Telecom", "event_type": "outage", "date_iso": "2024-06-03", "amount_usd": 0, "severity": "low"}),
            ("ie_tr_07", "train", "UK regulators fined Meridian Energy £400k (1 GBP = 1.25 USD) on Nov 18, 2024 over billing errors.", {"entity": "Meridian Energy", "event_type": "fine", "date_iso": "2024-11-18", "amount_usd": 500000, "severity": "medium"}),
            ("ie_tr_08", "train", "ClearPath AI announced $3.2M in Series A funding on 2025-05-11.", {"entity": "ClearPath AI", "event_type": "funding", "date_iso": "2025-05-11", "amount_usd": 3200000, "severity": "low"}),
            ("ie_tr_09", "train", "On Dec 2nd, 2024, Solis Auto ordered a critical brake recall estimated at $4.5M.", {"entity": "Solis Auto", "event_type": "recall", "date_iso": "2024-12-02", "amount_usd": 4500000, "severity": "high"}),
            ("ie_tr_10", "train", "Stratos Pay hit a severe 18-hour checkout outage on 28/01/2025 (DD/MM/YYYY) with $1.8M in SLA credits.", {"entity": "Stratos Pay", "event_type": "outage", "date_iso": "2025-01-28", "amount_usd": 1800000, "severity": "high"}),
            ("ie_tr_11", "train", "On 2024.09.30, Harbor Health finalized the acquisition of ClinicSync for €2.0M (1 EUR = 1.10 USD).", {"entity": "Harbor Health", "event_type": "acquisition", "date_iso": "2024-09-30", "amount_usd": 2200000, "severity": "low"}),
            ("ie_tr_12", "train", "DataLoom received a $150k administrative fine on Feb 7, 2025 for late disclosure.", {"entity": "DataLoom", "event_type": "fine", "date_iso": "2025-02-07", "amount_usd": 150000, "severity": "low"}),
            ("ie_tr_13", "train", "On May 19, 2024, BioPulse recalled a small batch of test strips worth $320k.", {"entity": "BioPulse", "event_type": "recall", "date_iso": "2024-05-19", "amount_usd": 320000, "severity": "medium"}),
            ("ie_tr_14", "train", "Kestrel Grid reported a moderate substation outage on 08/03/2025 (DD/MM/YYYY) costing £200k (1 GBP = 1.25 USD).", {"entity": "Kestrel Grid", "event_type": "outage", "date_iso": "2025-03-08", "amount_usd": 250000, "severity": "medium"}),
            ("ie_tr_15", "train", "On Jan 15th, 2025, OrbitDB raised $18M in Series B funding.", {"entity": "OrbitDB", "event_type": "funding", "date_iso": "2025-01-15", "amount_usd": 18000000, "severity": "low"}),
            ("ie_tr_16", "train", "On 2025.06.04, Redline Cargo was fined €500k (1 EUR = 1.10 USD) for customs filing mistakes.", {"entity": "Redline Cargo", "event_type": "fine", "date_iso": "2025-06-04", "amount_usd": 550000, "severity": "medium"}),
            # --- VAL (12) ---
            ("ie_va_01", "val", "On July 4th, 2025, Nimbus Mail suffered a major 14-hour outage resulting in $1.2M in refunds.", {"entity": "Nimbus Mail", "event_type": "outage", "date_iso": "2025-07-04", "amount_usd": 1200000, "severity": "high"}),
            ("ie_va_02", "val", "Authorities fined Crestline Pharma €3.0M (1 EUR = 1.10 USD) on 19/08/2024 (DD/MM/YYYY) for labeling violations.", {"entity": "Crestline Pharma", "event_type": "fine", "date_iso": "2024-08-19", "amount_usd": 3300000, "severity": "high"}),
            ("ie_va_03", "val", "On 2025.02.27, Quanta Labs raised £800k (1 GBP = 1.25 USD) in pre-seed funding.", {"entity": "Quanta Labs", "event_type": "funding", "date_iso": "2025-02-27", "amount_usd": 1000000, "severity": "low"}),
            ("ie_va_04", "val", "Lumen Motors issued a safety recall on March 12, 2025 costing $600k.", {"entity": "Lumen Motors", "event_type": "recall", "date_iso": "2025-03-12", "amount_usd": 600000, "severity": "medium"}),
            ("ie_va_05", "val", "On 05/11/2024 (DD/MM/YYYY), Pinecrest Retail completed its acquisition of CartWise for $9.5M.", {"entity": "Pinecrest Retail", "event_type": "acquisition", "date_iso": "2024-11-05", "amount_usd": 9500000, "severity": "low"}),
            ("ie_va_06", "val", "Vanguard Fiber had a brief 10-minute routing outage on Sep 3, 2024 with no financial loss.", {"entity": "Vanguard Fiber", "event_type": "outage", "date_iso": "2024-09-03", "amount_usd": 0, "severity": "low"}),
            ("ie_va_07", "val", "On 2025.04.10, SilverOak Bank was fined $180k for a minor reporting delay.", {"entity": "SilverOak Bank", "event_type": "fine", "date_iso": "2025-04-10", "amount_usd": 180000, "severity": "low"}),
            ("ie_va_08", "val", "AeroMed announced a critical ventilator recall on 21/05/2025 (DD/MM/YYYY) estimated at £2.0M (1 GBP = 1.25 USD).", {"entity": "AeroMed", "event_type": "recall", "date_iso": "2025-05-21", "amount_usd": 2500000, "severity": "high"}),
            ("ie_va_09", "val", "On June 16th, 2025, TerraCompute secured $6.4M in funding.", {"entity": "TerraCompute", "event_type": "funding", "date_iso": "2025-06-16", "amount_usd": 6400000, "severity": "low"}),
            ("ie_va_10", "val", "BlueWave Rail experienced a moderate signaling outage on 2024.12.14 costing $420k.", {"entity": "BlueWave Rail", "event_type": "outage", "date_iso": "2024-12-14", "amount_usd": 420000, "severity": "medium"}),
            ("ie_va_11", "val", "On 09/01/2025 (DD/MM/YYYY), Ironclad Cyber was fined $750k for SLA breaches.", {"entity": "Ironclad Cyber", "event_type": "fine", "date_iso": "2025-01-09", "amount_usd": 750000, "severity": "medium"}),
            ("ie_va_12", "val", "SignalWorks closed the acquisition of EchoAI on Aug 22, 2025 for €5.0M (1 EUR = 1.10 USD).", {"entity": "SignalWorks", "event_type": "acquisition", "date_iso": "2025-08-22", "amount_usd": 5500000, "severity": "low"}),
            # --- TEST (24) ---
            ("ie_te_01", "test", "On 17/03/2025 (DD/MM/YYYY), PulseGrid endured a severe 24-hour outage costing $3.1M.", {"entity": "PulseGrid", "event_type": "outage", "date_iso": "2025-03-17", "amount_usd": 3100000, "severity": "high"}),
            ("ie_te_02", "test", "EU authorities fined Velox Data €1.5M (1 EUR = 1.10 USD) on May 2nd, 2025 for GDPR non-compliance.", {"entity": "Velox Data", "event_type": "fine", "date_iso": "2025-05-02", "amount_usd": 1650000, "severity": "high"}),
            ("ie_te_03", "test", "On 2024.10.29, Orchard Bio raised USD 950k in seed funding.", {"entity": "Orchard Bio", "event_type": "funding", "date_iso": "2024-10-29", "amount_usd": 950000, "severity": "low"}),
            ("ie_te_04", "test", "Canyon Appliances issued a minor recall of faulty cables on Nov 6, 2024 costing $120k.", {"entity": "Canyon Appliances", "event_type": "recall", "date_iso": "2024-11-06", "amount_usd": 120000, "severity": "low"}),
            ("ie_te_05", "test", "On 12/04/2025 (DD/MM/YYYY), CoreLedger completed the acquisition of TaxFlow for £4.0M (1 GBP = 1.25 USD).", {"entity": "CoreLedger", "event_type": "acquisition", "date_iso": "2025-04-12", "amount_usd": 5000000, "severity": "low"}),
            ("ie_te_06", "test", "Skyline Cloud saw a moderate 4-hour API outage on Feb 19, 2025 with $300k in credits.", {"entity": "Skyline Cloud", "event_type": "outage", "date_iso": "2025-02-19", "amount_usd": 300000, "severity": "medium"}),
            ("ie_te_07", "test", "On 2025.07.11, Beacon Trust was fined £600k (1 GBP = 1.25 USD) for audit discrepancies.", {"entity": "Beacon Trust", "event_type": "fine", "date_iso": "2025-07-11", "amount_usd": 750000, "severity": "medium"}),
            ("ie_te_08", "test", "MedCore issued a high-severity pacemaker firmware recall on Jan 3rd, 2025 costing $2.8M.", {"entity": "MedCore", "event_type": "recall", "date_iso": "2025-01-03", "amount_usd": 2800000, "severity": "high"}),
            ("ie_te_09", "test", "On 25/09/2024 (DD/MM/YYYY), VectorAI raised €4.0M (1 EUR = 1.10 USD) in Series A funding.", {"entity": "VectorAI", "event_type": "funding", "date_iso": "2024-09-25", "amount_usd": 4400000, "severity": "low"}),
            ("ie_te_10", "test", "Boreal Telecom reported a brief 5-minute outage on Oct 14, 2024 with zero financial cost.", {"entity": "Boreal Telecom", "event_type": "outage", "date_iso": "2024-10-14", "amount_usd": 0, "severity": "low"}),
            ("ie_te_11", "test", "On 2025.08.05, Summit Foods recalled contaminated snacks costing $580k.", {"entity": "Summit Foods", "event_type": "recall", "date_iso": "2025-08-05", "amount_usd": 580000, "severity": "medium"}),
            ("ie_te_12", "test", "Regulators imposed a $90k fine on PixelAds on 06/02/2025 (DD/MM/YYYY) for missing disclosures.", {"entity": "PixelAds", "event_type": "fine", "date_iso": "2025-02-06", "amount_usd": 90000, "severity": "low"}),
            ("ie_te_13", "test", "On June 28th, 2024, Granite Logistics finalized its acquisition of RouteIQ for $7.2M.", {"entity": "Granite Logistics", "event_type": "acquisition", "date_iso": "2024-06-28", "amount_usd": 7200000, "severity": "low"}),
            ("ie_te_14", "test", "Aurora Payments experienced a major outage on 11/06/2025 (DD/MM/YYYY) causing €2.5M (1 EUR = 1.10 USD) in losses.", {"entity": "Aurora Payments", "event_type": "outage", "date_iso": "2025-06-11", "amount_usd": 2750000, "severity": "high"}),
            ("ie_te_15", "test", "On 2025.03.24, Kinetic Motors was fined $1.4M for emissions testing violations.", {"entity": "Kinetic Motors", "event_type": "fine", "date_iso": "2025-03-24", "amount_usd": 1400000, "severity": "high"}),
            ("ie_te_16", "test", "Solaris Energy raised $14.5M in Series B funding on Dec 9, 2024.", {"entity": "Solaris Energy", "event_type": "funding", "date_iso": "2024-12-09", "amount_usd": 14500000, "severity": "low"}),
            ("ie_te_17", "test", "On 04/05/2025 (DD/MM/YYYY), VitaHealth recalled mislabeled bottles valued at £360k (1 GBP = 1.25 USD).", {"entity": "VitaHealth", "event_type": "recall", "date_iso": "2025-05-04", "amount_usd": 450000, "severity": "medium"}),
            ("ie_te_18", "test", "Zephyr Air suffered a moderate booking outage on Aug 1st, 2024 costing $350k.", {"entity": "Zephyr Air", "event_type": "outage", "date_iso": "2024-08-01", "amount_usd": 350000, "severity": "medium"}),
            ("ie_te_19", "test", "On 2025.01.30, HarborPay acquired LedgerLite for $3.8M.", {"entity": "HarborPay", "event_type": "acquisition", "date_iso": "2025-01-30", "amount_usd": 3800000, "severity": "low"}),
            ("ie_te_20", "test", "Nordic Rail paid a €400k (1 EUR = 1.10 USD) fine on 22/07/2025 (DD/MM/YYYY) for timetable breaches.", {"entity": "Nordic Rail", "event_type": "fine", "date_iso": "2025-07-22", "amount_usd": 440000, "severity": "medium"}),
            ("ie_te_21", "test", "On April 18, 2025, BioSynth recalled a critical surgical kit worth $2.1M.", {"entity": "BioSynth", "event_type": "recall", "date_iso": "2025-04-18", "amount_usd": 2100000, "severity": "high"}),
            ("ie_te_22", "test", "CloudForge raised £1.6M (1 GBP = 1.25 USD) in funding on 15/02/2025 (DD/MM/YYYY).", {"entity": "CloudForge", "event_type": "funding", "date_iso": "2025-02-15", "amount_usd": 2000000, "severity": "low"}),
            ("ie_te_23", "test", "On 2024.11.20, Cedar Bank had a minor 8-minute portal outage with no monetary impact.", {"entity": "Cedar Bank", "event_type": "outage", "date_iso": "2024-11-20", "amount_usd": 0, "severity": "low"}),
            ("ie_te_24", "test", "Regulators fined Atlas Freight $125k on Sep 10th, 2025 for documentation errors.", {"entity": "Atlas Freight", "event_type": "fine", "date_iso": "2025-09-10", "amount_usd": 125000, "severity": "low"}),
        ]
        self._items = [
            TaskItem(item_id=cid, split=sp, prompt=txt, expected=exp, metadata={"task": self.name})
            for cid, sp, txt, exp in raw_cases
        ]

    def items(self, split: Optional[str] = None) -> List[TaskItem]:
        if split is None:
            return list(self._items)
        return [it for it in self._items if it.split == split]

    def evaluate_item(self, item: TaskItem, output: str) -> Tuple[bool, str]:
        text = (output or "").strip()
        try:
            obj = json.loads(text)
        except Exception:
            return False, "Output is not strict JSON (possible markdown fence or prose wrapper)"
        if not isinstance(obj, dict):
            return False, "Top-level JSON must be an object"

        exp = item.expected
        required = ["entity", "event_type", "date_iso", "amount_usd", "severity"]
        missing = [k for k in required if k not in obj]
        if missing:
            return False, f"Missing keys: {missing}"

        errs = []
        if str(obj["entity"]).strip().lower() != exp["entity"].lower():
            errs.append(f"entity={obj['entity']!r} != {exp['entity']!r}")
        if str(obj["event_type"]).strip().lower() != exp["event_type"]:
            errs.append(f"event_type={obj['event_type']!r} != {exp['event_type']!r}")
        if str(obj["date_iso"]).strip() != exp["date_iso"]:
            errs.append(f"date_iso={obj['date_iso']!r} != {exp['date_iso']!r}")
        try:
            amt = obj["amount_usd"]
            if isinstance(amt, bool) or not isinstance(amt, (int, float)):
                errs.append(f"amount_usd must be numeric integer, got {amt!r}")
            elif abs(int(round(amt)) - exp["amount_usd"]) > 1:
                errs.append(f"amount_usd={amt} != {exp['amount_usd']}")
        except Exception:
            errs.append(f"amount_usd invalid: {obj['amount_usd']!r}")
        if str(obj["severity"]).strip().lower() != exp["severity"]:
            errs.append(f"severity={obj['severity']!r} != {exp['severity']!r}")

        if errs:
            return False, "; ".join(errs)
        return True, "ok"


class RuleNLGSuite(TaskSuite):
    name = "rule_nlg"
    description = "Multi-constraint controlled text generation verified by deterministic word, keyword, structure, and format checkers."
    base_prompt = (
        "Write a concise response to the user request that satisfies every listed constraint exactly. "
        "Output only the requested text."
    )
    meta_prompt = DEFAULT_META_PROMPT

    def __init__(self) -> None:
        specs = [
            # --- TRAIN (16) ---
            ("nlg_tr_01", "train", "Explain why database indexing speeds up queries.", 30, 48, ["index", "lookup"], ["fast", "magic"], "[END]", 3),
            ("nlg_tr_02", "train", "Summarize benefits of unit testing in Python.", 28, 46, ["regression", "refactor"], ["easy", "always"], "[DONE]", 3),
            ("nlg_tr_03", "train", "Describe how TLS protects web traffic.", 32, 50, ["certificate", "encryption"], ["hackers", "safe"], "[VERIFIED]", 3),
            ("nlg_tr_04", "train", "Outline best practices for API rate limiting.", 30, 48, ["quota", "backoff"], ["never", "simple"], "[END]", 3),
            ("nlg_tr_05", "train", "Explain container isolation in Docker.", 28, 46, ["namespace", "image"], ["virtual", "magic"], "[DONE]", 3),
            ("nlg_tr_06", "train", "Summarize why caching reduces backend latency.", 30, 48, ["eviction", "hit"], ["fast", "always"], "[OK]", 3),
            ("nlg_tr_07", "train", "Describe blue-green deployment for web services.", 32, 50, ["rollback", "traffic"], ["zero", "simple"], "[END]", 3),
            ("nlg_tr_08", "train", "Explain the role of load balancers.", 28, 46, ["health", "routing"], ["never", "easy"], "[DONE]", 3),
            ("nlg_tr_09", "train", "Summarize advantages of immutable infrastructure.", 30, 48, ["drift", "reproducible"], ["always", "magic"], "[VERIFIED]", 3),
            ("nlg_tr_10", "train", "Describe structured logging in microservices.", 32, 50, ["trace", "schema"], ["easy", "simple"], "[OK]", 3),
            ("nlg_tr_11", "train", "Explain how connection pooling helps databases.", 28, 46, ["handshake", "reuse"], ["fast", "never"], "[END]", 3),
            ("nlg_tr_12", "train", "Outline key steps for incident postmortems.", 30, 48, ["timeline", "blameless"], ["fault", "always"], "[DONE]", 3),
            ("nlg_tr_13", "train", "Summarize why semantic versioning matters.", 28, 46, ["breaking", "minor"], ["easy", "simple"], "[OK]", 3),
            ("nlg_tr_14", "train", "Describe circuit breakers in distributed systems.", 32, 50, ["cascade", "timeout"], ["never", "safe"], "[VERIFIED]", 3),
            ("nlg_tr_15", "train", "Explain message queues for asynchronous work.", 30, 48, ["decouple", "retry"], ["fast", "magic"], "[END]", 3),
            ("nlg_tr_16", "train", "Outline principles of least-privilege access.", 28, 46, ["scope", "audit"], ["always", "safe"], "[DONE]", 3),
            # --- VAL (12) ---
            ("nlg_va_01", "val", "Explain how read replicas scale SQL workloads.", 30, 48, ["replica", "lag"], ["fast", "always"], "[END]", 3),
            ("nlg_va_02", "val", "Summarize why idempotency keys matter in payment APIs.", 32, 50, ["duplicate", "retry"], ["never", "simple"], "[VERIFIED]", 3),
            ("nlg_va_03", "val", "Describe canary releases for ML models.", 28, 46, ["subset", "rollback"], ["easy", "safe"], "[DONE]", 3),
            ("nlg_va_04", "val", "Explain feature flags in continuous delivery.", 30, 48, ["toggle", "exposure"], ["magic", "always"], "[OK]", 3),
            ("nlg_va_05", "val", "Outline how dead-letter queues handle bad events.", 30, 48, ["inspect", "poison"], ["never", "fast"], "[END]", 3),
            ("nlg_va_06", "val", "Summarize benefits of static type checking.", 28, 46, ["contract", "compile"], ["easy", "always"], "[DONE]", 3),
            ("nlg_va_07", "val", "Describe content delivery networks for static assets.", 32, 50, ["edge", "origin"], ["fast", "simple"], "[VERIFIED]", 3),
            ("nlg_va_08", "val", "Explain write-ahead logging in storage engines.", 30, 48, ["durability", "crash"], ["safe", "magic"], "[OK]", 3),
            ("nlg_va_09", "val", "Outline why schema migrations require backward compatibility.", 32, 50, ["downtime", "column"], ["never", "easy"], "[END]", 3),
            ("nlg_va_10", "val", "Summarize distributed tracing with spans.", 28, 46, ["span", "bottleneck"], ["simple", "always"], "[DONE]", 3),
            ("nlg_va_11", "val", "Describe secret rotation in cloud deployments.", 30, 48, ["credential", "window"], ["safe", "never"], "[VERIFIED]", 3),
            ("nlg_va_12", "val", "Explain graceful shutdown for HTTP servers.", 28, 46, ["drain", "signal"], ["fast", "easy"], "[OK]", 3),
            # --- TEST (24) ---
            ("nlg_te_01", "test", "Explain bloom filters in key-value stores.", 30, 48, ["probabilistic", "disk"], ["fast", "magic"], "[END]", 3),
            ("nlg_te_02", "test", "Summarize optimistic concurrency control.", 28, 46, ["version", "conflict"], ["always", "simple"], "[DONE]", 3),
            ("nlg_te_03", "test", "Describe sharding trade-offs in NoSQL databases.", 32, 50, ["partition", "hotspot"], ["easy", "never"], "[VERIFIED]", 3),
            ("nlg_te_04", "test", "Explain backpressure in streaming pipelines.", 30, 48, ["buffer", "consumer"], ["fast", "safe"], "[OK]", 3),
            ("nlg_te_05", "test", "Outline benefits of reproducible builds.", 28, 46, ["checksum", "supply"], ["always", "easy"], "[END]", 3),
            ("nlg_te_06", "test", "Summarize zero-trust network architecture.", 32, 50, ["verify", "identity"], ["safe", "never"], "[DONE]", 3),
            ("nlg_te_07", "test", "Describe shadow traffic testing for APIs.", 30, 48, ["mirror", "production"], ["simple", "magic"], "[VERIFIED]", 3),
            ("nlg_te_08", "test", "Explain token buckets for traffic shaping.", 28, 46, ["burst", "refill"], ["fast", "always"], "[OK]", 3),
            ("nlg_te_09", "test", "Outline why chaos engineering improves resilience.", 30, 48, ["fault", "hypothesis"], ["never", "easy"], "[END]", 3),
            ("nlg_te_10", "test", "Summarize memory leaks in garbage-collected runtimes.", 32, 50, ["reference", "heap"], ["simple", "always"], "[DONE]", 3),
            ("nlg_te_11", "test", "Describe multi-region active-active failover.", 30, 48, ["quorum", "latency"], ["safe", "fast"], "[VERIFIED]", 3),
            ("nlg_te_12", "test", "Explain snapshot isolation in relational databases.", 28, 46, ["transaction", "skew"], ["easy", "magic"], "[OK]", 3),
            ("nlg_te_13", "test", "Outline contract testing between microservices.", 30, 48, ["consumer", "provider"], ["always", "never"], "[END]", 3),
            ("nlg_te_14", "test", "Summarize GPU batching for LLM inference.", 32, 50, ["throughput", "padding"], ["fast", "simple"], "[DONE]", 3),
            ("nlg_te_15", "test", "Describe KV-cache quantization trade-offs.", 30, 48, ["memory", "precision"], ["magic", "easy"], "[VERIFIED]", 3),
            ("nlg_te_16", "test", "Explain prompt injection defenses for tool-using agents.", 28, 46, ["untrusted", "boundary"], ["safe", "always"], "[OK]", 3),
            ("nlg_te_17", "test", "Outline embedding drift monitoring in RAG pipelines.", 30, 48, ["recall", "corpus"], ["never", "fast"], "[END]", 3),
            ("nlg_te_18", "test", "Summarize speculative decoding for language models.", 32, 50, ["draft", "verify"], ["magic", "simple"], "[DONE]", 3),
            ("nlg_te_19", "test", "Describe log-structured merge trees.", 30, 48, ["compaction", "write"], ["fast", "easy"], "[VERIFIED]", 3),
            ("nlg_te_20", "test", "Explain consistent hashing in distributed caches.", 28, 46, ["ring", "rebalance"], ["always", "simple"], "[OK]", 3),
            ("nlg_te_21", "test", "Outline observability with metrics, logs, and traces.", 30, 48, ["alert", "correlation"], ["never", "easy"], "[END]", 3),
            ("nlg_te_22", "test", "Summarize cold-start mitigation in serverless functions.", 32, 50, ["provisioned", "runtime"], ["fast", "always"], "[DONE]", 3),
            ("nlg_te_23", "test", "Describe role-based versus attribute-based access control.", 30, 48, ["policy", "attribute"], ["safe", "simple"], "[VERIFIED]", 3),
            ("nlg_te_24", "test", "Explain deterministic replay for debugging agents.", 28, 46, ["seed", "snapshot"], ["magic", "never"], "[OK]", 3),
        ]
        self._items = []
        for cid, sp, topic, min_w, max_w, inc, forb, end_tok, bullets in specs:
            inc_s = ", ".join(inc)
            forb_s = ", ".join(forb)
            prompt = (
                f"Topic: {topic}\n"
                f"Constraints:\n"
                f"- Use exactly {bullets} bullet points, each starting with '- '.\n"
                f"- Total word count (excluding the final marker) must be between {min_w} and {max_w} words.\n"
                f"- Must include these words (case-insensitive): {inc_s}.\n"
                f"- Must NOT contain these words (case-insensitive): {forb_s}.\n"
                f"- End the entire response on a new line with the exact marker: {end_tok}"
            )
            exp = {
                "min_w": min_w,
                "max_w": max_w,
                "must_include": inc,
                "forbid": forb,
                "end_token": end_tok,
                "exact_bullets": bullets,
            }
            self._items.append(TaskItem(item_id=cid, split=sp, prompt=prompt, expected=exp, metadata={"task": self.name}))

    def items(self, split: Optional[str] = None) -> List[TaskItem]:
        if split is None:
            return list(self._items)
        return [it for it in self._items if it.split == split]

    def evaluate_item(self, item: TaskItem, output: str) -> Tuple[bool, str]:
        exp = item.expected
        text = (output or "").strip()
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        errs = []
        if not lines or lines[-1] != exp["end_token"]:
            errs.append(f"Last non-empty line must be exact marker {exp['end_token']!r}")
        body_lines = lines[:-1] if (lines and lines[-1] == exp["end_token"]) else lines
        bullet_lines = [ln for ln in body_lines if ln.startswith("- ")]
        if len(bullet_lines) != exp["exact_bullets"] or len(body_lines) != exp["exact_bullets"]:
            errs.append(f"Expected exactly {exp['exact_bullets']} '- ' bullet lines, found {len(bullet_lines)} bullets / {len(body_lines)} body lines")
        body_text = " ".join(body_lines)
        words = re.findall(r"[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*", body_text)
        if not (exp["min_w"] <= len(words) <= exp["max_w"]):
            errs.append(f"Word count {len(words)} outside [{exp['min_w']}, {exp['max_w']}]")
        lower_words = set(w.lower() for w in words)
        for req in exp["must_include"]:
            if req.lower() not in lower_words and req.lower() not in body_text.lower():
                errs.append(f"Missing required word {req!r}")
        for bad in exp["forbid"]:
            if re.search(rf"\b{re.escape(bad.lower())}\b", body_text.lower()):
                errs.append(f"Contains forbidden word {bad!r}")
        if errs:
            return False, "; ".join(errs)
        return True, "ok"


SCHEMA_SQL = """
CREATE TABLE customers (
    customer_id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    region TEXT NOT NULL,
    tier TEXT NOT NULL,
    signup_date TEXT NOT NULL
);
CREATE TABLE products (
    product_id INTEGER PRIMARY KEY,
    sku TEXT NOT NULL,
    category TEXT NOT NULL,
    unit_price REAL NOT NULL
);
CREATE TABLE orders (
    order_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    product_id INTEGER NOT NULL,
    quantity INTEGER NOT NULL,
    order_date TEXT NOT NULL,
    status TEXT NOT NULL
);
CREATE TABLE tickets (
    ticket_id INTEGER PRIMARY KEY,
    customer_id INTEGER NOT NULL,
    priority TEXT NOT NULL,
    resolved INTEGER NOT NULL,
    created_date TEXT NOT NULL
);
"""

SEED_ROWS_SQL = """
INSERT INTO customers VALUES
(1,'Acme Corp','US','enterprise','2023-02-10'),
(2,'Nordic AB','EU','enterprise','2023-05-14'),
(3,'Kanto KK','APAC','pro','2023-08-21'),
(4,'Boreal Ltd','EU','starter','2024-01-05'),
(5,'Solis Inc','US','pro','2024-03-19'),
(6,'Meridian Co','APAC','enterprise','2024-04-02'),
(7,'Helios GmbH','EU','pro','2024-06-11'),
(8,'Apex LLC','US','starter','2024-09-30'),
(9,'Vanguard SA','EU','enterprise','2025-01-12'),
(10,'Orbit Pte','APAC','starter','2025-02-18');

INSERT INTO products VALUES
(101,'API-CORE','platform',200.0),
(102,'GPU-NODE','compute',500.0),
(103,'VEC-DB','storage',150.0),
(104,'AUDIT-LOG','security',300.0),
(105,'EDGE-CDN','platform',100.0);

INSERT INTO orders VALUES
(1001,1,102,4,'2024-01-15','completed'),
(1002,1,104,2,'2024-06-20','completed'),
(1003,2,102,3,'2024-02-11','completed'),
(1004,2,101,5,'2024-07-04','cancelled'),
(1005,3,103,6,'2024-03-22','completed'),
(1006,4,105,3,'2024-05-10','completed'),
(1007,5,101,4,'2024-08-18','completed'),
(1008,6,102,5,'2024-09-09','completed'),
(1009,6,104,3,'2025-01-14','completed'),
(1010,7,103,4,'2025-02-02','completed'),
(1011,7,105,2,'2025-02-19','cancelled'),
(1012,8,101,2,'2025-03-05','completed'),
(1013,9,102,6,'2025-03-11','completed'),
(1014,9,104,1,'2025-04-01','completed'),
(1015,1,101,3,'2025-04-12','completed'),
(1016,2,103,4,'2025-05-03','completed'),
(1017,3,102,2,'2025-05-20','completed'),
(1018,5,104,2,'2025-06-08','cancelled');

INSERT INTO tickets VALUES
(201,1,'high',1,'2024-02-01'),
(202,1,'low',1,'2024-08-10'),
(203,2,'high',0,'2024-07-12'),
(204,3,'medium',1,'2024-04-05'),
(205,4,'low',0,'2024-06-01'),
(206,6,'high',1,'2025-01-20'),
(207,6,'high',0,'2025-02-15'),
(208,7,'medium',1,'2025-02-22'),
(209,9,'high',1,'2025-03-18'),
(210,10,'low',0,'2025-03-25');
"""


def _make_sql_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA_SQL)
    conn.executescript(SEED_ROWS_SQL)
    return conn


def _normalize_rows(rows: List[Tuple[Any, ...]]) -> List[Tuple[Any, ...]]:
    out = []
    for r in rows:
        nr = []
        for v in r:
            if isinstance(v, float):
                nr.append(round(v, 2))
            elif v is None:
                nr.append(None)
            else:
                nr.append(v)
        out.append(tuple(nr))
    return out


class ExecSQLSuite(TaskSuite):
    name = "exec_sql"
    description = "Multi-table analytical Text-to-SQL evaluated by exact query execution against a live SQLite database."
    base_prompt = (
        "You are a BI SQLite assistant. Answer the business question using a SQLite SELECT query over:\n"
        "customers(customer_id, name, region, tier, signup_date)\n"
        "products(product_id, sku, category, unit_price)\n"
        "orders(order_id, customer_id, product_id, quantity, order_date, status)\n"
        "tickets(ticket_id, customer_id, priority, resolved, created_date)\n"
        "You may include a short explanation before the SQL query."
    )
    meta_prompt = DEFAULT_META_PROMPT

    def __init__(self) -> None:
        raw_queries = [
            # --- TRAIN (16) ---
            ("sql_tr_01", "train", "Return total completed revenue (sum of quantity * unit_price) across all completed orders.", "SELECT ROUND(SUM(o.quantity * p.unit_price), 2) FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed'"),
            ("sql_tr_02", "train", "List customer names in region 'EU' ordered alphabetically.", "SELECT name FROM customers WHERE region = 'EU' ORDER BY name ASC"),
            ("sql_tr_03", "train", "Count completed orders per region, returning (region, order_count) ordered by order_count DESC, region ASC.", "SELECT c.region, COUNT(*) AS order_count FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = 'completed' GROUP BY c.region ORDER BY order_count DESC, c.region ASC"),
            ("sql_tr_04", "train", "Find the customer name with the highest total completed spend.", "SELECT c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' GROUP BY c.customer_id ORDER BY SUM(o.quantity * p.unit_price) DESC LIMIT 1"),
            ("sql_tr_05", "train", "Count unresolved tickets (resolved = 0) with priority 'high'.", "SELECT COUNT(*) FROM tickets WHERE resolved = 0 AND priority = 'high'"),
            ("sql_tr_06", "train", "Return total completed revenue in year 2025.", "SELECT ROUND(SUM(o.quantity * p.unit_price), 2) FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' AND strftime('%Y', o.order_date) = '2025'"),
            ("sql_tr_07", "train", "List product categories with total completed quantity > 10, ordered alphabetically.", "SELECT p.category FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' GROUP BY p.category HAVING SUM(o.quantity) > 10 ORDER BY p.category ASC"),
            ("sql_tr_08", "train", "Find customer names who have never placed any order, ordered alphabetically.", "SELECT c.name FROM customers c LEFT JOIN orders o ON c.customer_id = o.customer_id WHERE o.order_id IS NULL ORDER BY c.name ASC"),
            ("sql_tr_09", "train", "Return (tier, customer_count) for all tiers ordered by customer_count DESC, tier ASC.", "SELECT tier, COUNT(*) AS cnt FROM customers GROUP BY tier ORDER BY cnt DESC, tier ASC"),
            ("sql_tr_10", "train", "Compute the percentage (0-100, rounded to 2 decimals) of all orders that were cancelled.", "SELECT ROUND(100.0 * SUM(CASE WHEN status = 'cancelled' THEN 1 ELSE 0 END) / COUNT(*), 2) FROM orders"),
            ("sql_tr_11", "train", "List distinct SKUs ordered by 'enterprise' tier customers in completed orders, ordered alphabetically.", "SELECT DISTINCT p.sku FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN products p ON o.product_id = p.product_id WHERE c.tier = 'enterprise' AND o.status = 'completed' ORDER BY p.sku ASC"),
            ("sql_tr_12", "train", "Return (region, total_completed_revenue) rounded to 2 decimals, ordered by total_completed_revenue DESC.", "SELECT c.region, ROUND(SUM(o.quantity * p.unit_price), 2) AS rev FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' GROUP BY c.region ORDER BY rev DESC"),
            ("sql_tr_13", "train", "Count how many distinct customers have at least one unresolved ticket.", "SELECT COUNT(DISTINCT customer_id) FROM tickets WHERE resolved = 0"),
            ("sql_tr_14", "train", "Return the SKU with the highest total completed revenue.", "SELECT p.sku FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' GROUP BY p.product_id ORDER BY SUM(o.quantity * p.unit_price) DESC LIMIT 1"),
            ("sql_tr_15", "train", "List customer names who signed up in 2024 and have tier 'pro', ordered alphabetically.", "SELECT name FROM customers WHERE strftime('%Y', signup_date) = '2024' AND tier = 'pro' ORDER BY name ASC"),
            ("sql_tr_16", "train", "Return average completed order value (quantity * unit_price), rounded to 2 decimals.", "SELECT ROUND(AVG(o.quantity * p.unit_price), 2) FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed'"),
            # --- VAL (12) ---
            ("sql_va_01", "val", "Return total completed revenue for 'enterprise' tier customers.", "SELECT ROUND(SUM(o.quantity * p.unit_price), 2) FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' AND c.tier = 'enterprise'"),
            ("sql_va_02", "val", "List customer names who have at least 2 tickets (resolved or unresolved), ordered alphabetically.", "SELECT c.name FROM tickets t JOIN customers c ON t.customer_id = c.customer_id GROUP BY c.customer_id HAVING COUNT(*) >= 2 ORDER BY c.name ASC"),
            ("sql_va_03", "val", "Return (category, completed_revenue) rounded to 2 decimals ordered by completed_revenue DESC.", "SELECT p.category, ROUND(SUM(o.quantity * p.unit_price), 2) AS rev FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' GROUP BY p.category ORDER BY rev DESC"),
            ("sql_va_04", "val", "Count completed orders placed in 2024 by 'US' customers.", "SELECT COUNT(*) FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = 'completed' AND c.region = 'US' AND strftime('%Y', o.order_date) = '2024'"),
            ("sql_va_05", "val", "Find customer names who have NO tickets at all, ordered alphabetically.", "SELECT c.name FROM customers c LEFT JOIN tickets t ON c.customer_id = t.customer_id WHERE t.ticket_id IS NULL ORDER BY c.name ASC"),
            ("sql_va_06", "val", "Return the percentage (0-100, rounded to 2 decimals) of tickets that are resolved.", "SELECT ROUND(100.0 * SUM(resolved) / COUNT(*), 2) FROM tickets"),
            ("sql_va_07", "val", "Return top 3 customer names by total completed quantity, ordered by total quantity DESC, name ASC.", "SELECT c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = 'completed' GROUP BY c.customer_id ORDER BY SUM(o.quantity) DESC, c.name ASC LIMIT 3"),
            ("sql_va_08", "val", "Return total lost revenue from 'cancelled' orders.", "SELECT ROUND(SUM(o.quantity * p.unit_price), 2) FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'cancelled'"),
            ("sql_va_09", "val", "List regions that have at least one unresolved ticket, ordered alphabetically.", "SELECT DISTINCT c.region FROM tickets t JOIN customers c ON t.customer_id = c.customer_id WHERE t.resolved = 0 ORDER BY c.region ASC"),
            ("sql_va_10", "val", "Return (year, completed_order_count) ordered by year ASC.", "SELECT strftime('%Y', order_date) AS yr, COUNT(*) FROM orders WHERE status = 'completed' GROUP BY yr ORDER BY yr ASC"),
            ("sql_va_11", "val", "Count distinct products purchased in completed orders during 2025.", "SELECT COUNT(DISTINCT product_id) FROM orders WHERE status = 'completed' AND strftime('%Y', order_date) = '2025'"),
            ("sql_va_12", "val", "Find the customer name with the largest single completed order value.", "SELECT c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' ORDER BY (o.quantity * p.unit_price) DESC LIMIT 1"),
            # --- TEST (24) ---
            ("sql_te_01", "test", "Return total completed revenue for 'APAC' region customers.", "SELECT ROUND(SUM(o.quantity * p.unit_price), 2) FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' AND c.region = 'APAC'"),
            ("sql_te_02", "test", "List customer names who placed at least one cancelled order, ordered alphabetically.", "SELECT DISTINCT c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = 'cancelled' ORDER BY c.name ASC"),
            ("sql_te_03", "test", "Return (priority, ticket_count) ordered by ticket_count DESC, priority ASC.", "SELECT priority, COUNT(*) AS cnt FROM tickets GROUP BY priority ORDER BY cnt DESC, priority ASC"),
            ("sql_te_04", "test", "Compute total completed revenue for category 'compute'.", "SELECT ROUND(SUM(o.quantity * p.unit_price), 2) FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' AND p.category = 'compute'"),
            ("sql_te_05", "test", "Count customers who signed up in 2023.", "SELECT COUNT(*) FROM customers WHERE strftime('%Y', signup_date) = '2023'"),
            ("sql_te_06", "test", "Return (tier, completed_revenue) rounded to 2 decimals ordered by completed_revenue DESC.", "SELECT c.tier, ROUND(SUM(o.quantity * p.unit_price), 2) AS rev FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' GROUP BY c.tier ORDER BY rev DESC"),
            ("sql_te_07", "test", "List SKUs that have never appeared in a cancelled order, ordered alphabetically.", "SELECT p.sku FROM products p WHERE p.product_id NOT IN (SELECT product_id FROM orders WHERE status = 'cancelled') ORDER BY p.sku ASC"),
            ("sql_te_08", "test", "Return customer names with total completed spend strictly above 3000, ordered alphabetically.", "SELECT c.name FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' GROUP BY c.customer_id HAVING SUM(o.quantity * p.unit_price) > 3000 ORDER BY c.name ASC"),
            ("sql_te_09", "test", "Count tickets created in year 2025.", "SELECT COUNT(*) FROM tickets WHERE strftime('%Y', created_date) = '2025'"),
            ("sql_te_10", "test", "Return the region with the highest number of 'high' priority tickets.", "SELECT c.region FROM tickets t JOIN customers c ON t.customer_id = c.customer_id WHERE t.priority = 'high' GROUP BY c.region ORDER BY COUNT(*) DESC, c.region ASC LIMIT 1"),
            ("sql_te_11", "test", "Return (name, ticket_count) for every customer (including 0), ordered by ticket_count DESC, name ASC, top 5 only.", "SELECT c.name, COUNT(t.ticket_id) AS tc FROM customers c LEFT JOIN tickets t ON c.customer_id = t.customer_id GROUP BY c.customer_id ORDER BY tc DESC, c.name ASC LIMIT 5"),
            ("sql_te_12", "test", "Compute the percentage (0-100, rounded to 2 decimals) of 'high' priority tickets that are resolved.", "SELECT ROUND(100.0 * SUM(resolved) / COUNT(*), 2) FROM tickets WHERE priority = 'high'"),
            ("sql_te_13", "test", "Return total completed quantity of SKU 'GPU-NODE'.", "SELECT SUM(o.quantity) FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' AND p.sku = 'GPU-NODE'"),
            ("sql_te_14", "test", "List customer names who have BOTH at least one completed order AND at least one unresolved ticket, ordered alphabetically.", "SELECT DISTINCT c.name FROM customers c JOIN orders o ON c.customer_id = o.customer_id JOIN tickets t ON c.customer_id = t.customer_id WHERE o.status = 'completed' AND t.resolved = 0 ORDER BY c.name ASC"),
            ("sql_te_15", "test", "Return average unit_price across all products, rounded to 2 decimals.", "SELECT ROUND(AVG(unit_price), 2) FROM products"),
            ("sql_te_16", "test", "Count completed orders placed by 'starter' tier customers.", "SELECT COUNT(*) FROM orders o JOIN customers c ON o.customer_id = c.customer_id WHERE o.status = 'completed' AND c.tier = 'starter'"),
            ("sql_te_17", "test", "Return (year, completed_revenue) rounded to 2 decimals ordered by year ASC.", "SELECT strftime('%Y', o.order_date) AS yr, ROUND(SUM(o.quantity * p.unit_price), 2) FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' GROUP BY yr ORDER BY yr ASC"),
            ("sql_te_18", "test", "Find the SKU with the lowest total completed revenue among products with at least one completed order.", "SELECT p.sku FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' GROUP BY p.product_id ORDER BY SUM(o.quantity * p.unit_price) ASC LIMIT 1"),
            ("sql_te_19", "test", "Return total number of distinct categories purchased by 'Acme Corp' in completed orders.", "SELECT COUNT(DISTINCT p.category) FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN products p ON o.product_id = p.product_id WHERE c.name = 'Acme Corp' AND o.status = 'completed'"),
            ("sql_te_20", "test", "List regions whose total completed revenue exceeds 4000, ordered alphabetically.", "SELECT c.region FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' GROUP BY c.region HAVING SUM(o.quantity * p.unit_price) > 4000 ORDER BY c.region ASC"),
            ("sql_te_21", "test", "Count how many orders were placed in the first quarter (months 01-03) of 2025 regardless of status.", "SELECT COUNT(*) FROM orders WHERE order_date >= '2025-01-01' AND order_date <= '2025-03-31'"),
            ("sql_te_22", "test", "Return (sku, completed_quantity) ordered by completed_quantity DESC, sku ASC.", "SELECT p.sku, SUM(o.quantity) AS qty FROM orders o JOIN products p ON o.product_id = p.product_id WHERE o.status = 'completed' GROUP BY p.product_id ORDER BY qty DESC, p.sku ASC"),
            ("sql_te_23", "test", "Return total completed spend of 'Meridian Co' in year 2025.", "SELECT ROUND(SUM(o.quantity * p.unit_price), 2) FROM orders o JOIN customers c ON o.customer_id = c.customer_id JOIN products p ON o.product_id = p.product_id WHERE c.name = 'Meridian Co' AND o.status = 'completed' AND strftime('%Y', o.order_date) = '2025'"),
            ("sql_te_24", "test", "List customer names in 'US' who have at least one resolved ticket, ordered alphabetically.", "SELECT DISTINCT c.name FROM customers c JOIN tickets t ON c.customer_id = t.customer_id WHERE c.region = 'US' AND t.resolved = 1 ORDER BY c.name ASC"),
        ]
        conn = _make_sql_conn()
        self._items = []
        for cid, sp, q, gold_sql in raw_queries:
            gold_rows = _normalize_rows(conn.execute(gold_sql).fetchall())
            self._items.append(
                TaskItem(
                    item_id=cid,
                    split=sp,
                    prompt=q,
                    expected={"gold_sql": gold_sql, "gold_rows": gold_rows},
                    metadata={"task": self.name},
                )
            )
        conn.close()

    def items(self, split: Optional[str] = None) -> List[TaskItem]:
        if split is None:
            return list(self._items)
        return [it for it in self._items if it.split == split]

    def evaluate_item(self, item: TaskItem, output: str) -> Tuple[bool, str]:
        sql = (output or "").strip()
        if "```" in sql:
            return False, "Output contains markdown code fences instead of raw SQL"
        if not sql.lower().startswith("select") and not sql.lower().startswith("with"):
            return False, "Output does not start with SELECT or WITH"
        conn = _make_sql_conn()
        try:
            rows = _normalize_rows(conn.execute(sql).fetchall())
        except Exception as exc:
            conn.close()
            return False, f"SQLite execution error: {exc}"
        conn.close()

        gold = [tuple(r) for r in item.expected["gold_rows"]]
        if rows == gold:
            return True, "ok"
        return False, f"Result mismatch: got {rows[:3]} vs expected {gold[:3]}"


class JsonlTaskSuite(TaskSuite):
    """Custom exact-match or JSON-equivalence task suite loaded from a local .jsonl file."""

    def __init__(self, jsonl_path: str) -> None:
        import os

        self.name = os.path.splitext(os.path.basename(jsonl_path))[0]
        self.description = f"Custom JSONL task suite ({self.name})"
        self.base_prompt = "Solve the task accurately and return only the required output."
        self.meta_prompt = DEFAULT_META_PROMPT
        self._items: List[TaskItem] = []
        with open(jsonl_path, encoding="utf-8") as f:
            for idx, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                if idx == 1 and "base_prompt" in row and "prompt" not in row:
                    self.base_prompt = str(row["base_prompt"])
                    self.description = str(row.get("description", self.description))
                    continue
                self._items.append(
                    TaskItem(
                        item_id=str(row.get("item_id", f"item_{idx:03d}")),
                        split=str(row.get("split", "train")),
                        prompt=str(row["prompt"]),
                        expected=row["expected"],
                        metadata=dict(row.get("metadata") or {}),
                    )
                )

    def items(self, split: Optional[str] = None) -> List[TaskItem]:
        if split is None:
            return list(self._items)
        return [it for it in self._items if it.split == split]

    def evaluate_item(self, item: TaskItem, output: str) -> Tuple[bool, str]:
        text = (output or "").strip()
        exp = item.expected
        if isinstance(exp, (dict, list)):
            try:
                parsed = json.loads(text)
            except Exception:
                return False, "Output is not valid JSON"
            if parsed == exp:
                return True, "ok"
            return False, f"JSON mismatch: got {parsed!r} vs expected {exp!r}"
        if text == str(exp).strip():
            return True, "ok"
        return False, f"Expected {str(exp).strip()!r}, got {text[:120]!r}"


def get_task_suite(name: str) -> TaskSuite:
    import os

    suites = {
        "struct_ie": StructIESuite,
        "rule_nlg": RuleNLGSuite,
        "exec_sql": ExecSQLSuite,
    }
    if name in suites:
        return suites[name]()
    if name.endswith(".jsonl") and os.path.exists(name):
        return JsonlTaskSuite(name)
    raise ValueError(f"Unknown task suite: {name}. Available built-ins: {list(suites)} or a path to an existing .jsonl file.")


def list_task_suites():
    return ["struct_ie", "rule_nlg", "exec_sql"]
