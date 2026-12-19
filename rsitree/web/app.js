let runs = [];
let currentRun = null;
let nodes = [];
let swaps = [];
let selectedNodeId = null;
let activeSplit = "val";

function fmtPct(v) {
  if (v === null || v === undefined) return "—";
  return (v * 100).toFixed(1) + "%";
}
function fmtDelta(v) {
  if (v === null || v === undefined) return "0.0%";
  const s = (v * 100).toFixed(1);
  return (v > 0 ? "+" : "") + s + "%";
}
function esc(s) {
  return String(s ?? "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
}
function setStatus(msg, show = true) {
  const bar = document.getElementById("statusBar");
  bar.textContent = msg;
  bar.classList.toggle("hidden", !show);
}

async function fetchJSON(url, opts = {}) {
  const r = await fetch(url, opts);
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || "Request failed");
  return data;
}

async function loadRuns() {
  const data = await fetchJSON("/api/runs");
  runs = data.runs || [];
  const sel = document.getElementById("runSelect");
  sel.innerHTML = "";
  runs.forEach(r => {
    const opt = document.createElement("option");
    opt.value = r.run_id;
    const bt = r.summary && r.summary.best_test !== undefined ? ` | Test ${(r.summary.best_test*100).toFixed(1)}%` : "";
    opt.textContent = `${r.title} (${r.mode}${bt})`;
    sel.appendChild(opt);
  });
  if (runs.length > 0) {
    const qp = new URLSearchParams(window.location.search);
    const qRun = qp.get("run");
    const qGen = qp.get("gen");
    const qSplit = qp.get("split");
    if (qSplit) {
      activeSplit = qSplit;
      document.querySelectorAll(".tab-btn").forEach(b => b.classList.toggle("active", b.dataset.split === qSplit));
    }
    const preferred = runs.find(r => r.run_id === qRun) || runs.find(r => r.mode === "rsitree") || runs[0];
    sel.value = preferred.run_id;
    await loadTree(preferred.run_id);
    if (qGen !== null) {
      const target = nodes.find(n => String(n.generation) === qGen);
      if (target) {
        selectedNodeId = target.node_id;
        renderTree();
        renderNodeDetails();
      }
    }
  } else {
    document.getElementById("patchList").innerHTML = `
      <div class="empty-hint" style="padding:14px;">
        No trajectories in database yet. Run <code>rsitree run ...</code> from the CLI or
        <button id="btnSeedNow" class="btn btn-primary" style="margin-left:8px;">Load Offline Synthetic Demo</button>
      </div>`;
    const seedBtn = document.getElementById("btnSeedNow");
    if (seedBtn) {
      seedBtn.addEventListener("click", async () => {
        setStatus("Seeding deterministic synthetic demo trajectory (zero API calls)...");
        await fetchJSON("/api/seed-demo", { method: "POST" });
        await loadRuns();
        setStatus("Offline synthetic demo loaded.");
      });
    }
  }
}

async function loadTree(runId, keepNodeId = null) {
  const data = await fetchJSON(`/api/runs/${encodeURIComponent(runId)}/tree`);
  currentRun = data.run;
  nodes = data.nodes || [];
  swaps = data.editor_swaps || [];
  document.getElementById("runMetaBadge").textContent = `${currentRun.task_name} · ${currentRun.model_name}`;

  if (keepNodeId && nodes.some(n => n.node_id === keepNodeId)) {
    selectedNodeId = keepNodeId;
  } else {
    // Pick best node (highest val, then latest generation with candidates)
    let best = nodes[nodes.length - 1];
    for (const n of nodes) {
      if (n.val_score > best.val_score || (n.val_score === best.val_score && n.generation > best.generation)) {
        best = n;
      }
    }
    selectedNodeId = best ? best.node_id : null;
  }
  renderTree();
  renderNodeDetails();
  renderSwaps();
}

function renderTree() {
  const svg = document.getElementById("treeSvg");
  svg.innerHTML = "";
  if (!nodes.length) return;

  // Layout tree top-down by generation
  const byParent = {};
  nodes.forEach(n => {
    const pid = n.parent_id || "__root__";
    if (!byParent[pid]) byParent[pid] = [];
    byParent[pid].push(n);
  });

  const pos = {};
  const nodeW = 230, nodeH = 56, gapY = 26;
  let maxDepth = 0;

  // Simple layered layout with horizontal offset for sibling branches
  const byGen = {};
  nodes.forEach(n => {
    if (!byGen[n.generation]) byGen[n.generation] = [];
    byGen[n.generation].push(n);
    if (n.generation > maxDepth) maxDepth = n.generation;
  });

  const gens = Object.keys(byGen).map(Number).sort((a, b) => a - b);
  let maxX = 260;
  gens.forEach((g, rowIdx) => {
    const row = byGen[g];
    row.forEach((n, colIdx) => {
      const x = 14 + colIdx * (nodeW + 18);
      const y = 14 + rowIdx * (nodeH + gapY);
      pos[n.node_id] = { x, y };
      if (x + nodeW + 20 > maxX) maxX = x + nodeW + 20;
    });
  });

  const totalH = Math.max(420, 30 + gens.length * (nodeH + gapY));
  svg.setAttribute("width", Math.max(270, maxX));
  svg.setAttribute("height", totalH);

  const ns = "http://www.w3.org/2000/svg";
  // Draw edges
  nodes.forEach(n => {
    if (!n.parent_id || !pos[n.parent_id] || !pos[n.node_id]) return;
    const p1 = pos[n.parent_id];
    const p2 = pos[n.node_id];
    const x1 = p1.x + nodeW / 2, y1 = p1.y + nodeH;
    const x2 = p2.x + nodeW / 2, y2 = p2.y;
    const path = document.createElementNS(ns, "path");
    const midY = (y1 + y2) / 2;
    path.setAttribute("d", `M ${x1} ${y1} C ${x1} ${midY}, ${x2} ${midY}, ${x2} ${y2}`);
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", n.merge_mode === "human_fork" ? "#0284c7" : "#94a3b8");
    path.setAttribute("stroke-width", "2");
    svg.appendChild(path);
  });

  // Draw nodes
  const seed = nodes[0];
  nodes.forEach(n => {
    const p = pos[n.node_id];
    const g = document.createElementNS(ns, "g");
    g.setAttribute("class", "tree-node");
    g.addEventListener("click", () => {
      selectedNodeId = n.node_id;
      renderTree();
      renderNodeDetails();
    });

    const isSelected = n.node_id === selectedNodeId;
    const parent = nodes.find(x => x.node_id === n.parent_id);
    const mergedCount = (n.candidate_patches || []).filter(cp => cp.selected).length;
    const totalCand = (n.candidate_patches || []).length;

    let stroke = "#64748b", fill = "#ffffff", accent = "#475569";
    if (n.merge_mode === "seed") {
      accent = "#475569";
    } else if (n.merge_mode === "human_fork") {
      accent = "#0284c7"; fill = "#f0f9ff";
    } else if (parent && n.val_score > parent.val_score) {
      accent = "#16a34a"; fill = "#f0fdf4";
    } else if (mergedCount === 0 && totalCand > 0) {
      accent = "#d97706"; fill = "#fffbeb";
    } else {
      accent = "#16a34a";
    }

    const rect = document.createElementNS(ns, "rect");
    rect.setAttribute("x", p.x);
    rect.setAttribute("y", p.y);
    rect.setAttribute("width", nodeW);
    rect.setAttribute("height", nodeH);
    rect.setAttribute("rx", "8");
    rect.setAttribute("fill", fill);
    rect.setAttribute("stroke", isSelected ? "#0969da" : accent);
    rect.setAttribute("stroke-width", isSelected ? "3" : "1.5");
    g.appendChild(rect);

    const bar = document.createElementNS(ns, "rect");
    bar.setAttribute("x", p.x);
    bar.setAttribute("y", p.y);
    bar.setAttribute("width", "6");
    bar.setAttribute("height", nodeH);
    bar.setAttribute("rx", "3");
    bar.setAttribute("fill", accent);
    g.appendChild(bar);

    const t1 = document.createElementNS(ns, "text");
    t1.setAttribute("x", p.x + 14);
    t1.setAttribute("y", p.y + 19);
    t1.setAttribute("font-size", "12");
    t1.setAttribute("font-weight", "700");
    t1.setAttribute("fill", "#0f172a");
    t1.textContent = `G${n.generation} · ${n.branch_label} (${n.merge_mode})`;
    g.appendChild(t1);

    const t2 = document.createElementNS(ns, "text");
    t2.setAttribute("x", p.x + 14);
    t2.setAttribute("y", p.y + 36);
    t2.setAttribute("font-size", "11");
    t2.setAttribute("fill", "#334155");
    const testStr = n.test_score !== null && n.test_score !== undefined ? `  Test ${fmtPct(n.test_score)}` : "";
    t2.textContent = `Train ${fmtPct(n.train_score)}  Val ${fmtPct(n.val_score)}${testStr}`;
    g.appendChild(t2);

    const t3 = document.createElementNS(ns, "text");
    t3.setAttribute("x", p.x + 14);
    t3.setAttribute("y", p.y + 50);
    t3.setAttribute("font-size", "10.5");
    t3.setAttribute("fill", "#64748b");
    const pText = n.generation === 0
      ? "Initial seed snapshot"
      : `Merged ${mergedCount}/${totalCand} patches · ${n.prompt_rules.length}R/${n.python_tools.length}T`;
    t3.textContent = pText;
    g.appendChild(t3);

    svg.appendChild(g);
  });
}

function renderNodeDetails() {
  const node = nodes.find(n => n.node_id === selectedNodeId);
  if (!node) return;
  const seed = nodes[0];
  const parent = nodes.find(n => n.node_id === node.parent_id);

  document.getElementById("nodeHeading").textContent = `2. Patch Review Board — G${node.generation} (${node.branch_label})`;
  document.getElementById("nodeSubheading").textContent = node.notes || `Node ${node.node_id}`;

  // KPIs
  const toolZeroCount = (node.candidate_patches || []).filter(p => p.kind === "tool" && p.llm_calls_for_attr === 0).length;
  const kpiRow = document.getElementById("kpiRow");
  kpiRow.innerHTML = `
    <div class="kpi-card">
      <div class="kpi-label">Train Acc</div>
      <div class="kpi-val">${fmtPct(node.train_score)}</div>
      <div class="kpi-delta ${node.train_score - seed.train_score >= 0 ? 'pos':'neg'}">${fmtDelta(node.train_score - seed.train_score)} vs G0</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Val Acc</div>
      <div class="kpi-val">${fmtPct(node.val_score)}</div>
      <div class="kpi-delta ${node.val_score - seed.val_score >= 0 ? 'pos':'neg'}">${fmtDelta(node.val_score - seed.val_score)} vs G0</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Locked Test</div>
      <div class="kpi-val">${fmtPct(node.test_score)}</div>
      <div class="kpi-delta ${node.test_score !== null && node.test_score - seed.test_score >= 0 ? 'pos':'neu'}">${node.test_score !== null ? fmtDelta(node.test_score - seed.test_score) + ' vs G0' : 'Not eval yet'}</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Prompt+Tools</div>
      <div class="kpi-val">${node.prompt_chars} ch</div>
      <div class="kpi-delta neu">${node.prompt_rules.length} Rules · ${node.python_tools.length} Tools</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-label">Attr Calls</div>
      <div class="kpi-val">${node.total_llm_calls || 0}</div>
      <div class="kpi-delta pos">${toolZeroCount} Zero-LLM tool replay</div>
    </div>
  `;

  // Candidate patches
  const patchList = document.getElementById("patchList");
  const cands = node.candidate_patches || [];
  document.getElementById("attrSummary").textContent = cands.length
    ? `${cands.filter(p => p.selected).length} merged / ${cands.length} proposed`
    : "Seed snapshot (no edits)";

  if (!cands.length) {
    patchList.innerHTML = `<div class="empty-hint">This is the seed node (G0). Select G1+ in the Evolution Tree to inspect counterfactual patch attribution, or click <b>+1 RSI Step</b>.</div>`;
  } else {
    patchList.innerHTML = cands.map(p => `
      <div class="patch-card status-${esc(p.status)}">
        <div class="patch-top">
          <div class="patch-left">
            <input type="checkbox" class="patch-chk" data-pid="${esc(p.patch_id)}" ${p.selected ? "checked" : ""} />
            <span class="badge badge-kind-${esc(p.kind)}">${esc(p.kind.toUpperCase())}</span>
            <span class="patch-title">${esc(p.title)}</span>
            <span class="badge badge-${esc(p.status)}">${esc(p.status.toUpperCase())}</span>
            ${p.kind === "tool" && p.llm_calls_for_attr === 0 ? '<span class="badge badge-zero">0 LLM Calls (Cached Replay)</span>' : ''}
          </div>
          <div class="patch-metrics">
            <span class="${p.train_delta > 0 ? 'pos' : p.train_delta < 0 ? 'neg' : 'neu'}">ΔTrain ${fmtDelta(p.train_delta)}</span>
            <span class="${p.val_delta > 0 ? 'pos' : p.val_delta < 0 ? 'neg' : 'neu'}">ΔVal ${fmtDelta(p.val_delta)}</span>
            <span class="neu">ΔTok ${p.token_delta > 0 ? '+' : ''}${p.token_delta}</span>
          </div>
        </div>
        <div class="patch-rationale">${esc(p.rationale)}</div>
        <pre class="patch-code">${esc(p.content)}</pre>
        <div class="patch-cases">
          <span class="pos">Fixed Val (${(p.fixed_val||[]).length}): ${esc((p.fixed_val||[]).join(", ") || "none")}</span>
          <span class="neg">Broken Val (${(p.broken_val||[]).length}): ${esc((p.broken_val||[]).join(", ") || "none")}</span>
          ${p.sandbox_error ? `<span class="neg">Sandbox: ${esc(p.sandbox_error)}</span>` : ""}
        </div>
      </div>
    `).join("");
  }

  // Active Rules & Tools
  document.getElementById("activeCount").textContent = `${node.prompt_rules.length} rules, ${node.python_tools.length} tools, ${node.meta_rules.length} meta`;
  document.getElementById("activeConfig").innerHTML = `
    <div class="active-box">
      <h4>Active Prompt Rules (${node.prompt_rules.length})</h4>
      ${node.prompt_rules.length ? node.prompt_rules.map((r, i) => `<div class="active-item"><b>${i+1}. ${esc(r.title)}:</b> ${esc(r.content)}</div>`).join("") : '<div class="empty-hint">Base prompt only</div>'}
    </div>
    <div class="active-box">
      <h4>Active Sandboxed Python Tools (${node.python_tools.length})</h4>
      ${node.python_tools.length ? node.python_tools.map((t, i) => `<div class="active-item"><b>${i+1}. ${esc(t.title)}</b><pre class="mono" style="margin:3px 0 0 0;white-space:pre-wrap;">${esc(t.content.slice(0, 220))}${t.content.length > 220 ? "..." : ""}</pre></div>`).join("") : '<div class="empty-hint">No Python tools attached</div>'}
    </div>
  `;

  // Negative Memory
  const negList = document.getElementById("negMemList");
  const rej = node.rejected_history || [];
  negList.innerHTML = rej.length
    ? rej.slice(-6).reverse().map(r => `
        <div class="neg-item">
          <div><span class="badge badge-${esc(r.status)}">${esc(r.status.toUpperCase())}</span> <b>[${esc(r.kind)}] ${esc(r.title)}</b></div>
          <div class="muted">${esc(r.reason)}</div>
        </div>
      `).join("")
    : `<div class="empty-hint">No rejected patches recorded yet.</div>`;

  renderCases(node, parent);
}

function renderCases(node, parent) {
  const wrap = document.getElementById("caseTableWrap");
  const rawCases = (node.case_results && node.case_results[activeSplit]) || [];
  const pMap = {};
  if (parent && parent.case_results && parent.case_results[activeSplit]) {
    parent.case_results[activeSplit].forEach(c => pMap[c.item_id] = c);
  }
  if (!rawCases.length) {
    wrap.innerHTML = `<div class="empty-hint" style="padding:10px;">No results stored for split "${esc(activeSplit)}".</div>`;
    return;
  }
  // Surface changed items (BROKEN, FIXED, or Raw!=Final) first for rapid inspection
  const cases = [...rawCases].sort((a, b) => {
    const pa = pMap[a.item_id], pb = pMap[b.item_id];
    const rank = (c, prev) => {
      if (prev && prev.passed && !c.passed) return 0; // BROKEN first
      if (prev && !prev.passed && c.passed) return 1; // FIXED second
      if (prev && String(prev.final_output).trim() !== String(c.final_output).trim()) return 2;
      if (c.raw_output && String(c.raw_output).trim() !== String(c.final_output).trim()) return 3;
      return c.passed ? 5 : 4;
    };
    const d = rank(a, pa) - rank(b, pb);
    return d !== 0 ? d : String(a.item_id).localeCompare(String(b.item_id));
  });
  wrap.innerHTML = `
    <table class="case-tbl">
      <thead>
        <tr>
          <th style="width:86px;">Item</th>
          <th style="width:94px;">Status</th>
          <th>Raw vs. Final / Parent Diff</th>
          <th style="width:210px;">Diagnostic</th>
        </tr>
      </thead>
      <tbody>
        ${cases.map(c => {
          const prev = pMap[c.item_id];
          let tag = c.passed ? '<span class="badge badge-keep">PASS</span>' : '<span class="badge badge-harmful">FAIL</span>';
          if (prev && !prev.passed && c.passed) tag = '<span class="badge badge-keep">FIXED ↑</span>';
          if (prev && prev.passed && !c.passed) tag = '<span class="badge badge-harmful">BROKEN ↓</span>';

          const rawStr = String(c.raw_output ?? "").trim();
          const finStr = String(c.final_output ?? "").trim();
          const prevStr = prev ? String(prev.final_output ?? "").trim() : finStr;
          let diffHtml = "";
          if (rawStr && rawStr !== finStr && finStr.startsWith(rawStr.replace(/\s*\[(?:END|DONE|OK)\]\s*$/, ""))) {
            const tailRaw = rawStr.length > 110 ? "…" + rawStr.slice(-110) : rawStr;
            const tailFin = finStr.length > 135 ? "…" + finStr.slice(-135) : finStr;
            diffHtml = `<div class="diff-line"><span class="diff-tag">RAW</span> ${esc(tailRaw)}</div>` +
                       `<div class="diff-line diff-mod"><span class="diff-tag diff-tag-tool">TOOL</span> ${esc(tailFin)}</div>`;
          } else if (prev && prevStr !== finStr) {
            const showPrev = prevStr.length > 135 ? prevStr.slice(0, 135) + "…" : prevStr;
            const showFin = finStr.length > 135 ? finStr.slice(0, 135) + "…" : finStr;
            diffHtml = `<div class="diff-line diff-old"><span class="diff-tag">PARENT</span> ${esc(showPrev)}</div>` +
                       `<div class="diff-line ${c.passed ? 'diff-fix' : 'diff-brk'}"><span class="diff-tag">${c.passed ? 'NOW' : 'REGR'}</span> ${esc(showFin)}</div>`;
          } else if (rawStr && rawStr !== finStr) {
            const tailRaw = rawStr.length > 105 ? "…" + rawStr.slice(-105) : rawStr;
            const tailFin = finStr.length > 125 ? "…" + finStr.slice(-125) : finStr;
            diffHtml = `<div class="diff-line"><span class="diff-tag">RAW</span> ${esc(tailRaw)}</div>` +
                       `<div class="diff-line diff-mod"><span class="diff-tag diff-tag-tool">FINAL</span> ${esc(tailFin)}</div>`;
          } else {
            diffHtml = esc(finStr.length > 140 ? finStr.slice(0, 140) + "…" : finStr);
          }
          return `
            <tr>
              <td class="mono">${esc(c.item_id)}</td>
              <td>${tag}</td>
              <td class="mono">${diffHtml}</td>
              <td class="mono">${esc(c.passed ? "OK" : c.error_reason)}</td>
            </tr>
          `;
        }).join("")}
      </tbody>
    </table>
  `;
}

function renderSwaps() {
  const el = document.getElementById("swapPanel");
  if (!swaps.length) {
    el.innerHTML = `<div class="empty-hint">No Editor-Swap probe recorded for this run yet. Click <b>Editor-Swap Probe</b> above to compare Seed vs Evolved Meta-Editor.</div>`;
    return;
  }
  const s = swaps[0].result;
  const se = s.seed_editor, ee = s.evolved_editor;
  const evoWins = ee.keep_rate >= se.keep_rate;
  el.innerHTML = `
    <div class="swap-grid">
      <div class="swap-box">
        <div class="kpi-label">Seed Editor (G0)</div>
        <div class="swap-big">${fmtPct(se.keep_rate)} Keep</div>
        <div class="muted">${se.keep_count}/${se.num_proposed} kept · Best ΔVal ${fmtDelta(se.best_val_delta)}</div>
      </div>
      <div class="swap-box ${evoWins ? 'winner' : ''}">
        <div class="kpi-label">Evolved Editor (${esc(s.evolved_node_id.slice(-4))})</div>
        <div class="swap-big">${fmtPct(ee.keep_rate)} Keep</div>
        <div class="muted">${ee.keep_count}/${ee.num_proposed} kept · Best ΔVal ${fmtDelta(ee.best_val_delta)}</div>
      </div>
    </div>
    <div class="swap-adv">Keep-Rate Advantage: ${fmtDelta(s.keep_rate_advantage)} · Best ΔVal Advantage: ${fmtDelta(s.val_gain_advantage)}</div>
  `;
}

// Event bindings
document.getElementById("runSelect").addEventListener("change", e => loadTree(e.target.value));

document.querySelectorAll(".tab-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    activeSplit = btn.dataset.split;
    const node = nodes.find(n => n.node_id === selectedNodeId);
    const parent = nodes.find(n => n.node_id === node?.parent_id);
    if (node) renderCases(node, parent);
  });
});

document.getElementById("btnStep").addEventListener("click", async () => {
  if (!currentRun || !selectedNodeId) return;
  setStatus("Running +1 live RSITree RSI generation (proposing atomic patches + counterfactual attribution)...");
  try {
    const res = await fetchJSON("/api/step", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_id: currentRun.run_id, parent_id: selectedNodeId, num_patches: 3 }),
    });
    await loadTree(currentRun.run_id, res.node.node_id);
    setStatus(`Created ${res.node.node_id} (Val ${fmtPct(res.node.val_score)}, Test ${fmtPct(res.node.test_score)})`);
  } catch (err) {
    setStatus("Error: " + err.message);
  }
});

document.getElementById("btnCherryPick").addEventListener("click", async () => {
  const node = nodes.find(n => n.node_id === selectedNodeId);
  if (!node || !node.parent_id) return setStatus("Select a G1+ node with candidate patches to cherry-pick from its parent.");
  const selectedIds = Array.from(document.querySelectorAll(".patch-chk:checked")).map(el => el.dataset.pid);
  setStatus(`Forking from ${node.parent_id} with ${selectedIds.length} cherry-picked patch(es)...`);
  try {
    const res = await fetchJSON("/api/fork", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ parent_id: node.node_id, selected_patch_ids: selectedIds }),
    });
    await loadTree(currentRun.run_id, res.node.node_id);
    setStatus(`Human-steered fork ${res.node.node_id} created (Val ${fmtPct(res.node.val_score)}, Test ${fmtPct(res.node.test_score)})`);
  } catch (err) {
    setStatus("Error: " + err.message);
  }
});

document.getElementById("btnCustomFork").addEventListener("click", async () => {
  if (!selectedNodeId) return;
  const rTitle = document.getElementById("customRuleTitle").value;
  const rContent = document.getElementById("customRuleContent").value;
  const tTitle = document.getElementById("customToolTitle").value;
  const tCode = document.getElementById("customToolCode").value;
  if (!rContent.trim() && !tCode.trim()) return setStatus("Enter a custom rule or Python tool before forking.");
  setStatus("Evaluating custom human edit & forking new branch...");
  try {
    const res = await fetchJSON("/api/fork", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        parent_id: selectedNodeId,
        custom_rule_title: rTitle,
        custom_rule_content: rContent,
        custom_tool_title: tTitle,
        custom_tool_code: tCode,
      }),
    });
    await loadTree(currentRun.run_id, res.node.node_id);
    setStatus(`Custom fork ${res.node.node_id} ready (Val ${fmtPct(res.node.val_score)}, Test ${fmtPct(res.node.test_score)})`);
  } catch (err) {
    setStatus("Error: " + err.message);
  }
});

document.getElementById("btnSwap").addEventListener("click", async () => {
  if (!currentRun || !selectedNodeId) return;
  setStatus("Running Editor-Swap Probe (Seed Editor vs Evolved Editor on G0 target)...");
  try {
    await fetchJSON("/api/editor-swap", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ run_id: currentRun.run_id, evolved_node_id: selectedNodeId }),
    });
    await loadTree(currentRun.run_id, selectedNodeId);
    setStatus("Editor-Swap Probe completed.");
  } catch (err) {
    setStatus("Error: " + err.message);
  }
});

document.getElementById("btnExport").addEventListener("click", () => {
  const node = nodes.find(n => n.node_id === selectedNodeId);
  if (!node) return;
  const blob = new Blob([JSON.stringify(node, null, 2)], { type: "application/json" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `rsitree_${node.node_id}.json`;
  a.click();
});

loadRuns();
