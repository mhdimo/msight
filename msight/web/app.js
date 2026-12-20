/* msight — Nsight-style Desktop Workstation Timeline & Kernel Inspector */

/* Apple Xcode Instruments / Metal System Trace refined color palette */
const NSIGHT_CAT_COLORS = {
  "GEMM / Linear": "#64d2ff",
  "Quantized MatMul": "#30d158",
  "MoE / Experts": "#ff6b35",
  "Attention / KV": "#bf5af2",
  "Norm (RMS/Layer)": "#ffd60a",
  "RoPE / PosEmb": "#ff375f",
  "Activation": "#5ac8fa",
  "Softmax / Sample": "#ff9f0a",
  "Reduction": "#66d4cf",
  "Memory / Copy": "#ff453a",
  "Quant / Cast": "#a8e05f",
  "Elementwise": "#8e8e93",
  "Blit / DMA": "#ff6961",
  "Other / RNG": "#636366",
};

function catColor(cat, fallback) {
  return NSIGHT_CAT_COLORS[cat] || fallback || "#6e6e6e";
}

let STATE = {
  data: null,
  activeView: "a",
  activeDock: "llm",
  viewStartMs: 0,
  viewEndMs: 1,
  highlightKernel: "",
  selectedKernelName: null,
  kdTab: "overview",
  categoryFilter: "",
  sortKey: "total_ms",
  sortAsc: false,
  dragging: false,
  dragStartX: 0,
  dragStartViewS: 0,
  dragStartViewE: 0,
  hoverX: null,
  hitBoxes: [],
};

function fmtMs(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "n/a";
  if (Math.abs(v) >= 1000) return (v / 1000).toFixed(3) + " s";
  if (Math.abs(v) >= 1) return v.toFixed(2) + " ms";
  return (v * 1000).toFixed(1) + " µs";
}

function fmtUs(v) {
  if (v === null || v === undefined || Number.isNaN(v)) return "n/a";
  if (Math.abs(v) >= 1000) return (v / 1000).toFixed(2) + " ms";
  return v.toFixed(1) + " µs";
}

function fmtInt(v) {
  return Math.round(v || 0).toLocaleString();
}

function esc(s) {
  return String(s ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function activePayload() {
  if (!STATE.data) return null;
  return STATE.activeView === "b" && STATE.data.trace_b
    ? STATE.data.trace_b
    : STATE.data.trace_a;
}

async function init() {
  const res = await fetch("/api/data");
  STATE.data = await res.json();
  buildTabs();
  STATE.activeView = STATE.data.diff ? "diff" : "a";
  bindControls();
  renderAll();
}

function buildTabs() {
  const nav = document.getElementById("view-tabs");
  nav.innerHTML = "";
  const aName = STATE.data.trace_a.analysis.overview.name;
  const items = [{ id: "a", label: `Trace A: ${aName}` }];
  if (STATE.data.trace_b) {
    const bName = STATE.data.trace_b.analysis.overview.name;
    items.push({ id: "b", label: `Trace B: ${bName}` });
    items.push({ id: "diff", label: "Compare (A vs B)" });
  }
  for (const it of items) {
    const btn = document.createElement("button");
    btn.className = "tab-btn";
    btn.textContent = it.label;
    btn.dataset.view = it.id;
    btn.addEventListener("click", () => {
      STATE.activeView = it.id;
      STATE.highlightKernel = "";
      STATE.categoryFilter = "";
      resetZoom();
      renderAll();
    });
    nav.appendChild(btn);
  }
}

function resetZoom() {
  const p = activePayload();
  if (!p) return;
  STATE.viewStartMs = 0;
  STATE.viewEndMs = Math.max(0.05, p.timeline.span_ms);
}

function switchDock(dockId) {
  STATE.activeDock = dockId;
  for (const b of document.querySelectorAll(".dock-tab")) {
    b.classList.toggle("active", b.dataset.dock === dockId);
  }
  for (const id of ["llm", "kernels", "memory3d", "diagnostics", "stacks", "categories"]) {
    document.getElementById(`dock-${id}`).classList.toggle("hidden", id !== dockId);
  }
  document.getElementById("kernel-tools").classList.toggle("hidden", dockId !== "kernels");
  if (dockId === "memory3d") {
    renderMem3DLegend(activePayload());
    drawMem3D();
  } else if (dockId === "llm") {
    renderLLMView(activePayload());
  }
}

function renderAll() {
  for (const btn of document.querySelectorAll(".tab-btn")) {
    btn.classList.toggle("active", btn.dataset.view === STATE.activeView);
  }
  const p = activePayload();
  const ov = p.analysis.overview;
  document.getElementById("trace-title").textContent = ov.name;
  const mtlTag = ov.mtl4_cb_count > 0 ? " | Metal 4" : " | Metal 3";
  document.getElementById("device-badge").textContent = ov.device + mtlTag;
  document.getElementById("mode-badge").textContent =
    ov.timing_precision === "exact_per_dispatch"
      ? "HW Counters: Per-Dispatch"
      : ov.has_hw_timestamps
      ? "HW Counters: Per-Pass"
      : "CB Timestamps";

  const singleEl = document.getElementById("single-view");
  const diffEl = document.getElementById("diff-view");

  if (STATE.activeView === "diff" && STATE.data.diff) {
    singleEl.classList.add("hidden");
    diffEl.classList.remove("hidden");
    renderDiffView();
  } else {
    diffEl.classList.add("hidden");
    singleEl.classList.remove("hidden");
    if (STATE.viewEndMs <= STATE.viewStartMs || STATE.viewEndMs > p.timeline.span_ms * 1.5) {
      resetZoom();
    }
    renderKPIs(p);
    renderLLMView(p);
    renderDiagnostics(p);
    renderCategories(p);
    renderBubbleStacks(p);
    renderKernelTable(p);
    switchDock(STATE.activeDock);
    drawTimeline();
  }
}

function renderKPIs(p) {
  const ov = p.analysis.overview;
  const idlePct = Math.max(0, 100 - ov.gpu_util_span_pct);
  const cpuPct = ov.gpu_span_ms > 0 ? (100 * ov.cpu_starved_ms) / ov.gpu_span_ms : 0;
  const drvPct = Math.max(0, idlePct - cpuPct);
  const utilCol = ov.gpu_util_span_pct >= 75 ? "#30d158" : ov.gpu_util_span_pct >= 45 ? "#ff9f0a" : "#ff453a";

  const hwSub =
    ov.hw_dev_util_avg_pct !== null && ov.hw_dev_util_avg_pct !== undefined
      ? `IOKit HW Avg ${ov.hw_dev_util_avg_pct.toFixed(0)}% · Peak ${ov.hw_dev_util_peak_pct}%`
      : `Active ${fmtMs(ov.gpu_active_ms)} / ${fmtMs(ov.gpu_span_ms)}`;

  const cells = [
    {
      label: "GPU Utilization",
      val: `${ov.gpu_util_span_pct.toFixed(1)}%`,
      color: utilCol,
      sub: hwSub,
      bar: [
        { pct: ov.gpu_util_span_pct, color: "#30d158" },
        { pct: cpuPct, color: "#ff453a" },
        { pct: drvPct, color: "#ff9f0a" },
      ],
    },
    {
      label: "GPU Idle Bubbles",
      val: fmtMs(ov.gpu_idle_ms),
      color: idlePct >= 25 ? "#ff453a" : "#f5f5f7",
      sub: `CPU-starved ${fmtMs(ov.cpu_starved_ms)} · Max ${fmtUs(ov.bubble_max_us)}`,
    },
    {
      label: "Dispatches / CBs",
      val: `${fmtInt(ov.dispatch_count)} / ${fmtInt(ov.cb_count)}`,
      color: "#e6e6e6",
      sub: `${ov.dispatches_per_cb.toFixed(1)} disp/CB · ${fmtInt(ov.dispatches_per_sec)} disp/s`,
    },
    {
      label: "Peak Metal VRAM",
      val: `${ov.peak_dev_alloc_mb.toFixed(1)} MB`,
      color: "#e6e6e6",
      sub: `RSS ${ov.peak_rss_mb.toFixed(0)} MB · ${ov.alloc_count} alloc / ${ov.free_count} free`,
    },
    {
      label: "Queue Lat / Syncs",
      val: fmtUs(ov.queue_lat_avg_us),
      color: "#e6e6e6",
      sub: `P95 ${fmtUs(ov.queue_lat_p95_us)} · Sync ${fmtMs(ov.sync_wait_total_ms)}`,
    },
  ];

  document.getElementById("kpi-strip").innerHTML = cells
    .map(
      (c) => `
    <div class="kpi-cell">
      <div class="kpi-label">${esc(c.label)}</div>
      <div class="kpi-val-row"><span class="kpi-value" style="color:${c.color}">${esc(c.val)}</span></div>
      <div class="kpi-sub">${esc(c.sub)}</div>
      ${
        c.bar
          ? `<div class="kpi-bar">${c.bar
              .map((s) => `<div style="width:${Math.max(0, s.pct)}%;background:${s.color}"></div>`)
              .join("")}</div>`
          : ""
      }
    </div>`
    )
    .join("");
}

function renderDiagnostics(p) {
  const el = document.getElementById("diagnostics-list");
  const diags = p.analysis.diagnostics || [];
  if (!diags.length) {
    el.innerHTML = `<div class="mono-dim" style="padding:8px">No bottlenecks flagged.</div>`;
    return;
  }
  el.innerHTML = diags
    .map(
      (d) => `
    <div class="diag-card ${esc(d.severity)}">
      <div class="diag-head">
        <span>[${esc(d.severity).toUpperCase()}] ${esc(d.title)}${d.confidence ? ` <span class="prov-badge ${d.confidence === "high" ? "measured" : "estimated"}">conf: ${esc(d.confidence)}</span>` : ""}</span>
        <span class="diag-metric">${esc(d.metric)}</span>
      </div>
      <div class="diag-detail">${esc(d.detail)}</div>
      ${
        d.possible_cause || d.suggested_optimization
          ? `<div class="diag-meta-grid">
               <div><strong>Cause:</strong> ${esc(d.possible_cause || "—")}</div>
               <div><strong>Action:</strong> ${esc(d.suggested_optimization || "—")}</div>
               ${d.assumptions ? `<div style="grid-column:1/-1"><strong>Scope / Assumptions:</strong> ${esc(d.assumptions)}</div>` : ""}
             </div>`
          : ""
      }
    </div>`
    )
    .join("");
}

function renderCategories(p) {
  const cats = p.analysis.categories || [];
  const bar = document.getElementById("cat-stacked-bar");
  bar.innerHTML = cats
    .map((c) => {
      const col = catColor(c.category, c.color);
      return `<div class="stacked-seg" data-cat="${esc(c.category)}" title="${esc(c.category)}: ${c.total_ms.toFixed(
        2
      )} ms (${c.pct_gpu.toFixed(1)}%)" style="width:${Math.max(0.4, c.pct_gpu)}%;background:${col}"></div>`;
    })
    .join("");

  const wrap = document.getElementById("cat-table-wrap");
  wrap.innerHTML = `
    <table class="ns-table">
      <thead><tr><th>Category</th><th class="num">Total GPU (ms)</th><th class="num">GPU (%)</th><th class="num">Instances</th><th class="num">Bound (GB)</th></tr></thead>
      <tbody>
        ${cats
          .map((c) => {
            const col = catColor(c.category, c.color);
            return `
          <tr data-cat="${esc(c.category)}" class="${STATE.categoryFilter === c.category ? "selected" : ""}">
            <td><span class="cat-tag"><span class="swatch" style="background:${col}"></span>${esc(c.category)}</span></td>
            <td class="num">${c.total_ms.toFixed(3)}</td>
            <td class="num">${c.pct_gpu.toFixed(1)}%</td>
            <td class="num">${fmtInt(c.calls)}</td>
            <td class="num">${c.bound_gb.toFixed(2)}</td>
          </tr>`;
          })
          .join("")}
      </tbody>
    </table>`;

  const toggleCat = (cat) => {
    STATE.categoryFilter = STATE.categoryFilter === cat ? "" : cat;
    document.getElementById("kernel-filter").value = STATE.categoryFilter;
    renderCategories(p);
    renderKernelTable(p);
    drawTimeline();
  };
  for (const el of wrap.querySelectorAll("tr[data-cat]")) el.addEventListener("click", () => toggleCat(el.dataset.cat));
  for (const el of bar.querySelectorAll(".stacked-seg")) el.addEventListener("click", () => toggleCat(el.dataset.cat));
}

function renderBubbleStacks(p) {
  const ov = p.analysis.overview;
  const bh = p.analysis.bubble_hotspots || [];
  const ch = p.analysis.cpu_hotspots || [];
  const nbh = p.analysis.native_bubble_hotspots || [];
  const nch = p.analysis.native_cpu_hotspots || [];
  const nh = p.analysis.native_hotspots || [];
  const rows = bh.length ? bh : ch;
  const natRows = nbh.length ? nbh : nch;

  const pyText = bh.length
    ? `${ov.pystack_bubble_samples} Python idle samples (${ov.pystack_samples} total)`
    : `${ov.pystack_samples} Python samples`;
  const natText = ov.natstack_samples
    ? ` · ${ov.natstack_bubble_samples || 0} Native SIGPROF idle samples (${ov.natstack_samples} total)`
    : "";
  document.getElementById("stacks-meta").textContent = pyText + natText;

  let html = "";
  if (rows.length) {
    html += `
      <table class="ns-table">
        <thead>
          <tr>
            <th>Python Call-Stack Frame (file:line function)</th>
            <th class="num">Self (%)</th>
            <th class="num">Inclusive (%)</th>
            <th class="num">Samples</th>
          </tr>
        </thead>
        <tbody>
          ${rows
            .map(
              (h) => `
            <tr>
              <td style="font-family:var(--mono)">${esc(h.frame)}</td>
              <td class="num" style="color:${h.self_pct >= 20 ? "#ff453a" : "inherit"}">${h.self_pct.toFixed(1)}%</td>
              <td class="num">${h.incl_pct.toFixed(1)}%</td>
              <td class="num">${fmtInt(h.self_samples)}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  } else if (!natRows.length) {
    html += `<div class="mono-dim" style="padding:12px">No Python or native stack samples in this trace (pass <code>--native-stacks</code> for C/C++/Rust/Swift engines or keep Python stack sampling enabled).</div>`;
  }

  if (natRows.length) {
    html += `
      <div class="sub-bar" style="border-top:1px solid rgba(255,255,255,0.08)">Continuous Native C/C++/Rust/ObjC CPU Stacks (${nbh.length ? "Inside GPU Idle Bubbles" : "All Samples"})</div>
      <table class="ns-table">
        <thead>
          <tr>
            <th>Native Symbol (image:symbol)</th>
            <th class="num">Self (%)</th>
            <th class="num">Inclusive (%)</th>
            <th class="num">Samples</th>
          </tr>
        </thead>
        <tbody>
          ${natRows
            .map(
              (h) => `
            <tr>
              <td style="font-family:var(--mono)">${esc(h.frame)}</td>
              <td class="num" style="color:${h.self_pct >= 20 ? "#ff453a" : "inherit"}">${h.self_pct.toFixed(1)}%</td>
              <td class="num">${h.incl_pct.toFixed(1)}%</td>
              <td class="num">${fmtInt(h.self_samples)}</td>
            </tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }

  if (nh.length) {
    html += `
      <div class="sub-bar" style="border-top:1px solid rgba(255,255,255,0.08)">Native C/C++/Rust Commit Callsites After CPU-Starved Gaps</div>
      <table class="ns-table">
        <thead><tr><th>Native Symbol</th><th class="num">Share (%)</th><th class="num">Count</th></tr></thead>
        <tbody>
          ${nh
            .map(
              (h) => `<tr><td style="font-family:var(--mono)">${esc(h.frame)}</td><td class="num">${h.pct.toFixed(1)}%</td><td class="num">${h.count}</td></tr>`
            )
            .join("")}
        </tbody>
      </table>`;
  }
  const offh = p.analysis.off_cpu_hotspots || [];
  if (offh.length) {
    html += `
      <h4 style="margin:14px 0 6px;font-size:11px;color:var(--text-dim);text-transform:uppercase">Off-CPU Blocked Stacks (Mach Wall-Clock Sampler: waitUntilCompleted / Locks / GIL)</h4>
      <table class="ns-table">
        <thead><tr><th>Native Frame (image:symbol)</th><th class="num">Self %</th><th class="num">Incl %</th><th class="num">Samples</th></tr></thead>
        <tbody>
          ${offh.map((h) => `<tr><td style="font-family:var(--mono)">${esc(h.frame)}</td><td class="num">${h.self_pct.toFixed(1)}%</td><td class="num">${h.incl_pct.toFixed(1)}%</td><td class="num">${h.self_samples}</td></tr>`).join("")}
        </tbody>
      </table>`;
  }
  const ths = p.analysis.threads || [];
  if (ths.length) {
    html += `
      <h4 style="margin:14px 0 6px;font-size:11px;color:var(--text-dim);text-transform:uppercase">Per-Thread On-CPU vs Off-CPU Utilization (Mach)</h4>
      <table class="ns-table">
        <thead><tr><th>PID:TID</th><th class="num">On-CPU %</th><th class="num">Off-CPU %</th><th class="num">Avg Mach CPU %</th><th class="num">Samples</th></tr></thead>
        <tbody>
          ${ths.map((t) => `<tr><td style="font-family:var(--mono)">${t.pid}:${t.tid}</td><td class="num">${t.on_cpu_pct.toFixed(1)}%</td><td class="num">${t.off_cpu_pct.toFixed(1)}%</td><td class="num">${t.avg_mach_cpu_pct.toFixed(1)}%</td><td class="num">${t.samples}</td></tr>`).join("")}
        </tbody>
      </table>`;
  }
  document.getElementById("stacks-table-wrap").innerHTML = html;
}

function provBadge(kind) {
  const labels = {
    hardware: "HW Measured",
    measured: "Measured",
    compiler: "Compiler",
    apple_tooling: "Apple Tooling",
    software_derived: "Derived",
    static_analysis: "Static Analysis",
    static_source: "Static Analysis",
    estimated: "Estimated",
    imported: "Apple Tooling",
    xctrace: "Apple Tooling",
    unsupported: "Unsupported",
  };
  const cls = labels[kind] ? kind : "unsupported";
  return `<span class="prov-badge ${cls}">${labels[cls]}</span>`;
}

function renderKernelDetails(p) {
  const panel = document.getElementById("kernel-detail-panel");
  if (!panel) return;
  if (!STATE.selectedKernelName || !p) {
    panel.classList.add("hidden");
    return;
  }
  const k = (p.analysis.kernels || []).find((x) => (x.kernel_id || x.name) === STATE.selectedKernelName || x.name === STATE.selectedKernelName);
  if (!k) {
    panel.classList.add("hidden");
    return;
  }
  panel.classList.remove("hidden");
  const pv = k.provenance || {};
  const col = catColor(k.category, k.color);
  const bwStr = k.est_bw_gbs !== null && k.est_bw_gbs !== undefined
    ? `${k.est_bw_gbs.toFixed(1)} GB/s${k.bw_exceeds_dram ? " (>DRAM: partial slice/L2)" : (k.bw_eff_pct != null ? ` (${k.bw_eff_pct.toFixed(0)}%)` : "")}`
    : "n/a (use --per-dispatch)";

  const tabs = [
    { id: "overview", label: "Overview" },
    { id: "launch", label: "Launch & Reflect" },
    { id: "source", label: k.shader_source ? "Shader Source ●" : "Shader Source" },
    { id: "recs", label: `Guidance (${(k.recommendations || []).length})` },
  ];

  let bodyHtml = "";
  if (STATE.kdTab === "overview") {
    const scopeTag = k.exact ? "HW Dispatch" : "Encoder Averaged";
    bodyHtml = `
      <div class="kd-section-title">Execution Timing (${scopeTag}${k.perturbation && k.perturbation !== "none" ? ` · Perturbation: ${esc(k.perturbation)}` : ""})</div>
      <div class="kv-row"><span>Total GPU Time ${provBadge(pv.timing || (k.exact ? "hardware" : "estimated"))}</span><span class="kv-val">${k.timing_scope === "unmeasured" ? "Unmeasured" : `${k.total_ms.toFixed(3)} ms (${k.pct_gpu.toFixed(1)}%)`}</span></div>
      <div class="kv-row"><span>Dispatches</span><span class="kv-val">${fmtInt(k.calls)}${k.indirect_calls ? ` (${k.indirect_calls} indirect)` : ""}${k.icb_calls ? ` (${k.icb_calls} ICB)` : ""}</span></div>
      <div class="kv-row"><span>Avg / P50 / P95 / P99</span><span class="kv-val">${k.timing_scope === "unmeasured" ? "—" : `${k.avg_us.toFixed(1)} / ${k.p50_us.toFixed(1)} / ${k.p95_us.toFixed(1)} / ${(k.p99_us ?? k.max_us).toFixed(1)} µs`}</span></div>
      ${k.persistent_tg_hint ? `<div class="kv-row"><span>Persistent TG Hint ${provBadge("compiler")}</span><span class="kv-val">${k.persistent_tg_hint} TGs/grid</span></div>` : ""}
      <div class="kd-section-title">Memory, Compute &amp; Provenance</div>
      <div class="kv-row"><span>Classification</span><span class="kv-val">${esc(k.bound_type || "—")}</span></div>
      <div class="kv-row"><span>Logical Bound Buffers ${provBadge("measured")}</span><span class="kv-val">${k.avg_bound_mb.toFixed(2)} MB</span></div>
      <div class="kv-row"><span>Bound-Buffer BW Proxy ${provBadge(pv.bandwidth || "estimated")}</span><span class="kv-val">${bwStr}</span></div>
      <div class="kv-row"><span>Launch SIMD Fill ${provBadge(pv.simd_eff || "estimated")}</span><span class="kv-val">${k.simd_eff_pct.toFixed(0)}%</span></div>
      <div class="kv-row"><span>Achieved Occupancy ${provBadge("unsupported")}</span><span class="kv-val">Use --gputrace / Xcode</span></div>
      <div class="kv-row"><span>HW DRAM Bytes / FLOPs ${provBadge("unsupported")}</span><span class="kv-val">Not exposed in public Metal</span></div>
      <div class="kv-row"><span>L1/L2 Cache &amp; ALU ${provBadge(pv.cache_stalls || "unsupported")}</span><span class="kv-val">${pv.cache_stalls === "apple_tooling" ? "Device-wide via xctrace" : "Use --gputrace in Xcode"}</span></div>
    `;
  } else if (STATE.kdTab === "launch") {
    const gridStr = k.sample_grid ? `[${k.sample_grid.join(" × ")}]` : "—";
    const tgStr = k.sample_tg ? `[${k.sample_tg.join(" × ")}]` : "—";
    const binds = (k.reflection && k.reflection.bindings) || [];
    const bindTable = binds.length
      ? `<div class="kd-section-title">Compiler Reflection Bindings ${provBadge("compiler")}</div>
         <table class="kd-mini-table">
           <thead><tr><th>Idx</th><th>Name</th><th>Type</th><th>Access</th><th>Size</th></tr></thead>
           <tbody>${binds.map((b) => `<tr><td>${b.index}</td><td>${esc(b.name || "—")}</td><td>${esc(b.type)}</td><td>${esc(b.access)}</td><td>${b.data_size ? `${b.data_size}B` : "—"}</td></tr>`).join("")}</tbody>
         </table>`
      : "";
    bodyHtml = `
      <div class="kd-section-title">Launch Configuration ${provBadge("measured")}</div>
      <div class="kv-row"><span>Sample Grid</span><span class="kv-val">${gridStr}</span></div>
      <div class="kv-row"><span>Sample Threadgroup</span><span class="kv-val">${tgStr} (avg ${fmtInt(k.avg_tg_size)} th)</span></div>
      <div class="kv-row"><span>Avg Total Threads</span><span class="kv-val">${fmtInt(k.avg_threads)}</span></div>
      <div class="kv-row"><span>Threadgroup SRAM</span><span class="kv-val">${fmtInt(k.tg_mem_bytes || 0)} B / 32,768 B</span></div>
      <div class="kv-row"><span>Bindings (Args / Tex / Smp)</span><span class="kv-val">${k.args_max || 0} / ${k.texs_max || 0} / ${k.samplers_max || 0}</span></div>
      <div class="kd-section-title">Theoretical Occupancy &amp; Register Pressure ${provBadge("compiler")}</div>
      <div class="kv-row"><span>Max Threads / TG</span><span class="kv-val">${k.max_tg || 1024} / 1024</span></div>
      <div class="kv-row"><span>Register Pressure</span><span class="kv-val">${esc(k.reg_pressure || "Low")} (${k.reg_occupancy_pct ?? 100}% cap)</span></div>
      <div class="kv-row"><span>TG SRAM Cap</span><span class="kv-val">${k.tg_mem_occupancy_pct ?? 100}%</span></div>
      <div class="kv-row"><span>Theoretical Occupancy Ceiling</span><span class="kv-val">${k.est_occupancy_pct ?? 100}%</span></div>
      <div class="kv-row"><span>Primary Limiter</span><span class="kv-val">${esc(k.occupancy_limiter || "Balanced")}</span></div>
      <div class="kv-row"><span>Launched TG Fill</span><span class="kv-val">${k.launch_tg_fill_pct ?? 100}% of max_tg</span></div>
      ${bindTable}
    `;
  } else if (STATE.kdTab === "source") {
    if (k.shader_source) {
      const sm = k.static_msl;
      const smHtml = sm
        ? `<div class="kd-section-title">Static MSL Op Profile ${provBadge("static_source")}</div>
           <div class="kv-row"><span>Lines / Precisions</span><span class="kv-val">${sm.lines} lines · ${[sm.uses_fp16_bf16 ? "FP16/BF16" : "", sm.uses_fp32 ? "FP32" : ""].filter(Boolean).join("+") || "—"}</span></div>
           <div class="kv-row"><span>FMA / simdgroup_matrix / simd_*</span><span class="kv-val">${sm.fma_ops} / ${sm.simdgroup_matrix_ops} / ${sm.simd_collective_ops}</span></div>
           <div class="kv-row"><span>Barriers / Atomics / Textures</span><span class="kv-val">${sm.barriers} / ${sm.atomics} / ${sm.texture_ops}</span></div>`
        : "";
      bodyHtml = `
        ${smHtml}
        <div class="kd-section-title">Captured Metal Shader Source (MSL) ${provBadge("measured")}</div>
        <pre class="kd-code">${esc(k.shader_source)}</pre>
      `;
    } else {
      bodyHtml = `
        <div class="kd-section-title">Metal Shader Source ${provBadge("unsupported")}</div>
        <div class="mono-dim" style="line-height:1.5;padding:6px 0">
          This kernel was loaded from a precompiled <code>.metallib</code> binary rather than runtime <code>newLibraryWithSource:</code> compilation, so MSL source text is not present in memory.<br/><br/>
          Record with <code>--gputrace step.gputrace</code> and open it in Xcode Metal Debugger for per-line shader source &amp; AGX counter attribution.
        </div>
      `;
    }
  } else {
    bodyHtml = `
      <div class="kd-section-title">Optimization Guidance</div>
      ${(k.recommendations || []).map((r) => `<div class="kd-rec-item">${esc(r)}</div>`).join("")}
    `;
  }

  panel.innerHTML = `
    <div class="kd-header">
      <div>
        <div class="kd-title">${esc(k.name)}</div>
        <div class="kd-sub"><span class="swatch" style="background:${col}"></span>${esc(k.category)} · ${fmtInt(k.calls)} dispatches · ${k.pct_gpu.toFixed(1)}% GPU</div>
      </div>
      <button id="kd-close-btn" class="kd-close" title="Close Kernel Details">×</button>
    </div>
    <div class="kd-tabs">
      ${tabs.map((t) => `<button class="kd-tab ${STATE.kdTab === t.id ? "active" : ""}" data-kdtab="${t.id}">${esc(t.label)}</button>`).join("")}
    </div>
    <div class="kd-body">${bodyHtml}</div>
  `;

  document.getElementById("kd-close-btn").addEventListener("click", () => {
    STATE.selectedKernelName = null;
    STATE.highlightKernel = "";
    document.getElementById("tl-search").value = "";
    renderKernelTable(p);
    drawTimeline();
  });
  for (const btn of panel.querySelectorAll(".kd-tab")) {
    btn.addEventListener("click", () => {
      STATE.kdTab = btn.dataset.kdtab;
      renderKernelDetails(p);
    });
  }
}

function renderKernelTable(p) {
  const q = (document.getElementById("kernel-filter").value || "").trim().toLowerCase();
  let rows = (p.analysis.kernels || []).filter((k) => {
    if (!q) return true;
    return k.name.toLowerCase().includes(q) || k.category.toLowerCase().includes(q);
  });

  rows.sort((a, b) => {
    const va = a[STATE.sortKey] ?? -1;
    const vb = b[STATE.sortKey] ?? -1;
    if (typeof va === "string") return STATE.sortAsc ? va.localeCompare(vb) : vb.localeCompare(va);
    return STATE.sortAsc ? va - vb : vb - va;
  });

  const tbody = document.getElementById("kernel-tbody");
  tbody.innerHTML = rows
    .slice(0, 300)
    .map((k) => {
      const kkey = k.kernel_id || k.name;
      const sel = (STATE.selectedKernelName === kkey || STATE.highlightKernel === k.name) ? "selected" : "";
      const bw = k.est_bw_gbs !== null && k.est_bw_gbs !== undefined ? k.est_bw_gbs.toFixed(1) : "—";
      const est = k.exact ? "" : "*";
      const col = catColor(k.category, k.color);
      const occ = k.est_occupancy_pct !== undefined ? k.est_occupancy_pct.toFixed(0) : "100";
      const reg = k.reg_pressure || "Low";
      const regCol = reg === "Severe" ? "#ff453a" : reg === "High" ? "#ff9f0a" : reg === "Moderate" ? "#ffd60a" : "#30d158";
      const occTip = `MaxTG: ${k.max_tg || 1024}/1024 · Reg: ${reg} (${k.reg_occupancy_pct ?? 100}%) · TGMem: ${k.tg_mem_bytes || 0} B · Limiter: ${k.occupancy_limiter || "Balanced"}${k.args_max ? ` · Args: ${k.args_max}` : ""}${k.texs_max ? ` · Tex: ${k.texs_max}` : ""}${k.indirect_calls ? ` · Indirect: ${k.indirect_calls}` : ""}`;
      return `
      <tr data-k="${esc(k.name)}" data-kid="${esc(kkey)}" class="${sel}">
        <td title="${esc(kkey)}"><span class="kernel-name">${esc(k.name)}</span>${k.fn_const_hash ? ` <span class="mono-dim" style="font-size:9.5px">#${esc(String(k.fn_const_hash).slice(-6))}</span>` : ""}</td>
        <td><span class="cat-tag"><span class="swatch" style="background:${col}"></span>${esc(k.category)}</span></td>
        <td class="num">${fmtInt(k.calls)}</td>
        <td class="num">${k.total_ms.toFixed(3)}${est}</td>
        <td class="num"><span class="pct-cell"><span>${k.pct_gpu.toFixed(1)}%</span><span class="mini-bar"><span class="mini-fill" style="width:${Math.min(100, k.pct_gpu)}%;background:${col}"></span></span></span></td>
        <td class="num">${k.avg_us.toFixed(1)}</td>
        <td class="num">${k.p95_us.toFixed(1)}</td>
        <td class="num">${fmtInt(k.avg_threads)}</td>
        <td class="num">${k.simd_eff_pct.toFixed(0)}%</td>
        <td class="num" title="${esc(occTip)}" style="color:${regCol}">${occ}% · ${esc(reg === "Moderate" ? "Mod" : reg)}</td>
        <td class="num">${bw}</td>
      </tr>`;
    })
    .join("");

  for (const tr of tbody.querySelectorAll("tr[data-k]")) {
    tr.addEventListener("click", () => {
      const kname = tr.dataset.k;
      const kid = tr.dataset.kid || kname;
      const toggledOff = STATE.selectedKernelName === kid;
      STATE.highlightKernel = toggledOff ? "" : kname;
      STATE.selectedKernelName = toggledOff ? null : kid;
      document.getElementById("tl-search").value = STATE.highlightKernel;
      renderKernelTable(p);
      drawTimeline();
    });
  }
  renderKernelDetails(p);
}

/* ============================================================================
 * Nsight Systems Style 7-Track Canvas Timeline
 * ============================================================================ */

const LANES = [
  { id: "ranges", group: "MARKERS", label: "NVTX / Bench", y: 26, h: 34 },
  { id: "cbs", group: "GPU", label: "CmdBuffers", y: 66, h: 42 },
  { id: "encs", group: "GPU", label: "Compute / Blit", y: 114, h: 78 },
  { id: "bubbles", group: "GPU", label: "Idle Bubbles", y: 198, h: 36 },
  { id: "cpu", group: "CPU", label: "Encode & Sync", y: 240, h: 42 },
  { id: "stacks", group: "CPU", label: "Stack Samples", y: 288, h: 38 },
  { id: "vram", group: "HW", label: "VRAM & Util", y: 332, h: 102 },
];
const LABEL_W = 156;
const CANVAS_H = 446;

function drawTimeline() {
  const p = activePayload();
  if (!p) return;
  const canvas = document.getElementById("timeline-canvas");
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0) return;

  canvas.width = Math.floor(rect.width * dpr);
  canvas.height = Math.floor(CANVAS_H * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  const W = rect.width;
  const H = CANVAS_H;
  const plotW = W - LABEL_W - 6;
  const vS = STATE.viewStartMs;
  const vE = STATE.viewEndMs;
  const vSpan = Math.max(1e-6, vE - vS);
  const xOf = (ms) => LABEL_W + ((ms - vS) / vSpan) * plotW;

  document.getElementById("zoom-readout").textContent =
    `[${fmtMs(vS)} .. ${fmtMs(vE)}]  Span: ${fmtMs(vSpan)}`;

  STATE.hitBoxes = [];

  // Flat Apple dark well background
  ctx.fillStyle = "#161618";
  ctx.fillRect(0, 0, W, H);

  // Left row tree header + alternating lane strips
  for (let i = 0; i < LANES.length; i++) {
    const ln = LANES[i];
    ctx.fillStyle = i % 2 === 0 ? "#1b1b1d" : "#171719";
    ctx.fillRect(LABEL_W, ln.y, plotW + 6, ln.h);

    ctx.fillStyle = "#242426";
    ctx.fillRect(0, ln.y, LABEL_W, ln.h);

    ctx.strokeStyle = "rgba(255,255,255,0.06)";
    ctx.beginPath();
    ctx.moveTo(0, ln.y + ln.h + 0.5);
    ctx.lineTo(W, ln.y + ln.h + 0.5);
    ctx.stroke();

    // Subtle Apple Instruments track group accent
    const gCol = ln.group === "GPU" ? "#30d158" : ln.group === "CPU" ? "#64d2ff" : ln.group === "HW" ? "#bf5af2" : "#ff9f0a";
    ctx.fillStyle = gCol;
    ctx.fillRect(0, ln.y + 4, 2.5, ln.h - 8);

    ctx.font = "600 9.5px -apple-system, sans-serif";
    ctx.fillStyle = "#8e8e93";
    ctx.fillText(ln.group, 10, ln.y + 13);

    ctx.font = "500 11.5px -apple-system, sans-serif";
    ctx.fillStyle = "#e5e5ea";
    ctx.fillText(ln.label, 10, ln.y + Math.min(ln.h - 7, 27));
  }

  // Vertical divider between tree panel & timeline plot
  ctx.strokeStyle = "rgba(255,255,255,0.1)";
  ctx.beginPath();
  ctx.moveTo(LABEL_W + 0.5, 0);
  ctx.lineTo(LABEL_W + 0.5, H);
  ctx.stroke();

  // Time Ruler
  ctx.fillStyle = "#2a2a2c";
  ctx.fillRect(0, 0, W, 25);
  ctx.strokeStyle = "rgba(255,255,255,0.1)";
  ctx.beginPath();
  ctx.moveTo(0, 25.5);
  ctx.lineTo(W, 25.5);
  ctx.stroke();

  ctx.font = "600 10px ui-monospace, monospace";
  ctx.fillStyle = "#888";
  ctx.fillText("TRACKS", 10, 16);

  const targetTicks = Math.max(4, Math.floor(plotW / 115));
  const rawStep = vSpan / targetTicks;
  const mag = Math.pow(10, Math.floor(Math.log10(rawStep)));
  const niceStep = [1, 2, 5, 10].find((m) => m * mag >= rawStep) * mag;
  const firstTick = Math.ceil(vS / niceStep) * niceStep;

  ctx.font = "500 10px ui-monospace, monospace";
  for (let t = firstTick; t <= vE; t += niceStep) {
    const x = Math.round(xOf(t)) + 0.5;
    ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
    ctx.beginPath();
    ctx.moveTo(x, 26);
    ctx.lineTo(x, H);
    ctx.stroke();

    ctx.strokeStyle = "#555";
    ctx.beginPath();
    ctx.moveTo(x, 18);
    ctx.lineTo(x, 25);
    ctx.stroke();

    ctx.fillStyle = "#9e9e9e";
    ctx.fillText(fmtMs(t), x + 4, 15);
  }

  const tl = p.timeline;
  const hl = (STATE.highlightKernel || "").toLowerCase();
  const catF = STATE.categoryFilter;

  ctx.save();
  ctx.beginPath();
  ctx.rect(LABEL_W + 1, 26, plotW, H - 26);
  ctx.clip();

  // 1. NVTX / Bench Ranges
  const rLane = LANES[0];
  for (const r of tl.ranges || []) {
    if (r.e < vS || r.s > vE) continue;
    const x1 = xOf(r.s), x2 = xOf(r.e);
    const w = Math.max(2, x2 - x1);
    const col = r.cat === "prefill" ? "#c78d2a" : r.cat === "decode" ? "#5a9a4a" : "#5c859e";
    ctx.fillStyle = col;
    ctx.fillRect(x1, rLane.y + 4, w, rLane.h - 8);
    if (w > 45) {
      ctx.fillStyle = "#111";
      ctx.font = "600 10px ui-monospace, monospace";
      ctx.fillText(r.name.slice(0, Math.floor(w / 6.5)), x1 + 4, rLane.y + 17);
    }
    STATE.hitBoxes.push({ x: x1, y: rLane.y + 4, w, h: rLane.h - 8, kind: "range", data: r });
  }

  // 2. GPU Command Buffers (classic Nsight flat green/olive bars)
  const cbLane = LANES[1];
  for (const cb of tl.cb_bars || []) {
    if (cb.gpu_s === null || cb.gpu_e === null) continue;
    if (cb.gpu_e < vS || cb.gpu_s > vE) continue;
    const x1 = xOf(cb.gpu_s), x2 = xOf(cb.gpu_e);
    const w = Math.max(2, x2 - x1);
    if (cb.commit !== null && cb.commit < cb.gpu_s) {
      const xc = xOf(cb.commit);
      ctx.strokeStyle = "rgba(180, 180, 180, 0.3)";
      ctx.beginPath();
      ctx.moveTo(xc, cbLane.y + cbLane.h / 2);
      ctx.lineTo(x1, cbLane.y + cbLane.h / 2);
      ctx.stroke();
    }
    ctx.fillStyle = cb.mtl4 ? "#bf5af2" : "#248a3d";
    ctx.fillRect(x1, cbLane.y + 6, w, cbLane.h - 12);
    ctx.strokeStyle = cb.mtl4 ? "#da8fff" : "#30d158";
    ctx.strokeRect(x1 + 0.5, cbLane.y + 6.5, Math.max(1, w - 1), cbLane.h - 13);
    if (w > 40) {
      ctx.fillStyle = "#f2f2f2";
      ctx.font = "600 10px ui-monospace, monospace";
      const lbl = `${cb.mtl4 ? "M4 " : ""}${cb.label} (${cb.disp_count}d)`;
      ctx.fillText(lbl.slice(0, Math.floor((w - 6) / 6.2)), x1 + 4, cbLane.y + 24);
    }
    STATE.hitBoxes.push({ x: x1, y: cbLane.y + 6, w, h: cbLane.h - 12, kind: "cb", data: cb });
  }

  // 3. GPU Kernels / Compute & Blit Passes
  const eLane = LANES[2];
  for (const e of tl.enc_bars || []) {
    if (e.e < vS || e.s > vE) continue;
    const x1 = xOf(e.s), x2 = xOf(e.e);
    const w = Math.max(1.5, x2 - x1);
    const matchesHL =
      (!hl && !catF) ||
      (hl && (e.name.toLowerCase().includes(hl) || (e.kernels || []).some((k) => k.toLowerCase().includes(hl)))) ||
      (catF && e.cat === catF);

    ctx.fillStyle = catColor(e.cat, e.color);
    ctx.globalAlpha = matchesHL ? 0.95 : 0.14;
    ctx.fillRect(x1, eLane.y + 7, w, eLane.h - 14);
    if (w > 3) {
      ctx.strokeStyle = matchesHL && (hl || catF) ? "#ffffff" : "rgba(0,0,0,0.45)";
      ctx.strokeRect(x1 + 0.5, eLane.y + 7.5, Math.max(1, w - 1), eLane.h - 15);
    }
    ctx.globalAlpha = 1;

    if (w > 46 && matchesHL) {
      ctx.fillStyle = "#f4f4f4";
      ctx.font = "600 10.5px ui-monospace, monospace";
      ctx.fillText(e.name.slice(0, Math.floor((w - 8) / 6.3)), x1 + 4, eLane.y + 34);
      ctx.fillStyle = "rgba(240,240,240,0.75)";
      ctx.font = "500 9.5px ui-monospace, monospace";
      ctx.fillText(fmtUs(e.dur_us), x1 + 4, eLane.y + 50);
    }
    STATE.hitBoxes.push({ x: x1, y: eLane.y + 7, w: Math.max(3, w), h: eLane.h - 14, kind: "enc", data: e });
  }

  // 4. GPU Idle Bubbles
  const bLane = LANES[3];
  for (const b of tl.bubbles || []) {
    if (b.end_ms < vS || b.start_ms > vE) continue;
    const x1 = xOf(b.start_ms), x2 = xOf(b.end_ms);
    const w = Math.max(2.5, x2 - x1);
    ctx.fillStyle = b.cause === "cpu_starved" ? "#d9382e" : "#d98200";
    ctx.fillRect(x1, bLane.y + 5, w, bLane.h - 10);
    if (w > 44) {
      ctx.fillStyle = "#f5f5f5";
      ctx.font = "600 10px ui-monospace, monospace";
      ctx.fillText(fmtUs(b.dur_us), x1 + 4, bLane.y + 21);
    }
    STATE.hitBoxes.push({ x: x1, y: bLane.y + 5, w, h: bLane.h - 10, kind: "bubble", data: b });
  }

  // 5. CPU Encode & Sync Waits
  const cLane = LANES[4];
  for (const cb of tl.cb_bars || []) {
    if (cb.cpu_s !== null && cb.commit !== null && cb.commit >= vS && cb.cpu_s <= vE) {
      const x1 = xOf(cb.cpu_s), x2 = xOf(cb.commit);
      const w = Math.max(1.5, x2 - x1);
      ctx.fillStyle = "#4d7c8a";
      ctx.fillRect(x1, cLane.y + 5, w, 13);
      STATE.hitBoxes.push({ x: x1, y: cLane.y + 5, w: Math.max(3, w), h: 13, kind: "encode", data: cb });
    }
    if (cb.wait_s !== null && cb.wait_e !== null && cb.wait_e >= vS && cb.wait_s <= vE) {
      const x1 = xOf(cb.wait_s), x2 = xOf(cb.wait_e);
      const w = Math.max(2, x2 - x1);
      ctx.fillStyle = "#c96f2d";
      ctx.fillRect(x1, cLane.y + 22, w, 14);
      STATE.hitBoxes.push({ x: x1, y: cLane.y + 22, w: Math.max(3, w), h: 14, kind: "sync", data: cb });
    }
  }

  // 6. CPU Stack Samples (Python + Native SIGPROF + Mach Wall-Clock Off-CPU)
  const sLane = LANES[5];
  for (const sp of tl.stack_pts || []) {
    if (sp.t < vS || sp.t > vE) continue;
    const x = xOf(sp.t);
    const isNat = sp.kind === "native";
    const isOffCpu = sp.sample_kind === "wall_off_cpu";
    ctx.fillStyle = isOffCpu
      ? "#ff9f0a"
      : sp.in_bubble
        ? (isNat ? "#ff453a" : "#ff6961")
        : (isNat ? "#bf5af2" : "#64d2ff");
    ctx.fillRect(x - 1.5, sLane.y + 6, 3, sLane.h - 12);
    STATE.hitBoxes.push({ x: x - 3, y: sLane.y + 4, w: 6, h: sLane.h - 8, kind: "pystack", data: sp });
  }

  // 7. Live Metal VRAM MB (muted purple area) + HW GPU Util % (Nsight green line)
  const vLane = LANES[6];
  const vram = tl.vram_series || [];
  const telem = tl.telem_series || [];
  const maxVram = Math.max(1, ...vram.map((v) => v.mb));

  // Horizontal 50% grid guide
  ctx.strokeStyle = "rgba(255,255,255,0.05)";
  ctx.beginPath();
  ctx.moveTo(LABEL_W, vLane.y + vLane.h / 2);
  ctx.lineTo(W, vLane.y + vLane.h / 2);
  ctx.stroke();

  if (vram.length > 0) {
    ctx.beginPath();
    let started = false;
    let lastX = LABEL_W;
    for (const pt of vram) {
      if (pt.t < vS - vSpan * 0.1 || pt.t > vE + vSpan * 0.1) continue;
      const x = xOf(pt.t);
      const y = vLane.y + vLane.h - 8 - (pt.mb / maxVram) * (vLane.h - 24);
      if (!started) {
        ctx.moveTo(x, vLane.y + vLane.h - 8);
        ctx.lineTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
      lastX = x;
    }
    if (started) {
      ctx.lineTo(lastX, vLane.y + vLane.h - 8);
      ctx.closePath();
      ctx.fillStyle = "rgba(140, 107, 177, 0.22)";
      ctx.fill();
      ctx.strokeStyle = "#9e7cc4";
      ctx.lineWidth = 1.5;
      ctx.stroke();
      ctx.lineWidth = 1;
    }
  }

  if (telem.length > 0) {
    ctx.beginPath();
    let started = false;
    for (const pt of telem) {
      if (pt.t < vS - vSpan * 0.1 || pt.t > vE + vSpan * 0.1) continue;
      const x = xOf(pt.t);
      const y = vLane.y + vLane.h - 8 - (Math.min(100, pt.dev_util) / 100) * (vLane.h - 24);
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    }
    if (started) {
      ctx.strokeStyle = "#30d158";
      ctx.lineWidth = 1.6;
      ctx.stroke();
      ctx.lineWidth = 1;
    }
  }

  ctx.font = "500 10px SF Mono, ui-monospace, monospace";
  ctx.fillStyle = "#da8fff";
  ctx.fillText(`Peak VRAM: ${maxVram.toFixed(1)} MB`, LABEL_W + 8, vLane.y + 13);
  if (telem.length > 0) {
    ctx.fillStyle = "#30d158";
    ctx.fillText("IOKit HW Util (0-100%)", LABEL_W + 170, vLane.y + 13);
  }

  // Marks
  for (const m of tl.marks || []) {
    if (m.t < vS || m.t > vE) continue;
    const x = xOf(m.t);
    ctx.strokeStyle = m.name.includes("gputrace") ? "#d49b2a" : "rgba(118, 185, 0, 0.7)";
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(x, 26);
    ctx.lineTo(x, H);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Vertical cursor crosshair (classic Nsight hairline)
  if (STATE.hoverX !== null && STATE.hoverX >= LABEL_W) {
    ctx.strokeStyle = "rgba(255, 255, 255, 0.28)";
    ctx.beginPath();
    ctx.moveTo(Math.round(STATE.hoverX) + 0.5, 26);
    ctx.lineTo(Math.round(STATE.hoverX) + 0.5, H);
    ctx.stroke();
  }

  ctx.restore();
}

function hitTest(mx, my) {
  for (let i = STATE.hitBoxes.length - 1; i >= 0; i--) {
    const b = STATE.hitBoxes[i];
    if (mx >= b.x && mx <= b.x + b.w && my >= b.y && my <= b.y + b.h) return b;
  }
  return null;
}

function formatItemSummary(hit) {
  if (!hit) return "";
  const d = hit.data;
  if (hit.kind === "enc") {
    const indTag = d.indirect ? " [INDIRECT]" : "";
    const geom = d.grid ? `\nGrid: [${d.grid.join("×")}]${indTag}  Threadgroup: [${d.tg.join("×")}]  Threads: ${fmtInt(d.threads)}` : "";
    const mb = d.bytes ? `  Bound: ${(d.bytes / (1024 * 1024)).toFixed(2)} MB` : "";
    const cfgParts = [];
    if (d.max_tg) cfgParts.push(`MaxTG: ${d.max_tg}/1024`);
    if (d.tg_mem) cfgParts.push(`TGMem: ${d.tg_mem} B`);
    if (d.args) cfgParts.push(`Args: ${d.args}`);
    if (d.texs) cfgParts.push(`Tex: ${d.texs}`);
    if (d.samplers) cfgParts.push(`Samplers: ${d.samplers}`);
    if (d.fences && d.fences.length) cfgParts.push(`Fences: ${d.fences.length}`);
    const cfg = cfgParts.length ? `\nConfig: ${cfgParts.join("  ·  ")}` : "";
    const pertTag = d.perturbation && d.perturbation !== "none" ? `  Perturbation: ${d.perturbation}` : "";
    const extra = d.n_disp > 1 ? `\nBatched (${d.n_disp}): ${(d.kernels || []).slice(0, 6).join(", ")}` : "";
    return `[${d.cat}] ${d.name}\nGPU Duration: ${fmtUs(d.dur_us)} (${d.exact ? "HW counter exact" : "pass"})${pertTag}  CB #${d.cb_id}${geom}${mb}${cfg}${extra}`;
  }
  if (hit.kind === "cb") {
    const dur = (d.gpu_e - d.gpu_s) * 1000;
    const qLat = d.commit !== null ? (d.gpu_s - d.commit) * 1000 : 0;
    const schedStr = (d.sched !== null && d.sched !== undefined && d.commit !== null)
      ? `  Commit→Sched: ${fmtUs((d.sched - d.commit) * 1000)}  Sched→GPU: ${fmtUs(Math.max(0, (d.gpu_s - d.sched) * 1000))}`
      : "";
    const qd = d.inflight !== null && d.inflight !== undefined ? `  Queue Depth: ${d.inflight}` : "";
    const corr = d.active_range ? `\nCausal Context: ${d.active_range}${d.req_id ? ` (req=${d.req_id})` : ""}${d.corr_id ? ` [corr#${d.corr_id}]` : ""}` : "";
    const errStr = d.error ? `\nGPU ERROR: ${d.error}` : "";
    const ev = d.events && d.events.length ? `  MTLEvents: ${d.events.map((e) => `${e.op}#${e.ev_id}=${e.val}`).join(", ")}` : "";
    const ns = d.native_stack && d.native_stack.length ? `\nNative commit callsite: ${d.native_stack.slice(0, 3).join(" <- ")}` : "";
    return `${d.mtl4 ? "[Metal 4] " : ""}CommandBuffer ${d.label} (PID ${d.pid}, Q#${d.qid})\nGPU: ${fmtUs(dur)}  Encoders: ${d.enc_count}  Dispatches: ${d.disp_count}  Queue Latency: ${fmtUs(qLat)}${schedStr}${qd}${ev}${corr}${errStr}${ns}`;
  }
  if (hit.kind === "bubble") {
    let stackStr = "";
    if (d.py_stacks && d.py_stacks.length) {
      stackStr = `\nPython stack during bubble:\n  > ${d.py_stacks[0].slice(0, 5).join("\n  < ")}`;
    } else if (d.native_stacks && d.native_stacks.length) {
      stackStr = `\nNative CPU stack during bubble (SIGPROF):\n  > ${d.native_stacks[0].slice(0, 5).join("\n  < ")}`;
    } else if (d.native_stack && d.native_stack.length) {
      stackStr = `\nNative commit callsite:\n  > ${d.native_stack.slice(0, 4).join("\n  < ")}`;
    }
    return `GPU IDLE BUBBLE [${d.cause === "cpu_starved" ? "CPU-STARVED" : "DRIVER/QUEUE GAP"}]\nDuration: ${fmtUs(d.dur_us)}  CPU Commit Delay: ${fmtUs(d.cpu_delay_us)}  CB #${d.prev_cb_id} -> #${d.next_cb_id}${stackStr}`;
  }
  if (hit.kind === "pystack") {
    const kindLbl = d.sample_kind === "wall_off_cpu"
      ? `Mach Off-CPU (${d.thread_state || "waiting"})`
      : d.sample_kind === "wall_on_cpu"
        ? "Mach On-CPU"
        : (d.kind === "native" ? "Native SIGPROF" : "Python");
    return `${kindLbl} Stack Sample @ ${fmtMs(d.t)} [${d.in_bubble ? "INSIDE GPU IDLE BUBBLE" : "GPU ACTIVE"}]\n  > ${(d.frames || []).slice(0, 7).join("\n  < ")}`;
  }
  if (hit.kind === "encode") {
    return `CPU Encode ${d.label}  Duration: ${fmtUs((d.commit - d.cpu_s) * 1000)}  Dispatches: ${d.disp_count}`;
  }
  if (hit.kind === "sync") {
    return `CPU Sync Stall (waitUntil${d.wait_kind || "Completed"}) on ${d.label}  Blocked: ${fmtUs((d.wait_e - d.wait_s) * 1000)}`;
  }
  if (hit.kind === "range") {
    return `Range [${d.cat}]: ${d.name}  Duration: ${fmtMs(d.e - d.s)}`;
  }
  return "";
}

function bindControls() {
  const canvas = document.getElementById("timeline-canvas");
  const tooltip = document.getElementById("tl-tooltip");
  const inspector = document.getElementById("inspector-bar");

  for (const btn of document.querySelectorAll(".dock-tab")) {
    btn.addEventListener("click", () => switchDock(btn.dataset.dock));
  }

  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const plotW = rect.width - LABEL_W - 6;
    const frac = Math.min(1, Math.max(0, (mx - LABEL_W) / plotW));
    const span = STATE.viewEndMs - STATE.viewStartMs;
    const cursorT = STATE.viewStartMs + frac * span;
    const zoom = ev.deltaY > 0 ? 1.25 : 0.8;
    const p = activePayload();
    const newSpan = Math.min(p.timeline.span_ms, Math.max(0.005, span * zoom));
    let ns = cursorT - frac * newSpan;
    let ne = ns + newSpan;
    if (ns < 0) { ne -= ns; ns = 0; }
    if (ne > p.timeline.span_ms) { ns = Math.max(0, ns - (ne - p.timeline.span_ms)); ne = p.timeline.span_ms; }
    STATE.viewStartMs = ns;
    STATE.viewEndMs = ne;
    drawTimeline();
  }, { passive: false });

  canvas.addEventListener("mousedown", (ev) => {
    STATE.dragging = true;
    canvas.classList.add("dragging");
    STATE.dragStartX = ev.clientX;
    STATE.dragStartViewS = STATE.viewStartMs;
    STATE.dragStartViewE = STATE.viewEndMs;
  });

  window.addEventListener("mouseup", () => {
    STATE.dragging = false;
    canvas.classList.remove("dragging");
  });

  canvas.addEventListener("mousemove", (ev) => {
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;
    STATE.hoverX = mx;

    if (STATE.dragging) {
      const plotW = rect.width - LABEL_W - 6;
      const dx = ev.clientX - STATE.dragStartX;
      const span = STATE.dragStartViewE - STATE.dragStartViewS;
      const shift = -(dx / plotW) * span;
      const p = activePayload();
      let ns = STATE.dragStartViewS + shift;
      let ne = STATE.dragStartViewE + shift;
      if (ns < 0) { ne -= ns; ns = 0; }
      if (ne > p.timeline.span_ms) { ns -= ne - p.timeline.span_ms; ne = p.timeline.span_ms; }
      STATE.viewStartMs = Math.max(0, ns);
      STATE.viewEndMs = Math.min(p.timeline.span_ms, ne);
      tooltip.classList.add("hidden");
      drawTimeline();
      return;
    }

    drawTimeline();
    const hit = hitTest(mx, my);
    if (hit) {
      tooltip.textContent = formatItemSummary(hit);
      tooltip.classList.remove("hidden");
      const tx = Math.min(rect.width - 360, mx + 14);
      const ty = Math.max(8, my - 10);
      tooltip.style.left = `${Math.max(8, tx)}px`;
      tooltip.style.top = `${ty}px`;
    } else {
      tooltip.classList.add("hidden");
    }
  });

  canvas.addEventListener("mouseleave", () => {
    STATE.hoverX = null;
    tooltip.classList.add("hidden");
    drawTimeline();
  });

  canvas.addEventListener("click", (ev) => {
    const rect = canvas.getBoundingClientRect();
    const hit = hitTest(ev.clientX - rect.left, ev.clientY - rect.top);
    if (hit) {
      inspector.textContent = formatItemSummary(hit);
    }
  });

  document.getElementById("btn-reset-zoom").addEventListener("click", () => {
    resetZoom();
    drawTimeline();
  });

  document.getElementById("btn-zoom-bubble").addEventListener("click", () => {
    const p = activePayload();
    const b = (p.timeline.bubbles || [])[0];
    if (!b) return;
    const pad = Math.max(0.2, (b.end_ms - b.start_ms) * 2.5);
    STATE.viewStartMs = Math.max(0, b.start_ms - pad);
    STATE.viewEndMs = Math.min(p.timeline.span_ms, b.end_ms + pad);
    drawTimeline();
    inspector.textContent = formatItemSummary({ kind: "bubble", data: b });
  });

  document.getElementById("tl-search").addEventListener("input", (ev) => {
    STATE.highlightKernel = ev.target.value.trim();
    drawTimeline();
  });

  document.getElementById("kernel-filter").addEventListener("input", () => {
    renderKernelTable(activePayload());
  });

  document.getElementById("btn-clear-filter").addEventListener("click", () => {
    STATE.highlightKernel = "";
    STATE.categoryFilter = "";
    document.getElementById("kernel-filter").value = "";
    document.getElementById("tl-search").value = "";
    renderCategories(activePayload());
    renderKernelTable(activePayload());
    drawTimeline();
  });

  for (const th of document.querySelectorAll("#kernel-table th[data-sort]")) {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (STATE.sortKey === k) STATE.sortAsc = !STATE.sortAsc;
      else {
        STATE.sortKey = k;
        STATE.sortAsc = k === "name" || k === "category";
      }
      for (const h of document.querySelectorAll("#kernel-table th")) h.classList.remove("active-sort");
      th.classList.add("active-sort");
      renderKernelTable(activePayload());
    });
  }

  window.addEventListener("resize", () => {
    if (STATE.activeView !== "diff") {
      drawTimeline();
      if (STATE.activeDock === "memory3d") drawMem3D();
      if (STATE.activeDock === "llm") drawITLChart(activePayload());
    }
  });

  bindMem3DControls();
  bindITLControls();
}

/* ============================================================================
 * Side-by-Side Diff View
 * ============================================================================ */

function renderDiffView() {
  const d = STATE.data.diff;
  const oa = STATE.data.trace_a.analysis.overview;
  const ob = STATE.data.trace_b.analysis.overview;

  document.getElementById("diff-title").textContent = `HEAD-TO-HEAD COMPARISON: ${d.name_a}  VS  ${d.name_b}`;
  const reg = d.regressions;
  let regHtml = "";
  if (reg && ((reg.regressions && reg.regressions.length) || (reg.improvements && reg.improvements.length))) {
    const stCol = reg.status === "REGRESSION" ? "#ff453a" : reg.status === "IMPROVED" ? "#30d158" : "#8e8e93";
    const items = [
      ...(reg.regressions || []).slice(0, 5).map((r) => `<span class="lose">▲ ${esc(r.metric)}: ${r.baseline} → ${r.candidate} (+${r.delta_pct}%)</span>`),
      ...(reg.improvements || []).slice(0, 5).map((r) => `<span class="win">▼ ${esc(r.metric)}: ${r.baseline} → ${r.candidate} (${r.delta_pct}%)</span>`),
    ];
    regHtml = `<div class="takeaway-item" style="border-left:3px solid ${stCol}"><strong>Regression Check (${esc(reg.status)} · ≥${reg.threshold_pct}% threshold):</strong> ${items.join(" &nbsp;·&nbsp; ")}</div>`;
  }
  document.getElementById("diff-takeaways").innerHTML =
    regHtml + (d.takeaways || []).map((t) => `<div class="takeaway-item">${esc(t)}</div>`).join("");

  const maxSpan = Math.max(0.01, oa.gpu_span_ms, ob.gpu_span_ms);
  const barRow = (name, ov) => {
    const actW = (ov.gpu_active_ms / maxSpan) * 100;
    const cpuW = (ov.cpu_starved_ms / maxSpan) * 100;
    const drvW = (ov.driver_gap_ms / maxSpan) * 100;
    return `
      <div class="diff-bar-row">
        <div style="font-weight:700;font-family:var(--mono)">${esc(name)}</div>
        <div class="diff-bar-track" title="Active: ${fmtMs(ov.gpu_active_ms)} | CPU-Starved: ${fmtMs(ov.cpu_starved_ms)} | Driver: ${fmtMs(ov.driver_gap_ms)}">
          <div style="width:${actW}%;background:#30d158"></div>
          <div style="width:${cpuW}%;background:#ff453a"></div>
          <div style="width:${drvW}%;background:#ff9f0a"></div>
        </div>
        <div style="font-family:var(--mono);font-size:11px;text-align:right">${fmtMs(ov.gpu_span_ms)} (${ov.gpu_util_span_pct.toFixed(0)}% GPU)</div>
      </div>`;
  };
  document.getElementById("diff-util-bars").innerHTML =
    barRow(d.name_a, oa) +
    barRow(d.name_b, ob) +
    `<div class="mono-dim" style="margin-top:3px"><span style="color:#30d158">●</span> GPU Active &nbsp; <span style="color:#ff453a">●</span> CPU-Starved Idle Bubble &nbsp; <span style="color:#ff9f0a">●</span> Driver / Queue Gap</div>`;

  const mt = document.getElementById("diff-metrics-table");
  mt.innerHTML = `
    <thead>
      <tr><th>Metric</th><th class="num">${esc(d.name_a)}</th><th class="num">${esc(d.name_b)}</th><th class="num">Delta (A-B)</th><th class="num">A / B</th></tr>
    </thead>
    <tbody>
      ${d.metrics
        .map((m) => {
          const r = m.ratio_a_over_b !== null ? m.ratio_a_over_b.toFixed(2) + "x" : "—";
          let clsA = "", clsB = "";
          if (m.better === "lower" && m.a !== m.b) {
            clsA = m.a < m.b ? "win" : "lose";
            clsB = m.b < m.a ? "win" : "lose";
          } else if (m.better === "higher" && m.a !== m.b) {
            clsA = m.a > m.b ? "win" : "lose";
            clsB = m.b > m.a ? "win" : "lose";
          }
          return `
          <tr>
            <td>${esc(m.metric)}</td>
            <td class="num ${clsA}">${m.a.toFixed(2)}</td>
            <td class="num ${clsB}">${m.b.toFixed(2)}</td>
            <td class="num">${m.delta >= 0 ? "+" : ""}${m.delta.toFixed(2)}</td>
            <td class="num">${r}</td>
          </tr>`;
        })
        .join("")}
    </tbody>`;

  const maxCat = Math.max(0.01, ...d.categories.map((c) => Math.max(c.a_ms, c.b_ms)));
  document.getElementById("diff-cat-chart").innerHTML = d.categories
    .slice(0, 8)
    .map((c) => {
      const col = catColor(c.category, c.color);
      return `
    <div class="diff-cat-row">
      <div><span class="swatch" style="background:${col}"></span> ${esc(c.category)}</div>
      <div style="display:flex;flex-direction:column;gap:2px">
        <div style="height:7px;width:${Math.max(1, (c.a_ms / maxCat) * 100)}%;background:${col}" title="A: ${c.a_ms.toFixed(2)} ms"></div>
        <div style="height:7px;width:${Math.max(1, (c.b_ms / maxCat) * 100)}%;background:${col};opacity:0.42" title="B: ${c.b_ms.toFixed(2)} ms"></div>
      </div>
      <div style="font-family:var(--mono);text-align:right">${c.a_ms.toFixed(2)} / ${c.b_ms.toFixed(2)} ms</div>
    </div>`;
    })
    .join("");

  document.getElementById("diff-cat-table").innerHTML = `
    <thead>
      <tr><th>Category</th><th class="num">A (ms)</th><th class="num">B (ms)</th><th class="num">Delta (ms)</th><th class="num">A Calls</th><th class="num">B Calls</th></tr>
    </thead>
    <tbody>
      ${d.categories
        .map((c) => {
          const col = catColor(c.category, c.color);
          return `
        <tr>
          <td><span class="cat-tag"><span class="swatch" style="background:${col}"></span>${esc(c.category)}</span></td>
          <td class="num">${c.a_ms.toFixed(3)}</td>
          <td class="num">${c.b_ms.toFixed(3)}</td>
          <td class="num">${c.delta_ms >= 0 ? "+" : ""}${c.delta_ms.toFixed(3)}</td>
          <td class="num">${fmtInt(c.a_calls)}</td>
          <td class="num">${fmtInt(c.b_calls)}</td>
        </tr>`;
        })
        .join("")}
    </tbody>`;
  const kt = document.getElementById("diff-kernel-table");
  if (kt && d.kernel_diffs) {
    kt.innerHTML = `
      <thead>
        <tr>
          <th>Kernel</th>
          <th>Category</th>
          <th class="num">A Total (ms)</th>
          <th class="num">B Total (ms)</th>
          <th class="num">Delta (ms)</th>
          <th class="num">A Avg (µs)</th>
          <th class="num">B Avg (µs)</th>
          <th class="num">Speedup (A/B)</th>
        </tr>
      </thead>
      <tbody>
        ${d.kernel_diffs
          .map((k) => {
            const cls = k.delta_ms > 0.01 ? "lose" : k.delta_ms < -0.01 ? "win" : "";
            const sp = k.speedup_b_over_a !== null ? `${k.speedup_b_over_a.toFixed(2)}x` : "—";
            return `
            <tr>
              <td style="font-family:var(--mono)">${esc(k.name)}</td>
              <td>${esc(k.category)}</td>
              <td class="num">${k.a_ms.toFixed(3)}</td>
              <td class="num">${k.b_ms.toFixed(3)}</td>
              <td class="num ${cls}">${k.delta_ms >= 0 ? "+" : ""}${k.delta_ms.toFixed(3)}</td>
              <td class="num">${k.a_avg_us.toFixed(1)}</td>
              <td class="num">${k.b_avg_us.toFixed(1)}</td>
              <td class="num">${sp}</td>
            </tr>`;
          })
          .join("")}
      </tbody>`;
  }
}

/* ============================================================================
 * 3D GPU Memory & Acceleration Structure Explorer (Nsight Graphics Style)
 * ============================================================================ */

const MEM3D_COLORS = {
  "Accel Structure": { top: "#ffd60a", front: "#d1ae00", side: "#9e8300", edge: "#ffe666" },
  "MTLHeap Arena": { top: "#30d158", front: "#24a845", side: "#197a32", edge: "#6ae68a" },
  "Weights / Large": { top: "#64d2ff", front: "#3aa8d6", side: "#247ca1", edge: "#9ce3ff" },
  "KV / Medium": { top: "#bf5af2", front: "#963ec4", side: "#6e2991", edge: "#da8fff" },
  "Scratch / Transient": { top: "#ff453a", front: "#cc3229", side: "#99211a", edge: "#ff7a73" },
  "Small / Fragmented": { top: "#8e8e93", front: "#6c6c70", side: "#4c4c50", edge: "#b5b5ba" },
};

const MEM3D = {
  yaw: -0.68,
  pitch: 0.48,
  zoom: 1.0,
  panX: 0,
  panY: 0,
  layout: "gpu_addr",
  wireframe: false,
  hiddenCats: new Set(),
  selectedId: null,
  hoverId: null,
  dragging: false,
  panning: false,
  lastX: 0,
  lastY: 0,
  hitPolys: [],
};

function project3D(x, y, z, cx, cy, scale) {
  const cyaw = Math.cos(MEM3D.yaw), syaw = Math.sin(MEM3D.yaw);
  const cp = Math.cos(MEM3D.pitch), sp = Math.sin(MEM3D.pitch);

  // Rotate around Y (yaw)
  const rx = x * cyaw - z * syaw;
  const rz1 = x * syaw + z * cyaw;
  // Rotate around X (pitch)
  const ry = y * cp - rz1 * sp;
  const rz = y * sp + rz1 * cp;

  const camDist = 3.4;
  const persp = camDist / Math.max(0.4, camDist - rz * 0.45);
  return {
    sx: cx + MEM3D.panX + rx * scale * persp,
    sy: cy + MEM3D.panY - ry * scale * persp,
    depth: rz,
  };
}

function pointInPoly(px, py, pts) {
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const xi = pts[i].sx, yi = pts[i].sy;
    const xj = pts[j].sx, yj = pts[j].sy;
    const intersect = (yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi + 1e-9) + xi;
    if (intersect) inside = !inside;
  }
  return inside;
}

function renderMem3DLegend(p) {
  if (!p) return;
  const blocks = p.timeline.memory_blocks || [];
  const counts = {};
  const mbs = {};
  for (const b of blocks) {
    counts[b.cat] = (counts[b.cat] || 0) + 1;
    mbs[b.cat] = (mbs[b.cat] || 0) + b.mb;
  }
  const el = document.getElementById("mem3d-legend");
  el.innerHTML = Object.keys(MEM3D_COLORS)
    .map((cat) => {
      const col = MEM3D_COLORS[cat].top;
      const cnt = counts[cat] || 0;
      const mb = (mbs[cat] || 0).toFixed(1);
      const dim = MEM3D.hiddenCats.has(cat) ? "dimmed" : "";
      return `<button class="mem3d-chip ${dim}" data-mcat="${esc(cat)}"><span class="swatch" style="background:${col}"></span>${esc(cat)} (${cnt} · ${mb} MB)</button>`;
    })
    .join("");

  for (const btn of el.querySelectorAll(".mem3d-chip")) {
    btn.addEventListener("click", () => {
      const c = btn.dataset.mcat;
      if (MEM3D.hiddenCats.has(c)) MEM3D.hiddenCats.delete(c);
      else MEM3D.hiddenCats.add(c);
      renderMem3DLegend(p);
      drawMem3D();
    });
  }
}

function drawMem3D() {
  const p = activePayload();
  if (!p) return;
  const canvas = document.getElementById("mem3d-canvas");
  if (!canvas) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0) return;

  const dpr = window.devicePixelRatio || 1;
  const W = rect.width;
  const H = 480;
  canvas.width = Math.floor(W * dpr);
  canvas.height = Math.floor(H * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  ctx.fillStyle = "#131313";
  ctx.fillRect(0, 0, W, H);

  const allBlocks = p.timeline.memory_blocks || [];
  const blocks = allBlocks.filter((b) => !MEM3D.hiddenCats.has(b.cat));
  const spanMs = Math.max(0.01, p.timeline.span_ms || 1);
  const accelCount = allBlocks.filter((b) => b.cat === "Accel Structure").length;
  const heapCount = allBlocks.filter((b) => b.cat === "MTLHeap Arena").length;
  const freedCount = allBlocks.filter((b) => b.freed).length;

  document.getElementById("mem3d-stats").textContent =
    `${blocks.length}/${allBlocks.length} blocks · ${heapCount} heaps · ${accelCount} accel structs · ${freedCount} freed`;

  const cx = W * 0.5;
  const cy = H * 0.57;
  const scale = Math.min(W, H) * 0.36 * MEM3D.zoom;

  // Ground grid plane (y = 0, x in [-1, 1], z in [-1, 1])
  ctx.strokeStyle = "#252525";
  ctx.lineWidth = 1;
  for (let i = -5; i <= 5; i++) {
    const t = i / 5;
    const a1 = project3D(t, 0, -1, cx, cy, scale);
    const a2 = project3D(t, 0, 1, cx, cy, scale);
    ctx.beginPath();
    ctx.moveTo(a1.sx, a1.sy);
    ctx.lineTo(a2.sx, a2.sy);
    ctx.stroke();

    const b1 = project3D(-1, 0, t, cx, cy, scale);
    const b2 = project3D(1, 0, t, cx, cy, scale);
    ctx.beginPath();
    ctx.moveTo(b1.sx, b1.sy);
    ctx.lineTo(b2.sx, b2.sy);
    ctx.stroke();
  }

  // Axes
  const o = project3D(-1, 0, -1, cx, cy, scale);
  const ax = project3D(1.12, 0, -1, cx, cy, scale);
  const ay = project3D(-1, 1.05, -1, cx, cy, scale);
  const az = project3D(-1, 0, 1.12, cx, cy, scale);

  const drawAxis = (end, col, lbl) => {
    ctx.strokeStyle = col;
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.moveTo(o.sx, o.sy);
    ctx.lineTo(end.sx, end.sy);
    ctx.stroke();
    ctx.font = "600 10.5px ui-monospace, monospace";
    ctx.fillStyle = col;
    ctx.fillText(lbl, end.sx + 4, end.sy + 3);
  };
  const xLabel =
    MEM3D.layout === "gpu_addr"
      ? "X: GPU VA Space"
      : MEM3D.layout === "category"
      ? "X: Memory Class"
      : "X: Alloc Order";
  drawAxis(ax, "#aeaeb2", xLabel);
  drawAxis(ay, "#30d158", "Y: Size (log MB)");
  drawAxis(az, "#bf5af2", `Z: Lifetime (0..${fmtMs(spanMs)})`);
  ctx.lineWidth = 1;

  if (!blocks.length) {
    ctx.font = "600 12px ui-monospace, monospace";
    ctx.fillStyle = "#777";
    ctx.fillText("No Metal memory allocations captured in this trace.", cx - 180, cy - 20);
    MEM3D.hitPolys = [];
    return;
  }

  // Order blocks along X-axis
  const ordered = [...blocks];
  const catOrder = Object.keys(MEM3D_COLORS);
  if (MEM3D.layout === "gpu_addr") {
    ordered.sort((a, b) => (a.gpu_addr || a.id) - (b.gpu_addr || b.id));
  } else if (MEM3D.layout === "category") {
    ordered.sort((a, b) => catOrder.indexOf(a.cat) - catOrder.indexOf(b.cat) || b.bytes - a.bytes);
  } else {
    ordered.sort((a, b) => a.start_ms - b.start_ms || a.id - b.id);
  }

  const maxLogSize = Math.max(1, ...ordered.map((b) => Math.log10(Math.max(1024, b.bytes)) - 3));
  const n = ordered.length;
  const slotW = Math.min(0.14, 1.85 / Math.max(1, n));
  const halfW = Math.max(0.006, slotW * 0.42);

  // Build 3D prism geometry for each memory block & sort back-to-front
  const prisms = [];
  for (let i = 0; i < n; i++) {
    const b = ordered[i];
    const xCenter = n === 1 ? 0 : -0.92 + (i / (n - 1)) * 1.84;
    const h = Math.max(0.04, ((Math.log10(Math.max(1024, b.bytes)) - 3) / maxLogSize) * 0.92);
    const z0 = -0.95 + (b.start_ms / spanMs) * 1.9;
    const z1 = Math.max(z0 + 0.035, -0.95 + (b.end_ms / spanMs) * 1.9);

    const x0 = xCenter - halfW;
    const x1 = xCenter + halfW;
    const centerP = project3D(xCenter, h * 0.5, (z0 + z1) * 0.5, cx, cy, scale);
    prisms.push({ b, x0, x1, y0: 0, y1: h, z0, z1, depth: centerP.depth });
  }
  prisms.sort((a, b) => a.depth - b.depth);

  MEM3D.hitPolys = [];

  for (const pr of prisms) {
    const { b, x0, x1, y0, y1, z0, z1 } = pr;
    const pal = MEM3D_COLORS[b.cat] || MEM3D_COLORS["Small / Fragmented"];
    const isSel = b.id === MEM3D.selectedId || b.id === MEM3D.hoverId;

    // 8 corners
    const p000 = project3D(x0, y0, z0, cx, cy, scale);
    const p100 = project3D(x1, y0, z0, cx, cy, scale);
    const p101 = project3D(x1, y0, z1, cx, cy, scale);
    const p001 = project3D(x0, y0, z1, cx, cy, scale);
    const p010 = project3D(x0, y1, z0, cx, cy, scale);
    const p110 = project3D(x1, y1, z0, cx, cy, scale);
    const p111 = project3D(x1, y1, z1, cx, cy, scale);
    const p011 = project3D(x0, y1, z1, cx, cy, scale);

    // Choose visible side & front faces based on camera yaw
    const sy = Math.sin(MEM3D.yaw);
    const cyw = Math.cos(MEM3D.yaw);
    const sideFace = sy >= 0 ? [p000, p001, p011, p010] : [p100, p101, p111, p110];
    const frontFace = cyw >= 0 ? [p001, p101, p111, p011] : [p000, p100, p110, p010];
    const topFace = [p010, p110, p111, p011];

    const drawFace = (pts, fill) => {
      ctx.beginPath();
      ctx.moveTo(pts[0].sx, pts[0].sy);
      for (let k = 1; k < pts.length; k++) ctx.lineTo(pts[k].sx, pts[k].sy);
      ctx.closePath();
      if (!MEM3D.wireframe) {
        ctx.fillStyle = fill;
        ctx.fill();
      } else {
        ctx.fillStyle = fill;
        ctx.globalAlpha = 0.14;
        ctx.fill();
        ctx.globalAlpha = 1;
      }
      ctx.strokeStyle = isSel ? "#ffffff" : MEM3D.wireframe ? pal.edge : "rgba(0,0,0,0.5)";
      ctx.lineWidth = isSel ? 1.6 : 0.8;
      ctx.stroke();
    };

    drawFace(sideFace, pal.side);
    drawFace(frontFace, pal.front);
    drawFace(topFace, pal.top);

    MEM3D.hitPolys.push({ b, faces: [topFace, frontFace, sideFace] });
  }
  ctx.lineWidth = 1;
}

function formatMemBlock(b) {
  const status = b.freed ? `FREED @ ${fmtMs(b.end_ms)} (life ${fmtMs(b.lifetime_ms)})` : `LIVE (retained through trace end)`;
  const tag = b.preexisting ? " · resident before capture" : "";
  const lbl = b.label ? ` "${b.label}"` : "";
  return `[${b.cat}] Buffer #${b.id}${lbl}  (${b.kind} · ${b.mode}${tag})\nGPU Virtual Address: ${b.gpu_addr_hex}  Size: ${b.mb.toFixed(3)} MB (${fmtInt(b.bytes)} B)\nAllocated @ ${fmtMs(b.start_ms)}  Status: ${status}`;
}

function bindMem3DControls() {
  const canvas = document.getElementById("mem3d-canvas");
  const tooltip = document.getElementById("mem3d-tooltip");
  const inspector = document.getElementById("mem3d-inspector");
  if (!canvas) return;

  document.getElementById("mem3d-layout").addEventListener("change", (ev) => {
    MEM3D.layout = ev.target.value;
    drawMem3D();
  });

  for (const btn of document.querySelectorAll("[data-cam]")) {
    btn.addEventListener("click", () => {
      const m = btn.dataset.cam;
      MEM3D.panX = 0;
      MEM3D.panY = 0;
      MEM3D.zoom = 1.0;
      if (m === "iso") { MEM3D.yaw = -0.68; MEM3D.pitch = 0.48; }
      else if (m === "top") { MEM3D.yaw = 0.0; MEM3D.pitch = 1.45; }
      else if (m === "front") { MEM3D.yaw = 0.0; MEM3D.pitch = 0.08; }
      drawMem3D();
    });
  }

  const wireBtn = document.getElementById("btn-mem3d-wire");
  wireBtn.addEventListener("click", () => {
    MEM3D.wireframe = !MEM3D.wireframe;
    wireBtn.classList.toggle("active-toggle", MEM3D.wireframe);
    drawMem3D();
  });

  canvas.addEventListener("wheel", (ev) => {
    ev.preventDefault();
    MEM3D.zoom = Math.max(0.35, Math.min(4.0, MEM3D.zoom * (ev.deltaY > 0 ? 0.9 : 1.1)));
    drawMem3D();
  }, { passive: false });

  canvas.addEventListener("contextmenu", (ev) => ev.preventDefault());

  canvas.addEventListener("mousedown", (ev) => {
    MEM3D.dragging = true;
    MEM3D.panning = ev.shiftKey || ev.button === 2;
    MEM3D.lastX = ev.clientX;
    MEM3D.lastY = ev.clientY;
  });

  window.addEventListener("mouseup", () => {
    MEM3D.dragging = false;
    MEM3D.panning = false;
  });

  const hit3D = (mx, my) => {
    for (let i = MEM3D.hitPolys.length - 1; i >= 0; i--) {
      const hp = MEM3D.hitPolys[i];
      for (const face of hp.faces) {
        if (pointInPoly(mx, my, face)) return hp.b;
      }
    }
    return null;
  };

  canvas.addEventListener("mousemove", (ev) => {
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const my = ev.clientY - rect.top;

    if (MEM3D.dragging) {
      const dx = ev.clientX - MEM3D.lastX;
      const dy = ev.clientY - MEM3D.lastY;
      MEM3D.lastX = ev.clientX;
      MEM3D.lastY = ev.clientY;
      if (MEM3D.panning) {
        MEM3D.panX += dx;
        MEM3D.panY += dy;
      } else {
        MEM3D.yaw += dx * 0.009;
        MEM3D.pitch = Math.max(0.04, Math.min(1.52, MEM3D.pitch + dy * 0.008));
      }
      tooltip.classList.add("hidden");
      drawMem3D();
      return;
    }

    const hit = hit3D(mx, my);
    const nextHover = hit ? hit.id : null;
    if (nextHover !== MEM3D.hoverId) {
      MEM3D.hoverId = nextHover;
      drawMem3D();
    }
    if (hit) {
      tooltip.textContent = formatMemBlock(hit);
      tooltip.classList.remove("hidden");
      tooltip.style.left = `${Math.max(8, Math.min(rect.width - 360, mx + 14))}px`;
      tooltip.style.top = `${Math.max(8, my - 10)}px`;
    } else {
      tooltip.classList.add("hidden");
    }
  });

  canvas.addEventListener("mouseleave", () => {
    MEM3D.hoverId = null;
    tooltip.classList.add("hidden");
    drawMem3D();
  });

  canvas.addEventListener("click", (ev) => {
    const rect = canvas.getBoundingClientRect();
    const hit = hit3D(ev.clientX - rect.left, ev.clientY - rect.top);
    if (hit) {
      MEM3D.selectedId = hit.id;
      inspector.textContent = formatMemBlock(hit);
      drawMem3D();
    }
  });
}

/* ============================================================================
 * LLM Inference Tab: ITL Waterfall, Roofline Bandwidth Ceiling & Layer Folding
 * ============================================================================ */

let ITL_BARS = [];

function renderLLMView(p) {
  if (!p || !p.analysis || !p.analysis.llm) return;
  const llm = p.analysis.llm;
  const rf = llm.roofline || {};
  const lf = llm.layer_folding || {};
  const moe = llm.moe || {};

  const bwEff = rf.bw_efficiency_pct;
  const bwVal = rf.weighted_avg_bw_gbs !== null && rf.weighted_avg_bw_gbs !== undefined
    ? `${rf.weighted_avg_bw_gbs.toFixed(1)} GB/s`
    : "Enable --per-dispatch";
  const bwSub = bwEff !== null && bwEff !== undefined
    ? `${bwEff.toFixed(1)}% of ${rf.peak_bw_gbs.toFixed(0)} GB/s ${llm.chip.chip} peak (max ${rf.peak_measured_bw_gbs.toFixed(1)} GB/s)`
    : `${llm.chip.chip} theoretical peak: ${rf.peak_bw_gbs.toFixed(0)} GB/s · ${rf.peak_fp16_tflops} TFLOPS`;

  const stepVal = llm.step_count > 0 ? `${llm.itl_p50_ms.toFixed(2)} ms` : "—";
  const stepSub = llm.step_count > 0
    ? `Avg ${llm.itl_avg_ms.toFixed(2)} ms · P95 ${llm.itl_p95_ms.toFixed(2)} ms · ${llm.effective_toks_per_sec.toFixed(1)} steps/s (${llm.outlier_steps} spikes)`
    : "No decode steps segmented";

  const layerVal = lf.detected ? `${lf.avg_layer_gpu_ms.toFixed(3)} ms/layer` : "—";
  const layerSub = lf.detected
    ? `~${lf.estimated_layers_per_step} layers/step · ~${lf.dispatches_per_layer} dispatches/layer (${lf.norm_count} norms)`
    : "No repeating norm anchor stride detected";

  const ceilingVal = rf.theo_dense_toks_per_sec && rf.resident_vram_gb >= 0.5
    ? `${rf.theo_dense_toks_per_sec.toFixed(1)} tok/s`
    : `${rf.peak_bw_gbs.toFixed(0)} GB/s`;
  const ceilingSub = rf.theo_dense_ms_per_tok && rf.resident_vram_gb >= 0.5
    ? `Dense ref: ${rf.resident_vram_gb.toFixed(2)} GB VRAM ÷ ${rf.peak_bw_gbs.toFixed(0)} GB/s = ${rf.theo_dense_ms_per_tok.toFixed(1)} ms/tok`
    : `Unified memory ceiling (${llm.chip.chip})`;

  const cards = [
    { title: "Median Step Latency (P50 ITL)", val: stepVal, sub: stepSub, gauge: null },
    { title: "Bound-Buffer BW Proxy (Est.)", val: bwVal, sub: bwSub, gauge: bwEff },
    { title: "Hardware Bandwidth Ceiling", val: ceilingVal, sub: ceilingSub, gauge: null },
    { title: "Transformer Layer Folding", val: layerVal, sub: layerSub, gauge: null },
  ];

  document.getElementById("llm-cards").innerHTML = cards
    .map(
      (c) => `
    <div class="llm-card">
      <div class="llm-card-title">${esc(c.title)}</div>
      <div class="llm-card-val">${esc(c.val)}</div>
      <div class="llm-card-sub">${esc(c.sub)}</div>
      ${
        c.gauge !== null && c.gauge !== undefined
          ? `<div class="bw-gauge"><div class="bw-gauge-fill" style="width:${Math.min(100, c.gauge)}%;background:${
              c.gauge >= 55 ? "#30d158" : c.gauge >= 30 ? "#ff9f0a" : "#ff453a"
            }"></div></div>`
          : ""
      }
    </div>`
    )
    .join("");

  // Detail boxes: Prefill vs Decode, MoE & Spec-Decode, Kernel Roofline Breakdown
  const boxes = [];
  if (llm.prefill || llm.decode) {
    const pf = llm.prefill;
    const dc = llm.decode;
    boxes.push(`
      <div class="llm-box">
        <h3>Prefill vs Decode Phases</h3>
        ${pf ? `<div class="kv-row"><span>Prefill Wall / GPU</span><span class="kv-val">${pf.wall_ms.toFixed(1)} ms / ${pf.gpu_active_ms.toFixed(1)} ms (${pf.gpu_util_pct.toFixed(0)}%)</span></div>` : ""}
        ${pf ? `<div class="kv-row"><span>Prefill Dispatches</span><span class="kv-val">${fmtInt(pf.dispatch_count)} (${pf.cb_count} CBs)</span></div>` : ""}
        ${dc ? `<div class="kv-row"><span>Decode Wall / GPU</span><span class="kv-val">${dc.wall_ms.toFixed(1)} ms / ${dc.gpu_active_ms.toFixed(1)} ms (${dc.gpu_util_pct.toFixed(0)}%)</span></div>` : ""}
        ${dc ? `<div class="kv-row"><span>Decode Dispatches</span><span class="kv-val">${fmtInt(dc.dispatch_count)} (${dc.cb_count} CBs)</span></div>` : ""}
      </div>`);
  }

  const bb = rf.bound_breakdown || {};
  boxes.push(`
    <div class="llm-box">
      <h3>Kernel Bottleneck Classification</h3>
      ${Object.entries(bb)
        .sort((a, b) => b[1] - a[1])
        .map(([k, v]) => `<div class="kv-row"><span>${esc(k)}</span><span class="kv-val">${v} unique kernels</span></div>`)
        .join("")}
    </div>`);

  boxes.push(`
    <div class="llm-box">
      <h3>MoE &amp; Speculative Decoding</h3>
      <div class="kv-row"><span>MoE / Expert Kernels</span><span class="kv-val">${moe.detected ? `${moe.gpu_ms.toFixed(2)} ms (${moe.pct_gpu.toFixed(1)}% GPU, ${moe.calls} calls)` : "None detected"}</span></div>
      <div class="kv-row"><span>Jitter Ratio (P99 / P50)</span><span class="kv-val">${llm.jitter_ratio_p99_p50.toFixed(2)}x (${llm.outlier_steps} spikes &gt; 2×P50)</span></div>
      <div class="kv-row"><span>Step Segmentation</span><span class="kv-val">${esc(llm.step_source)} (${llm.step_count} steps)</span></div>
      <div class="kv-row"><span>Streamed Tokens Observed</span><span class="kv-val">${llm.spec_decode.tokens_observed || "n/a (use msight bench)"}</span></div>
    </div>`);

  const deps = p.analysis.dependencies;
  const sched = p.analysis.scheduling;
  if (deps) {
    boxes.push(`
      <div class="llm-box">
        <h3>CPU/GPU Dependencies &amp; Scheduling ${provBadge("measured")}</h3>
        <div class="kv-row"><span>Primary Bottleneck</span><span class="kv-val">${esc(deps.bottleneck_class)}</span></div>
        <div class="kv-row"><span>In-Flight Queue Depth (avg / max)</span><span class="kv-val">${deps.avg_queue_depth.toFixed(2)} / ${deps.max_queue_depth} CBs (${deps.empty_queue_commits_pct.toFixed(0)}% empty)</span></div>
        ${deps.commit_to_sched_avg_us != null ? `<div class="kv-row"><span>Commit→Sched / Sched→GPU</span><span class="kv-val">${deps.commit_to_sched_avg_us} µs / ${deps.sched_to_gpu_avg_us ?? "—"} µs</span></div>` : ""}
        <div class="kv-row"><span>Host Sync Waits</span><span class="kv-val">${deps.sync_wait_count} waits (${deps.sync_wait_total_ms.toFixed(2)} ms)</span></div>
        <div class="kv-row"><span>MTLEvent / SharedEv / MTLFence</span><span class="kv-val">${deps.event_signals}s/${deps.event_waits}w · ${deps.shared_event_ops || 0} cpu · ${deps.fence_updates}u/${deps.fence_waits}w</span></div>
        ${sched ? `<div class="kv-row"><span>CB Fragmentation / Correlated CBs</span><span class="kv-val">${sched.cb_fragmentation_pct}% small CBs · ${sched.correlated_cb_count} corr CBs</span></div>` : ""}
      </div>`);
  }

  // Structured LLM Inference Panels (KV Cache, Quantization, Speculative Decoding, MoE Routing)
  const kv = llm.kv_cache;
  if (kv && kv.detected) {
    boxes.push(`
      <div class="llm-box">
        <h3>KV Cache Diagnostics ${provBadge(kv.provenance)}</h3>
        ${kv.peak_utilization_pct != null ? `<div class="kv-row"><span>Peak Block Utilization</span><span class="kv-val">${kv.peak_utilization_pct}% (${kv.peak_used_mb} / ${kv.reserved_mb} MB)</span></div>` : ""}
        <div class="kv-row"><span>Labeled Metal KV Buffers</span><span class="kv-val">${kv.labeled_metal_buffers} buffers (${kv.labeled_metal_alloc_mb} MB · ${kv.labeled_metal_churn_frees} frees)</span></div>
      </div>`);
  }
  const sd = llm.speculative_decoding;
  if (sd && sd.detected) {
    boxes.push(`
      <div class="llm-box">
        <h3>Speculative Decoding ${provBadge(sd.provenance)}</h3>
        <div class="kv-row"><span>Acceptance Rate</span><span class="kv-val">${sd.acceptance_rate_pct}% (${sd.accepted_tokens}/${sd.draft_tokens} tokens, mean len ${sd.mean_acceptance_length})</span></div>
        <div class="kv-row"><span>Draft vs Verify Time</span><span class="kv-val">${sd.draft_total_ms} ms / ${sd.verify_total_ms} ms (${sd.draft_overhead_pct}% draft)</span></div>
        <div class="kv-row"><span>Est. Speedup vs Target-Only</span><span class="kv-val">${sd.estimated_speedup_vs_target_only != null ? `${sd.estimated_speedup_vs_target_only}x` : "—"}</span></div>
      </div>`);
  }
  const mr = llm.moe_routing;
  if (mr && mr.detected) {
    boxes.push(`
      <div class="llm-box">
        <h3>MoE Expert Routing ${provBadge(mr.provenance)}</h3>
        <div class="kv-row"><span>Active Experts / Routed Tokens</span><span class="kv-val">${mr.active_experts} experts · ${fmtInt(mr.total_routed_tokens)} tokens</span></div>
        <div class="kv-row"><span>Load Imbalance (Max/Mean · Gini)</span><span class="kv-val">${mr.max_to_mean_imbalance}x · Gini ${mr.gini_imbalance}</span></div>
        <div class="kv-row"><span>Per-Expert GPU Latency ${provBadge(mr.per_expert_gpu_latency_provenance)}</span><span class="kv-val">${mr.per_expert_gpu_latency_provenance === "unsupported" ? "Fused kernel (unsupported)" : "Attributed"}</span></div>
      </div>`);
  }
  const qrows = llm.quantization || [];
  if (qrows.length) {
    boxes.push(`
      <div class="llm-box">
        <h3>Quantization &amp; Shape Roofline ${provBadge("software_derived")}</h3>
        ${qrows.map((q) => `<div class="kv-row"><span>${esc(q.quant_format)} (${q.bits_per_weight}b · ${q.ops} ops)</span><span class="kv-val">${q.total_gpu_ms} ms · ${q.effective_logical_bw_gbs} GB/s log · ${q.effective_tflops} TFLOPS</span></div>`).join("")}
      </div>`);
  }

  const sys = p.analysis.system;
  if (sys && (sys.thermal_state_peak || sys.cpu_util_avg_pct !== null)) {
    boxes.push(`
      <div class="llm-box">
        <h3>System Thermal, VM Pressure &amp; Process CPU ${provBadge("measured")}</h3>
        <div class="kv-row"><span>Thermal / VM Pressure</span><span class="kv-val">${esc(sys.thermal_state_peak || "—")} / ${esc(sys.vm_pressure_peak || "—")}</span></div>
        <div class="kv-row"><span>Process CPU (avg / peak)</span><span class="kv-val">${sys.cpu_util_avg_pct !== null ? `${sys.cpu_util_avg_pct}% / ${sys.cpu_util_peak_pct}%` : "—"}</span></div>
        <div class="kv-row"><span>Context Switches / Threads</span><span class="kv-val">${sys.csw_per_sec_avg !== null ? `${fmtInt(sys.csw_per_sec_avg)}/s` : "—"} · ${sys.thread_count_peak || "—"} th</span></div>
        <div class="kv-row"><span>Phys Footprint / Wired Peak</span><span class="kv-val">${sys.phys_footprint_peak_mb !== null ? `${sys.phys_footprint_peak_mb} MB` : "—"} / ${sys.wired_peak_mb !== null ? `${sys.wired_peak_mb} MB` : "—"}</span></div>
        <div class="kv-row"><span>Page Faults / Pageins / GPU Recov</span><span class="kv-val">${fmtInt(sys.page_faults_delta)} / ${fmtInt(sys.pageins_delta)} / ${sys.gpu_recovery_count}</span></div>
      </div>`);
  }

  const mem = p.analysis.memory_summary;
  if (mem) {
    boxes.push(`
      <div class="llm-box">
        <h3>Memory Hierarchy &amp; Fragmentation ${provBadge("measured")}</h3>
        <div class="kv-row"><span>Allocated / Freed / Net Live</span><span class="kv-val">${mem.allocated_total_mb} / ${mem.freed_total_mb} / ${mem.net_live_mb} MB</span></div>
        <div class="kv-row"><span>Peak Resident Metal VRAM</span><span class="kv-val">${mem.peak_resident_metal_mb} MB</span></div>
        <div class="kv-row"><span>MTLHeap Arenas / Sub-allocs</span><span class="kv-val">${mem.heap_count} (${mem.heap_arena_mb} MB) · ${mem.heap_suballoc_count} (${mem.heap_suballoc_mb} MB)</span></div>
        <div class="kv-row"><span>Small-Alloc Fragmentation (&lt;64KB)</span><span class="kv-val">${mem.small_alloc_lt64kb_pct}%</span></div>
        <div class="kv-row"><span>Measured Blit DMA Bandwidth ${provBadge(mem.measured_blit_bw_gbs ? "hardware" : "unsupported")}</span><span class="kv-val">${mem.measured_blit_bw_gbs ? `${mem.measured_blit_bw_gbs} GB/s` : "No blit ops"}</span></div>
      </div>`);
  }

  const health = p.analysis.health;
  if (health) {
    const csStr = (health.supported_counter_sets || []).length ? health.supported_counter_sets.join(", ") : "timestamp";
    boxes.push(`
      <div class="llm-box">
        <h3>Instrumentation Health &amp; Metal Capabilities</h3>
        <div class="kv-row"><span>Exposed MTLCounterSets</span><span class="kv-val">${esc(csStr)}${health.mtl4_counter_heap ? " + MTL4CounterHeap" : ""}</span></div>
        <div class="kv-row"><span>GPU Tick Freq / Anchors / Drift</span><span class="kv-val">${health.gpu_timestamp_freq_hz ? `${(health.gpu_timestamp_freq_hz / 1e6).toFixed(0)} MHz` : "1 GHz"} · ${health.clock_anchors_count || 0} anchors · ${health.clock_drift_us.toFixed(2)} µs</span></div>
        <div class="kv-row"><span>Perturbation / Unattrib Batch CBs</span><span class="kv-val">${(health.perturbation_modes || []).length ? esc(health.perturbation_modes.join(", ")) : "none"} · ${health.unattributed_batch_cbs || 0}</span></div>
        <div class="kv-row"><span>Dropped Samples / Counter Errs</span><span class="kv-val">${health.nat_dropped_samples} / ${health.counter_alloc_failures}</span></div>
        <div class="kv-row"><span>MSL Sources / PSO Reflections</span><span class="kv-val">${health.shader_sources_captured} / ${health.pso_reflections_captured || 0} kernels</span></div>
      </div>`);
  }

  const hwc = p.analysis.hw_counters || [];
  if (hwc.length) {
    boxes.push(`
      <div class="llm-box">
        <h3>Xcode GPU Hardware Counters ${provBadge("xctrace")}</h3>
        ${hwc
          .slice(0, 8)
          .map((c) => `<div class="kv-row"><span>${esc(c.metric)}</span><span class="kv-val">avg ${c.avg.toFixed(2)} · peak ${c.max.toFixed(2)}</span></div>`)
          .join("")}
      </div>`);
  }

  document.getElementById("llm-detail-grid").innerHTML = boxes.join("");
  drawITLChart(p);
}

function drawITLChart(p) {
  const canvas = document.getElementById("itl-canvas");
  if (!canvas || !p || !p.analysis || !p.analysis.llm) return;
  const rect = canvas.getBoundingClientRect();
  if (rect.width <= 0) return;

  const dpr = window.devicePixelRatio || 1;
  const W = rect.width;
  const H = 220;
  canvas.width = Math.floor(W * dpr);
  canvas.height = Math.floor(H * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);

  ctx.fillStyle = "#161618";
  ctx.fillRect(0, 0, W, H);

  const llm = p.analysis.llm;
  const steps = llm.steps || [];
  document.getElementById("itl-meta").textContent =
    steps.length
      ? `${steps.length} steps · Green = GPU Active · Red = Host/Idle Bubble · Dashed = P50 / P95`
      : "No decode steps detected";

  ITL_BARS = [];
  if (!steps.length) {
    ctx.font = "500 12px -apple-system, sans-serif";
    ctx.fillStyle = "#8e8e93";
    ctx.fillText("Run with msight bench or multiple GPU steps to populate the per-token ITL waterfall.", 18, H / 2);
    return;
  }

  const padL = 52, padR = 14, padT = 18, padB = 26;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const maxMs = Math.max(0.1, ...steps.map((s) => s.total_ms)) * 1.12;
  const yOf = (ms) => padT + plotH - (ms / maxMs) * plotH;

  // Horizontal grid lines
  ctx.font = "500 10px SF Mono, ui-monospace, monospace";
  for (let i = 0; i <= 4; i++) {
    const val = (maxMs * i) / 4;
    const y = Math.round(yOf(val)) + 0.5;
    ctx.strokeStyle = "rgba(255,255,255,0.06)";
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.fillStyle = "#8e8e93";
    ctx.fillText(fmtMs(val), 6, y + 3);
  }

  const slot = plotW / steps.length;
  const barW = Math.max(2, Math.min(28, slot * 0.78));

  for (let i = 0; i < steps.length; i++) {
    const st = steps[i];
    const x = padL + i * slot + (slot - barW) * 0.5;
    const yTot = yOf(st.total_ms);
    const yGpu = yOf(st.gpu_ms);
    const gpuH = Math.max(1, padT + plotH - yGpu);
    const idleH = Math.max(0, yGpu - yTot);

    // GPU Active bottom segment (Apple Mint)
    ctx.fillStyle = "#30d158";
    ctx.fillRect(x, yGpu, barW, gpuH);

    // Idle Bubble top segment (Apple Coral)
    if (idleH > 0.5) {
      ctx.fillStyle = "#ff453a";
      ctx.fillRect(x, yTot, barW, idleH);
    }

    ITL_BARS.push({ x, y: yTot, w: Math.max(4, barW), h: padT + plotH - yTot, st });
  }

  // P50 and P95 dashed reference lines
  const drawRef = (ms, col, lbl) => {
    if (!ms || ms <= 0) return;
    const y = Math.round(yOf(ms)) + 0.5;
    ctx.strokeStyle = col;
    ctx.setLineDash([4, 3]);
    ctx.beginPath();
    ctx.moveTo(padL, y);
    ctx.lineTo(W - padR, y);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = col;
    ctx.fillText(`${lbl} ${fmtMs(ms)}`, W - padR - 95, Math.max(padT + 10, y - 4));
  };
  drawRef(llm.itl_p50_ms, "#64d2ff", "P50");
  drawRef(llm.itl_p95_ms, "#ff9f0a", "P95");

  ctx.fillStyle = "#8e8e93";
  ctx.fillText(`Step 1`, padL, H - 7);
  ctx.fillText(`Step ${steps.length}`, W - padR - 48, H - 7);
}

function bindITLControls() {
  const canvas = document.getElementById("itl-canvas");
  const tip = document.getElementById("itl-tooltip");
  if (!canvas) return;
  canvas.addEventListener("mousemove", (ev) => {
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const hit = ITL_BARS.find((b) => mx >= b.x && mx <= b.x + b.w);
    if (hit) {
      const s = hit.st;
      const pct = s.total_ms > 0 ? (100 * s.gpu_ms) / s.total_ms : 0;
      tip.textContent = `Step #${s.idx}  (@ ${fmtMs(s.start_ms)})\nTotal ITL: ${fmtMs(s.total_ms)}  (${pct.toFixed(0)}% GPU active)\nGPU Active: ${fmtMs(s.gpu_ms)}  Idle Bubble: ${fmtMs(s.idle_ms)}\nCBs: ${s.cbs}  Dispatches: ${s.dispatches}`;
      tip.classList.remove("hidden");
      tip.style.left = `${Math.max(8, Math.min(rect.width - 280, mx + 12))}px`;
      tip.style.top = `14px`;
    } else {
      tip.classList.add("hidden");
    }
  });
  canvas.addEventListener("mouseleave", () => tip.classList.add("hidden"));
}

init();
