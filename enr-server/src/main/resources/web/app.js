/* ENR Control Center — vanilla JS SPA. Talks to the ENR API over api_base_url. */
"use strict";

// Base URL of the ENR API listener (port 28780); injected from /api/wcc/info.
let API_BASE = "";

const state = {
  token: localStorage.getItem("enr_token") || "",
  page: "dashboard",
  timers: [],
  models: [],
  providers: [],
  routable: [],
  chat: { messages: [], model: "", streaming: false },
  compare: { a: { messages: [], model: "" }, b: { messages: [], model: "" } },
  modelManager: { provider: "ollama", pullModel: "", pulling: false, jobs: [] },
  clean: { scope: "GLOBAL", preview: null, result: null, manifests: [] },
};

const $ = (sel, root) => (root || document).querySelector(sel);
const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v);
  }
  for (const child of children) node.append(child);
  return node;
};

// ------------------------------------------------------------ model testing
const TEST_PROMPTS = [
  { id: "conversation", label: "General conversation", prompt: "Explain what a transformer neural network is in simple terms." },
  { id: "instruction", label: "Instruction following", prompt: "List the three largest planets in our solar system in order, one per line." },
  { id: "reasoning", label: "Logical reasoning", prompt: "All cats are mammals. No mammals are reptiles. Is a cat a reptile? Explain your reasoning step by step." },
  { id: "java", label: "Java code generation", prompt: "Write a Java method that reverses a string without using StringBuilder.reverse()." },
  { id: "json", label: "JSON generation", prompt: "Return a JSON object with fields \"name\", \"type\" and \"count\". Output only valid JSON." },
  { id: "czech", label: "Czech-language response", prompt: "Napiš krátký popis Prahy v češtině." },
];
const DEFAULT_TEST_PROMPT = TEST_PROMPTS[0].prompt;
let testAbort = null;

function authHeaders() {
  return state.token ? { Authorization: "Bearer " + state.token } : {};
}

async function api(path, opts = {}) {
  const res = await fetch(API_BASE + path, {
    method: opts.method || (opts.body ? "POST" : "GET"),
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  if (res.status === 401) {
    promptToken();
    throw new Error("Unauthorized — enter the admin token (Key button)");
  }
  const text = await res.text();
  let data = {};
  try { data = text ? JSON.parse(text) : {}; } catch { data = { raw: text }; }
  if (!res.ok) throw new Error(data?.error?.message || data?.message || ("HTTP " + res.status));
  return data;
}

function toast(message, kind = "ok") {
  const node = $("#toast");
  node.textContent = message;
  node.className = "toast " + kind;
  clearTimeout(toast._t);
  toast._t = setTimeout(() => node.classList.add("hidden"), 3500);
}

function fmtBytes(n) {
  if (n == null || n <= 0) return "—";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0, v = n;
  while (v >= 1024 && i < units.length - 1) { v /= 1024; i++; }
  return v.toFixed(v >= 100 || i === 0 ? 0 : 1) + " " + units[i];
}

function fmtDuration(ms) {
  if (ms == null) return "—";
  const s = Math.floor(ms / 1000);
  if (s < 60) return s + "s";
  const m = Math.floor(s / 60), h = Math.floor(m / 60), d = Math.floor(h / 24);
  if (d > 0) return d + "d " + (h % 24) + "h";
  if (h > 0) return h + "h " + (m % 60) + "m";
  return m + "m " + (s % 60) + "s";
}

function badge(text, kind) { return el("span", { class: "badge " + kind, text }); }
function stateBadge(loaded, state) {
  if (loaded && state === "ready") return badge("running", "ok");
  if (loaded) return badge(state || "loaded", "warn");
  return badge("stopped", "muted");
}

function promptToken() {
  const body = $("#modal-body");
  body.innerHTML = "";
  body.append(
    el("label", { text: "Admin token (server.auth_token)" }),
    el("input", { type: "password", id: "token-input", value: state.token, placeholder: "Bearer token" }),
  );
  $("#modal-title").textContent = "Authentication";
  $("#modal-ok").onclick = () => {
    state.token = $("#token-input").value.trim();
    localStorage.setItem("enr_token", state.token);
    closeModal();
    render();
  };
  $("#modal-cancel").onclick = closeModal;
  $("#modal").classList.remove("hidden");
}

function openModal(title, builder) {
  const body = $("#modal-body");
  body.innerHTML = "";
  builder(body);
  $("#modal-title").textContent = title;
  $("#modal-ok").onclick = null;
  $("#modal-ok").classList.remove("hidden");
  $("#modal-cancel").onclick = closeModal;
  $("#modal").classList.remove("hidden");
  return body;
}

function closeModal() {
  $("#modal").classList.add("hidden");
  const box = document.querySelector(".modal-box");
  if (box) box.classList.remove("modal-wide");
}

// ---------------------------------------------------------------- context menu
// Standard right-click menu used by table rows. Items: { label, action, hint,
// disabled, danger, separator, header }. Keyboard accessible (Arrow/Home/End,
// Enter/Space on focused item, Escape to close); closes on outside click,
// scroll, resize and window blur.

let contextMenuEl = null;

function closeContextMenu() {
  if (contextMenuEl) {
    contextMenuEl.remove();
    contextMenuEl = null;
  }
}

function openContextMenu(clientX, clientY, items) {
  closeContextMenu();
  const menu = el("div", { class: "context-menu", role: "menu", tabindex: "-1" });
  menu.addEventListener("keydown", e => {
    const actionable = [...menu.querySelectorAll(".context-menu-item:not(:disabled)")];
    if (!actionable.length) return;
    const idx = actionable.indexOf(document.activeElement);
    if (e.key === "ArrowDown") { e.preventDefault(); actionable[(idx + 1) % actionable.length].focus(); }
    else if (e.key === "ArrowUp") { e.preventDefault(); actionable[(idx - 1 + actionable.length) % actionable.length].focus(); }
    else if (e.key === "Home") { e.preventDefault(); actionable[0].focus(); }
    else if (e.key === "End") { e.preventDefault(); actionable[actionable.length - 1].focus(); }
    else if (e.key === "Tab") { closeContextMenu(); }
  });
  for (const item of items) {
    if (!item) continue;
    if (item.separator) {
      menu.append(el("div", { class: "context-menu-sep", role: "separator" }));
      continue;
    }
    if (item.header) {
      menu.append(el("div", { class: "context-menu-header", text: item.header, title: item.header }));
      continue;
    }
    const btn = el("button", {
      type: "button",
      class: "context-menu-item" + (item.danger ? " danger" : ""),
      role: "menuitem", tabindex: "-1",
      title: item.title || item.label || "",
    });
    if (item.disabled) {
      btn.disabled = true;
      btn.setAttribute("aria-disabled", "true");
    } else {
      btn.addEventListener("click", async ev => {
        ev.preventDefault();
        ev.stopPropagation();
        closeContextMenu();
        try { await item.action?.(); } catch (e) { toast(e?.message || String(e), "err"); }
      });
    }
    btn.append(el("span", { class: "context-menu-label", text: item.label || "" }));
    if (item.hint) btn.append(el("span", { class: "context-menu-hint", text: item.hint }));
    menu.append(btn);
  }
  document.body.append(menu);
  contextMenuEl = menu;
  const pad = 6;
  const rect = menu.getBoundingClientRect();
  const left = Math.max(pad, Math.min(clientX, window.innerWidth - rect.width - pad));
  const top = Math.max(pad, Math.min(clientY, window.innerHeight - rect.height - pad));
  menu.style.left = left + "px";
  menu.style.top = top + "px";
  const first = menu.querySelector(".context-menu-item:not(:disabled)");
  (first || menu).focus({ preventScroll: true });
}

document.addEventListener("pointerdown", e => {
  if (contextMenuEl && !contextMenuEl.contains(e.target)) closeContextMenu();
}, true);
document.addEventListener("keydown", e => {
  if (e.key === "Escape" && contextMenuEl) {
    e.preventDefault();
    closeContextMenu();
  }
});
window.addEventListener("blur", closeContextMenu);
window.addEventListener("resize", closeContextMenu);
document.addEventListener("scroll", closeContextMenu, true);

async function copyText(text, okMessage) {
  try {
    await navigator.clipboard.writeText(text);
    toast(okMessage || "Copied");
  } catch {
    const ta = el("textarea", { style: "position:fixed;left:-9999px;top:-9999px" });
    ta.value = text;
    document.body.append(ta);
    ta.select();
    try { document.execCommand("copy"); toast(okMessage || "Copied"); }
    catch { toast("Copy failed", "err"); }
    finally { ta.remove(); }
  }
}

// ---------------------------------------------------------------- pages

async function render() {
  const main = $("#main");
  main.innerHTML = "";
  state.timers.forEach(clearInterval);
  state.timers = [];
  document.querySelectorAll("#nav a").forEach(a =>
    a.classList.toggle("active", a.dataset.page === state.page));
  try {
    switch (state.page) {
      case "dashboard": await renderDashboard(main); break;
      case "models": await renderModels(main); break;
      case "modelmanager": await renderModelManager(main); break;
      case "providers": await renderProviders(main); break;
      case "runtime": await renderRuntime(main); break;
      case "playground": await renderPlayground(main); break;
      case "diagnostics": await renderDiagnostics(main); break;
      case "clean": await renderClean(main); break;
    }
  } catch (e) {
    main.append(el("div", { class: "card", text: "Failed to load: " + e.message }));
  }
}

function pageHead(title, subtitle, actions) {
  const text = el("div", { class: "page-head-text" }, el("h1", { text: title }));
  if (subtitle) text.append(el("p", { class: "sub", text: subtitle }));
  const head = el("div", { class: "page-head" }, text);
  if (actions) {
    const box = el("div", { class: "page-head-actions" });
    for (const action of Array.isArray(actions) ? actions : [actions]) {
      if (action) box.append(action);
    }
    head.append(box);
  }
  return head;
}

async function renderDashboard(main) {
  const data = await api("/api/v1/dashboard");
  const status = await api("/api/v1/status");
  const server = data.server;
  main.append(pageHead("Dashboard", "Server status, resources and active inference"));
  const g = el("div", { class: "grid cols-4" });
  const statusKind = server.status === "healthy" ? "ok" : "err";
  g.append(
    statCard(server.status === "healthy" ? "healthy" : "degraded", "Server status", statusKind),
    statCard(fmtDuration(server.uptime_ms), "Uptime"),
    statCard(String(data.models_loaded) + " / " + String(data.models_installed), "Models loaded / installed"),
    statCard(String(data.active_requests?.length || 0), "Active requests"),
    statCard(String(status.total_requests || 0), "Total requests"),
    statCard(String(status.total_generated_tokens || 0), "Tokens generated"),
    statCard(String(status.tokens_per_second || 0), "Tokens / second"),
    statCard(String(data.providers || 0), "Providers configured"),
  );
  main.append(el("h2", { text: "API endpoints" }), g);

  const endpoints = el("div", { class: "grid cols-2" });
  endpoints.append(kvCard("API endpoints", {
    "Web UI": server.web_ui,
    "Native API": server.api,
    "Ollama API": server.ollama_api,
    "OpenAI API": server.openai_api,
  }));
  const hw = data.hardware || {};
  const cpu = hw.cpu || {}, ram = hw.ram || {}, gpus = hw.gpus || [];
  const res = el("div", { class: "grid cols-2" });
  res.append(kvCard("CPU", {
    Processors: cpu.processors,
    "Load average": cpu.load_average,
    Utilization: cpu.utilization_percent == null ? "n/a" : cpu.utilization_percent + " %",
  }));
  const ramCard = kvCard("RAM", {
    "JVM heap used": fmtBytes(ram.jvm_heap_used_bytes),
    "JVM heap max": fmtBytes(ram.jvm_heap_max_bytes),
    "System total": fmtBytes(ram.total_bytes),
    "System free": fmtBytes(ram.free_bytes),
  });
  res.append(ramCard);
  endpoints.append(res);
  main.append(el("h2", { text: "Hardware" }), endpoints);

  if (gpus.length) {
    const gpuGrid = el("div", { class: "grid cols-2" });
    for (const gpu of gpus) {
      gpuGrid.append(kvCard("GPU " + gpu.index + " — " + (gpu.name || "unknown"), {
        Utilization: gpu.utilization_percent == null ? "n/a" : gpu.utilization_percent + " %",
        "VRAM used": fmtBytes(gpu.used_memory_bytes ?? (gpu.total_memory_bytes - (gpu.free_memory_bytes || 0))),
        "VRAM total": fmtBytes(gpu.total_memory_bytes),
        Temperature: gpu.temperature_c == null ? "n/a" : gpu.temperature_c + " °C",
        Driver: gpu.driver_version || "—",
      }));
    }
    main.append(el("h2", { text: "GPU" }), gpuGrid);
  }

  if (data.active_requests?.length) {
    const reqCard = el("div", { class: "card" });
    reqCard.append(el("h3", { text: "Active inference requests" }));
    const table = el("table");
    table.append(tr(["Request", "Model", "Elapsed", "Max tokens"], true));
    for (const r of data.active_requests) {
      table.append(tr([
        el("span", { class: "mono", text: (r.request_id || "").slice(0, 8) }),
        r.model, fmtDuration(r.elapsed_ms), String(r.max_tokens),
      ]));
    }
    reqCard.append(table);
    main.append(reqCard);
  }
  state.timers.push(setInterval(render, 5000));
}

function statCard(value, label, kind = "") {
  return el("div", { class: "card stat" },
    el("span", { class: "value " + kind, text: value }),
    el("span", { class: "label", text: label }));
}

function kvCard(title, entries) {
  const card = el("div", { class: "card" });
  card.append(el("h3", { text: title }));
  const dl = el("dl", { class: "kv" });
  for (const [k, v] of Object.entries(entries)) {
    dl.append(el("dt", { text: k }), el("dd", { text: String(v ?? "—") }));
  }
  card.append(dl);
  return card;
}

function metricNumber(v) {
  return v == null ? "—" : String(v);
}

function placementDetailsCard(placement) {
  const wrap = el("div");
  if (!placement) return wrap;
  const planned = placement.planned || {};
  const actual = placement.actual || {};
  const bm = actual.backend_metrics || {};
  const counters = bm.counters || {};
  const gpuM = bm.gpu_backend_metrics || {};
  const sessionsKv = placement.sessions_kv || {};
  wrap.append(el("h4", { text: "Placement — planned (memory plan)" }));
  const plannedEntries = {
    "Placement policy": planned.policy,
    "Execution class": planned.execution_class,
    "Context / batch": planned.context_length != null ? (planned.context_length + " / " + (planned.batch_size ?? "—")) : undefined,
    "GPU weight bytes": planned.gpu_weight_bytes == null ? undefined : fmtBytes(planned.gpu_weight_bytes),
    "Host weight bytes": planned.host_weight_bytes == null ? undefined : fmtBytes(planned.host_weight_bytes),
    "Expert cache budget": planned.expert_cache_bytes == null ? undefined : fmtBytes(planned.expert_cache_bytes),
    "KV placement": planned.kv_placement,
    "KV total / GPU / host": planned.kv_bytes == null ? undefined
      : (fmtBytes(planned.kv_bytes) + " / " + fmtBytes(planned.kv_gpu_bytes) + " / " + fmtBytes(planned.kv_host_bytes)),
    "KV GPU / host layers": planned.kv_gpu_layers == null ? undefined
      : (planned.kv_gpu_layers + " / " + (planned.kv_host_layers ?? "—")),
    "Reserve / workspace": planned.reserve_bytes == null ? undefined
      : (fmtBytes(planned.reserve_bytes) + " / " + fmtBytes(planned.workspace_bytes)),
  };
  wrap.append(kvCard("Planned placement", plannedEntries).firstChild);
  wrap.append(el("h4", { text: "Placement — actual runtime measurements" }));
  const actualEntries = {
    "Backend": actual.backend,
    "Execution path": actual.execution_path,
    "Actual KV placement (sessions)": sessionsKv.session_count
      ? (sessionsKv.sessions_with_device_kv > 0 ? "GPU/HYBRID" : "HOST_RESIDENT")
      : "no live session",
    "KV GPU / host bytes": sessionsKv.gpu_bytes != null
      ? (fmtBytes(sessionsKv.gpu_bytes) + " / " + fmtBytes(sessionsKv.host_bytes)) : undefined,
    "KV total allocated bytes": sessionsKv.allocated_bytes == null ? undefined : fmtBytes(sessionsKv.allocated_bytes),
    "Host F32 weight cache bytes (actual)": actual.weight_bytes_loaded == null ? undefined : fmtBytes(actual.weight_bytes_loaded),
    "VRAM allocated (actual backend)": actual.vram_bytes == null ? undefined : fmtBytes(actual.vram_bytes),
    "VRAM peak (actual backend)": actual.peak_vram_bytes == null ? undefined : fmtBytes(actual.peak_vram_bytes),
    "GPU weight/expert cache bytes (actual)": gpuM.quantized_weight_cache_bytes == null ? undefined : fmtBytes(gpuM.quantized_weight_cache_bytes),
    "Expert cache occupancy (entries / bytes)": gpuM.quantized_weight_cache_entries == null ? undefined
      : (gpuM.quantized_weight_cache_entries + " / " + fmtBytes(gpuM.quantized_weight_cache_bytes)),
    "Expert cache hits / misses / evictions": gpuM.quantized_weight_cache_hits == null ? undefined
      : (gpuM.quantized_weight_cache_hits + " / " + gpuM.quantized_weight_cache_misses + " / " + gpuM.quantized_weight_cache_evictions),
    "Expert cache active leases": gpuM.quantized_weight_cache_leases,
    "Transfer H2D bytes / transfers": gpuM.host_to_device_bytes == null ? undefined
      : (fmtBytes(gpuM.host_to_device_bytes) + " / " + gpuM.host_to_device_transfers),
    "Transfer D2H bytes / transfers": gpuM.device_to_host_bytes == null ? undefined
      : (fmtBytes(gpuM.device_to_host_bytes) + " / " + gpuM.device_to_host_transfers),
    "Transfer failures": gpuM.transfer_failures,
    "Device KV buffers / bytes": gpuM.device_kv_active_buffers == null ? undefined
      : (gpuM.device_kv_active_buffers + " / " + fmtBytes(gpuM.device_kv_active_bytes)),
    "CPU host-resident ops": counters.cpu_host_resident_quantized_ops,
    "GPU resident ops": counters.gpu_resident_quantized_ops,
    "CPU streamed expert ops": counters.cpu_streamed_expert_ops,
    "GPU streamed expert ops": counters.gpu_streamed_expert_ops,
    "Allocation failures": gpuM.allocation_failures,
  };
  wrap.append(kvCard("Actual runtime", actualEntries).firstChild);
  if (gpuM.quantized_weight_cache_hits == null && Object.keys(counters).length === 0) {
    wrap.append(el("p", { class: "sub", text: "No backend counters yet (model loaded, no inference executed)." }));
  }
  return wrap;
}

function tr(cells, header = false) {
  const row = el("tr");
  for (const cell of cells) {
    row.append(header ? el("th", { text: cell }) : el("td", {}, cell));
  }
  return row;
}

// ---------------------------------------------------------------- models

// ---- Models page: professional data table (filters, sorting, selection) ----

const MODEL_SORTS = {
  name:         { label: "Name",          value: m => (m.id || "").toLowerCase() },
  status:       { label: "Status",        value: m => (m.loaded ? 0 : 1) },
  registration: { label: "Registration",  value: m => (m.registration || "").toLowerCase() },
  source:       { label: "Source",        value: m => (m.source || "").toLowerCase() },
  arch:         { label: "Arch / Quant",  value: m => ((m.architecture || "") + " / " + (m.quantization || "")).toLowerCase() },
  routing:      { label: "Routing",       value: m => (m.selected_backend || "").toLowerCase() },
  native:       { label: "Native ready",  value: m => (m.native_ready ? 0 : 1) },
  size:         { label: "Size",          value: m => Number(m.size_bytes || 0) },
  verified:     { label: "Verified",      value: m => (m.verified ? 0 : 1) },
};

// Column definitions drive both the <colgroup> and the draggable sash handles.
// Widths are persisted per browser; drag a header border to resize a column,
// double-click a border (or Home on a focused handle) to restore its default.
const MODEL_COLUMNS = [
  { key: "num",          label: "#",           width: 44,  min: 28 },
  { key: "check",        label: "",            width: 36,  min: 24 },
  { key: "name",         label: "Name",        width: 260, min: 120 },
  { key: "status",       label: "Status",      width: 92,  min: 64 },
  { key: "registration", label: "Registration",width: 150, min: 90 },
  { key: "source",       label: "Source",      width: 200, min: 80 },
  { key: "arch",         label: "Arch / Quant",width: 140, min: 90 },
  { key: "routing",      label: "Routing",     width: 150, min: 90 },
  { key: "native",       label: "Native ready",width: 104, min: 76 },
  { key: "size",         label: "Size",        width: 90,  min: 64 },
  { key: "verified",     label: "Verified",    width: 84,  min: 64 },
  { key: "actions",      label: "Actions",     width: 360, min: 150 },
];
const MODEL_COL_STORAGE_KEY = "enr.models.columns.v1";

function defaultModelColWidths() {
  const out = {};
  for (const col of MODEL_COLUMNS) out[col.key] = col.width;
  return out;
}

function modelColWidth(mv, col) {
  const raw = mv.colWidths && Number(mv.colWidths[col.key]);
  const width = Number.isFinite(raw) ? raw : col.width;
  return Math.min(1200, Math.max(col.min, Math.round(width)));
}

function loadModelColWidths() {
  const out = defaultModelColWidths();
  try {
    const saved = JSON.parse(localStorage.getItem(MODEL_COL_STORAGE_KEY) || "null");
    if (saved && typeof saved === "object") {
      for (const col of MODEL_COLUMNS) {
        const value = Number(saved[col.key]);
        if (Number.isFinite(value)) {
          out[col.key] = Math.min(1200, Math.max(col.min, Math.round(value)));
        }
      }
    }
  } catch { /* storage unavailable: use defaults */ }
  return out;
}

function saveModelColWidths(mv) {
  try { localStorage.setItem(MODEL_COL_STORAGE_KEY, JSON.stringify(mv.colWidths)); } catch { /* ignore */ }
}

function modelsViewState() {
  if (!state.modelsView) {
    state.modelsView = {
      query: "", status: "", registration: "", source: "", verified: "",
      sort: { key: "name", dir: 1 },
      selected: new Set(),
      colWidths: loadModelColWidths(),
    };
  }
  return state.modelsView;
}

function modelMatchesFilters(m, v) {
  if (v.status === "running" && !m.loaded) return false;
  if (v.status === "stopped" && m.loaded) return false;
  if (v.registration && (m.registration || "") !== v.registration) return false;
  if (v.source && (m.source || "—") !== v.source) return false;
  if (v.verified === "yes" && !m.verified) return false;
  if (v.verified === "no" && m.verified) return false;
  if (v.query) {
    const hay = [m.id, m.source, m.registration, m.architecture, m.quantization,
      m.selected_backend, m.state, m.routing_reason].filter(Boolean).join(" ").toLowerCase();
    if (!hay.includes(v.query.toLowerCase())) return false;
  }
  return true;
}

async function renderModels(main) {
  const data = await api("/api/v1/catalog/models");
  state.models = data.models || [];
  const mv = modelsViewState();
  const existing = new Set(state.models.map(m => m.id));
  for (const id of [...mv.selected]) {
    if (!existing.has(id)) mv.selected.delete(id);
  }

  main.append(pageHead("Models", "Installed local models — discover, pull, import, start, stop"));

  // Catalog operations (external search / pull / import).
  const actions = el("div", { class: "toolbar models-toolbar" });
  const search = el("input", { type: "search", placeholder: "Search catalogs (Ollama Library, Hugging Face)…", "aria-label": "Search catalogs" });
  search.addEventListener("keydown", e => { if (e.key === "Enter") doSearch(search.value); });
  actions.append(search,
    el("button", { class: "btn primary", text: "Search", onclick: () => doSearch(search.value) }),
    el("button", { class: "btn", text: "Pull by name…", onclick: () => promptPull() }),
    el("button", { class: "btn", text: "Import GGUF…", onclick: () => promptImport() }),
    el("button", { class: "btn primary", text: "Import from Ollama…", onclick: () => promptOllamaImport() }),
  );
  main.append(actions);

  const downloadsCard = el("div", { class: "card", id: "downloads-card" });
  main.append(downloadsCard);
  const refreshDownloads = () => renderDownloads(downloadsCard);
  refreshDownloads();
  state.timers.push(setInterval(refreshDownloads, 1500));

  const card = el("div", { class: "card data-card" });
  if (!state.models.length) {
    card.append(el("div", { class: "empty", text: "No models installed. Search or pull a model to get started." }));
    main.append(card);
    return;
  }

  // ---- filter toolbar ----
  const sources = [...new Set(state.models.map(m => m.source || "—"))].sort();
  const toolbar = el("div", { class: "table-toolbar" });
  const queryInput = el("input", { type: "search", placeholder: "Filter models…", "aria-label": "Filter models" });
  queryInput.value = mv.query;

  const makeSelect = (values, current, label, allText) => {
    const sel = el("select", { "aria-label": label });
    sel.append(el("option", { value: "", text: allText }));
    for (const [value, text] of values) {
      sel.append(el("option", { value, text }));
    }
    sel.value = current || "";
    return sel;
  };
  const statusSel = makeSelect([["running", "Running"], ["stopped", "Stopped"]],
    mv.status, "Status", "All statuses");
  const registrationSel = makeSelect([
    ["enr-native", "ENR native"], ["ollama", "Ollama"], ["both", "Both"],
  ], mv.registration, "Registration", "All registrations");
  const sourceSel = makeSelect(sources.map(s => [s, s]),
    mv.source, "Source", "All sources");
  const verifiedSel = makeSelect([["yes", "Verified"], ["no", "Not verified"]],
    mv.verified, "Verification", "All verification");
  const resetBtn = el("button", {
    class: "btn small", text: "Reset",
    title: "Clear filters and sorting",
    onclick: () => {
      mv.query = ""; mv.status = ""; mv.registration = ""; mv.source = ""; mv.verified = "";
      mv.sort = { key: "name", dir: 1 };
      queryInput.value = "";
      statusSel.value = ""; registrationSel.value = ""; sourceSel.value = ""; verifiedSel.value = "";
      draw();
    },
  });
  const resetColsBtn = el("button", {
    class: "btn small", text: "Reset columns",
    title: "Restore default column widths",
    onclick: () => {
      mv.colWidths = defaultModelColWidths();
      saveModelColWidths(mv);
      syncColumnWidths();
    },
  });
  const summary = el("span", { class: "summary",
    title: "Drag column borders to resize; double-click a border to reset that column" });
  toolbar.append(queryInput, statusSel, registrationSel, sourceSel, verifiedSel, resetBtn, resetColsBtn,
    el("span", { class: "spacer" }), summary);

  // ---- bulk action bar ----
  const bulkBar = el("div", { class: "bulk-bar" });
  const bulkCount = el("span", { class: "bulk-count", text: "No selection" });
  const bStart = el("button", { class: "btn small", text: "Start selected", onclick: () => bulkStartModels() });
  const bStop = el("button", { class: "btn small", text: "Stop selected", onclick: () => bulkStopModels() });
  const bVerify = el("button", { class: "btn small", text: "Verify selected", onclick: () => bulkVerifyModels() });
  const bRemove = el("button", { class: "btn small danger", text: "Remove selected", onclick: () => bulkRemoveModels() });
  const bRemoveAll = el("button", { class: "btn small danger", text: "Remove all", onclick: () => bulkRemoveAll() });
  const bClear = el("button", { class: "btn small", text: "Clear selection", onclick: () => { mv.selected.clear(); draw(); } });
  bulkBar.append(bulkCount, bStart, bStop, bVerify, bRemove, bRemoveAll, bClear);

  const wrap = el("div", { class: "table-scroll" });
  const table = el("table", { class: "data-table" });
  const colgroup = el("colgroup");
  const colEls = new Map();
  for (const col of MODEL_COLUMNS) {
    const colEl = el("col", { "data-col": col.key });
    colEls.set(col.key, colEl);
    colgroup.append(colEl);
  }
  const thead = el("thead");
  const tbody = el("tbody");
  table.append(colgroup, thead, tbody);
  wrap.append(table);
  card.append(toolbar, bulkBar, wrap);
  main.append(card);

  const byId = new Map(state.models.map(m => [m.id, m]));
  let selectAll = null;
  let suppressHeaderClick = false;

  function syncColumnWidths() {
    if (!mv.colWidths) mv.colWidths = defaultModelColWidths();
    let total = 0;
    for (const col of MODEL_COLUMNS) {
      const width = modelColWidth(mv, col);
      mv.colWidths[col.key] = width;
      total += width;
      const colEl = colEls.get(col.key);
      if (colEl) colEl.style.width = width + "px";
    }
    table.style.width = total + "px";
  }

  function setColumnWidth(col, width) {
    if (!mv.colWidths) mv.colWidths = defaultModelColWidths();
    const clamped = Math.min(1200, Math.max(col.min, Math.round(width)));
    mv.colWidths[col.key] = clamped;
    const colEl = colEls.get(col.key);
    if (colEl) colEl.style.width = clamped + "px";
    let total = 0;
    for (const c of MODEL_COLUMNS) total += modelColWidth(mv, c);
    table.style.width = total + "px";
  }

  function resetColumn(col) {
    if (!mv.colWidths) mv.colWidths = defaultModelColWidths();
    mv.colWidths[col.key] = col.width;
    saveModelColWidths(mv);
    syncColumnWidths();
  }

  function attachResizer(th, colKey) {
    const col = MODEL_COLUMNS.find(c => c.key === colKey);
    if (!col) return;
    const handle = el("span", {
      class: "col-resizer",
      role: "separator",
      "aria-orientation": "vertical",
      "aria-label": "Resize " + (col.label || "column") + " column",
      title: "Drag to resize · double-click to reset",
      tabindex: "0",
    });
    handle.addEventListener("pointerdown", ev => startColumnResize(ev, col, th, handle));
    // Never let a resize gesture trigger the sortable header.
    handle.addEventListener("click", ev => { ev.preventDefault(); ev.stopPropagation(); });
    handle.addEventListener("dblclick", ev => {
      ev.preventDefault();
      ev.stopPropagation();
      resetColumn(col);
    });
    handle.addEventListener("keydown", ev => {
      if (ev.key === "ArrowLeft" || ev.key === "ArrowRight") {
        ev.preventDefault();
        ev.stopPropagation();
        const step = (ev.shiftKey ? 64 : 16) * (ev.key === "ArrowRight" ? 1 : -1);
        setColumnWidth(col, modelColWidth(mv, col) + step);
        saveModelColWidths(mv);
      } else if (ev.key === "Home") {
        ev.preventDefault();
        ev.stopPropagation();
        resetColumn(col);
      }
    });
    th.append(handle);
  }

  function startColumnResize(ev, col, th, handle) {
    if (ev.button !== undefined && ev.button !== 0) return;
    ev.preventDefault();
    ev.stopPropagation();
    suppressHeaderClick = true;
    const startX = ev.clientX;
    const startWidth = modelColWidth(mv, col);
    handle.classList.add("active");
    document.body.classList.add("col-resizing");
    try { handle.setPointerCapture?.(ev.pointerId); } catch { /* ignore */ }

    const onMove = e => {
      const dx = e.clientX - startX;
      setColumnWidth(col, startWidth + dx);
    };
    const onEnd = () => {
      handle.classList.remove("active");
      document.body.classList.remove("col-resizing");
      try { handle.releasePointerCapture?.(ev.pointerId); } catch { /* ignore */ }
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onEnd);
      window.removeEventListener("pointercancel", onEnd);
      saveModelColWidths(mv);
      setTimeout(() => { suppressHeaderClick = false; }, 60);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onEnd);
    window.addEventListener("pointercancel", onEnd);
  }

  syncColumnWidths();

  function filteredModels() {
    return state.models.filter(m => modelMatchesFilters(m, mv));
  }

  function sortedModels(list) {
    const def = MODEL_SORTS[mv.sort.key] || MODEL_SORTS.name;
    const dir = mv.sort.dir || 1;
    return list
      .map((m, idx) => ({ m, idx }))
      .sort((a, b) => {
        const va = def.value(a.m), vb = def.value(b.m);
        let cmp = 0;
        if (typeof va === "number" && typeof vb === "number") cmp = va - vb;
        else cmp = String(va).localeCompare(String(vb));
        if (cmp === 0) cmp = a.idx - b.idx;
        return cmp * dir;
      })
      .map(x => x.m);
  }

  function selectedModels() {
    return [...mv.selected].map(id => byId.get(id)).filter(Boolean);
  }

  function updateBulkBar() {
    const models = selectedModels();
    bulkCount.textContent = models.length ? models.length + " selected" : "No selection";
    bStart.disabled = !models.some(m => m.enr_registered && !m.loaded);
    bStop.disabled = !models.some(m => m.loaded);
    bVerify.disabled = models.length === 0;
    bRemove.disabled = models.length === 0;
    bClear.disabled = models.length === 0;
  }

  function updateSelectAll() {
    if (!selectAll) return;
    const visible = filteredModels();
    const selectedVisible = visible.filter(m => mv.selected.has(m.id)).length;
    selectAll.checked = visible.length > 0 && selectedVisible === visible.length;
    selectAll.indeterminate = selectedVisible > 0 && selectedVisible < visible.length;
  }

  function syncRowSelection() {
    tbody.querySelectorAll("tr[data-model-id]").forEach(tr => {
      const selected = mv.selected.has(tr.dataset.modelId);
      tr.classList.toggle("selected", selected);
      const cb = tr.querySelector("input[type=checkbox]");
      if (cb) cb.checked = selected;
    });
    updateBulkBar();
    updateSelectAll();
  }

  function openModelContextMenu(ev, m) {
    if (!mv.selected.has(m.id)) {
      mv.selected.clear();
      mv.selected.add(m.id);
      syncRowSelection();
    }
    const chosen = selectedModels();
    const multiple = chosen.length > 1;
    const items = [];
    if (multiple) {
      const startable = chosen.filter(x => x.enr_registered && !x.loaded);
      const loaded = chosen.filter(x => x.loaded);
      items.push({ header: chosen.length + " models selected" });
      items.push({
        label: "Start selected", hint: "load",
        disabled: startable.length === 0,
        action: () => bulkStartModels(),
      });
      items.push({
        label: "Stop / Unload selected", hint: "unload",
        disabled: loaded.length === 0,
        action: () => bulkStopModels(),
      });
      items.push({ label: "Verify selected", action: () => bulkVerifyModels() });
      items.push({ label: "Copy selected IDs", action: () => copyText(chosen.map(x => x.id).join("\n"), "Copied " + chosen.length + " model IDs") });
      items.push({ label: "Remove selected…", danger: true, action: () => bulkRemoveModels() });
      items.push({ separator: true });
      items.push({ header: "Clicked: " + m.id });
      items.push({ label: "Details", action: () => showModelDetails(m.id) });
      items.push({ label: "Test", action: () => openTestDialog(m) });
      items.push({ label: "Copy model ID", action: () => copyText(m.id, "Model ID copied: " + m.id) });
      items.push({ separator: true });
      items.push({ label: "Clear selection", action: () => { mv.selected.clear(); syncRowSelection(); } });
      openContextMenu(ev.clientX, ev.clientY, items);
      return;
    }

    items.push({ header: m.id });
    items.push({
      label: "Start", hint: "load",
      disabled: !m.enr_registered || m.loaded,
      title: m.loaded ? "Model is already loaded"
        : !m.enr_registered ? "Only ENR-native registered models can be started natively"
        : "Load the model into the ENR native runtime",
      action: () => startModel(m.id),
    });
    items.push({
      label: "Start with placement…", hint: "gpu_first/cpu_first/hybrid/auto",
      disabled: !m.enr_registered || m.loaded,
      title: "Load the model with an explicit placement policy",
      action: () => promptStartModel(m.id),
    });
    items.push({
      label: "Stop / Unload", hint: m.loaded ? "unload" : "",
      disabled: !m.loaded,
      title: m.loaded ? "Unload the model from the ENR runtime" : "Model is not loaded",
      action: () => stopModel(m.id),
    });
    items.push({
      label: "Reload", hint: "restart",
      disabled: !m.enr_registered,
      title: "Unload and load the model again",
      action: () => reloadModel(m.id),
    });
    items.push({ separator: true });
    items.push({ label: "Details", action: () => showModelDetails(m.id) });
    items.push({ label: "Test", action: () => openTestDialog(m) });
    items.push({ label: "Verify", action: () => verifyModel(m.id) });
    items.push({
      label: "Add to Ollama", hint: "export",
      disabled: !m.enr_registered,
      title: "Make this ENR model available to the running Ollama as a secondary consumer",
      action: () => exportToOllama(m.id),
    });
    items.push({ label: "Copy model ID", action: () => copyText(m.id, "Model ID copied: " + m.id) });
    items.push({ separator: true });
    items.push({
      label: "CLEAN", hint: "retention",
      title: "Preview unified CLEAN for EVO model registrations/artifacts and retention",
      action: () => openClean("EVO_MODELS"),
    });
    items.push({
      label: "Remove…", hint: "delete", danger: true,
      title: "Unload and delete the model artifact (uses force-remove for external/Ollama models)",
      action: () => removeModel(m.id),
    });
    openContextMenu(ev.clientX, ev.clientY, items);
  }

  wrap.addEventListener("contextmenu", ev => {
    const row = ev.target.closest("tbody tr[data-model-id]");
    if (row) {
      const m = byId.get(row.dataset.modelId);
      if (m) {
        ev.preventDefault();
        ev.stopPropagation();
        openModelContextMenu(ev, m);
        return;
      }
    }
    ev.preventDefault();
    openContextMenu(ev.clientX, ev.clientY, [
      { header: "Models" },
      { label: "Add model… Pull", hint: "catalog", action: promptPull },
      { label: "Add model… Import GGUF/EVO", hint: "local", action: promptImport },
      { label: "Import from Ollama…", hint: "adopt", action: promptOllamaImport },
      { separator: true },
      { label: "CLEAN EVO models", hint: "retention", action: () => openClean("EVO_MODELS") },
      { label: "CLEAN global", hint: "all", action: () => openClean("GLOBAL") },
      { separator: true },
      { label: "Refresh", action: () => render() },
      { label: "Reset columns", action: () => { mv.colWidths = defaultModelColWidths(); saveModelColWidths(mv); syncColumnWidths(); } },
    ]);
  });

  function buildHeader() {
    thead.innerHTML = "";
    const row = el("tr");
    const numTh = el("th", { class: "col-num", scope: "col", text: "#" });
    attachResizer(numTh, "num");
    row.append(numTh);
    const checkTh = el("th", { class: "col-check", scope: "col" });
    selectAll = el("input", { type: "checkbox", "aria-label": "Select all filtered models" });
    selectAll.addEventListener("change", () => {
      const visible = filteredModels();
      if (selectAll.checked) visible.forEach(m => mv.selected.add(m.id));
      else visible.forEach(m => mv.selected.delete(m.id));
      draw();
    });
    checkTh.append(selectAll);
    attachResizer(checkTh, "check");
    row.append(checkTh);
    for (const [key, def] of Object.entries(MODEL_SORTS)) {
      const active = mv.sort.key === key;
      const th = el("th", {
        class: "sortable" + (key === "size" ? " num" : (key === "native" || key === "verified" ? " center" : "")),
        scope: "col", tabindex: "0", title: "Sort by " + def.label,
        "aria-sort": active ? (mv.sort.dir > 0 ? "ascending" : "descending") : "none",
      });
      th.append(def.label);
      if (active) th.append(el("span", { class: "sort-mark", text: mv.sort.dir > 0 ? "▲" : "▼" }));
      const activate = () => {
        if (suppressHeaderClick) return;
        if (mv.sort.key === key) mv.sort.dir = -mv.sort.dir;
        else { mv.sort.key = key; mv.sort.dir = 1; }
        draw();
      };
      th.addEventListener("click", activate);
      th.addEventListener("keydown", e => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); activate(); }
      });
      attachResizer(th, key);
      row.append(th);
    }
    const actionsTh = el("th", { scope: "col", text: "Actions" });
    attachResizer(actionsTh, "actions");
    row.append(actionsTh);
    thead.append(row);
  }

  function buildRow(m, index) {
    const registration = m.registration === "both"
      ? badge("both — ENR native priority", "ok")
      : m.registration === "enr-native"
        ? badge("ENR native", "ok")
        : badge("Ollama", "warn");
    const routingKind = m.selected_backend === "ENR_NATIVE" ? "ok"
      : m.selected_backend === "OLLAMA_PROXY" ? "warn" : "muted";
    const routing = el("span", { title: m.routing_reason || "" },
      badge(m.selected_backend || "—", routingKind));
    const ready = el("span", { title: m.native_readiness_reason || "" },
      m.native_ready ? badge("ready", "ok") : badge("no", "muted"));
    const startBtn = (m.enr_registered || m.loaded)
      ? (m.loaded
          ? el("button", { class: "btn small", text: "Stop", onclick: () => stopModel(m.id) })
          : el("button", { class: "btn small primary", text: "Start", onclick: () => startModel(m.id) }))
      : el("span", { class: "role-muted", text: "via Ollama" });

    const row = el("tr");
    row.dataset.modelId = m.id;
    if (mv.selected.has(m.id)) row.classList.add("selected");
    row.append(el("td", { class: "row-num", text: String(index + 1) }));

    const cb = el("input", { type: "checkbox", "aria-label": "Select " + m.id });
    cb.checked = mv.selected.has(m.id);
    cb.addEventListener("change", () => {
      if (cb.checked) mv.selected.add(m.id);
      else mv.selected.delete(m.id);
      row.classList.toggle("selected", cb.checked);
      updateBulkBar();
      updateSelectAll();
    });
    row.append(el("td", { class: "col-check" }, cb));

    row.append(el("td", { class: "cell-name-cell", title: m.id },
      el("span", { class: "cell-name", text: m.id })));
    row.append(el("td", {}, stateBadge(m.loaded, m.state)));
    row.append(el("td", {}, registration));
    row.append(el("td", { class: "cell-ellipsis", title: m.source || "" }, m.source || "—"));
    row.append(el("td", {}, (m.architecture || "—") + " / " + (m.quantization || "—")));
    row.append(el("td", {}, routing));
    row.append(el("td", { class: "center" }, ready));
    row.append(el("td", { class: "num" }, fmtBytes(m.size_bytes)));
    row.append(el("td", { class: "center" }, m.verified ? badge("yes", "ok") : badge("no", "muted")));
    row.append(el("td", { class: "actions" },
      el("div", { class: "action-group" },
        startBtn,
        el("button", { class: "btn small", text: "Details", onclick: () => showModelDetails(m.id) }),
        el("button", { class: "btn small", text: "Test", onclick: () => openTestDialog(m) }),
        el("button", { class: "btn small", text: "Verify", onclick: () => verifyModel(m.id) }),
        m.enr_registered
          ? el("button", { class: "btn small", text: "To Ollama", onclick: () => exportToOllama(m.id) })
          : "",
        el("button", { class: "btn small danger", text: "Remove", onclick: () => removeModel(m.id) }),
      ),
    ));
    return row;
  }

  function draw() {
    buildHeader();
    tbody.innerHTML = "";
    const all = state.models.length;
    const visible = sortedModels(filteredModels());
    for (let i = 0; i < visible.length; i++) {
      tbody.append(buildRow(visible[i], i));
    }
    if (!visible.length) {
      const tr = el("tr");
      tr.append(el("td", { colspan: "12", class: "empty-filtered",
        text: "No models match the current filters." }));
      tbody.append(tr);
    }
    summary.textContent = "Showing " + visible.length + " of " + all + " models";
    updateSelectAll();
    updateBulkBar();
  }

  queryInput.addEventListener("input", () => { mv.query = queryInput.value; draw(); });
  statusSel.addEventListener("change", () => { mv.status = statusSel.value; draw(); });
  registrationSel.addEventListener("change", () => { mv.registration = registrationSel.value; draw(); });
  sourceSel.addEventListener("change", () => { mv.source = sourceSel.value; draw(); });
  verifiedSel.addEventListener("change", () => { mv.verified = verifiedSel.value; draw(); });

  draw();
}

// ---- bulk operations on selected models ----

// Single backend bulk request (not a client-side loop). Returns the summary.
async function bulkApi(operation, ids, force) {
  const res = await api("/api/v1/models/bulk", { body: { operation, models: ids, force: !!force } });
  const selected = res.selected ?? ids.length;
  const okN = res.successful ?? 0, failN = res.failed ?? 0, skipN = res.skipped ?? 0;
  const summary = "Bulk " + operation + ": " + selected + " selected, " + okN + " ok, " + failN + " failed, " + skipN + " skipped";
  const fails = (res.models || []).filter(m => m.status === "FAILED");
  const skips = (res.models || []).filter(m => m.status === "SKIPPED");
  let msg = summary;
  if (fails.length) msg += " — " + fails.slice(0, 4).map(m => m.model + ": " + (m.reason || m.status)).join("; ");
  if (skips.length) msg += " — skipped " + skips.slice(0, 4).map(m => m.model + ": " + (m.reason || m.status)).join("; ");
  if (res.released_vram_bytes) msg += " — released VRAM " + fmtBytes(res.released_vram_bytes);
  toast(msg, failN ? "err" : "ok");
  render();
  return res;
}

// Confirmation dialog with three distinct consequences (force unload / unregister / delete).
function bulkRemoveDialog(ids, scopeLabel) {
  if (!ids.length) { toast("No models in scope", "err"); return; }
  openModal("Bulk actions — " + scopeLabel + " (" + ids.length + " models)", (body) => {
    body.append(
      el("p", { text: "Choose what to do with the " + ids.length + " models in this scope. Removing unloads running models, deletes ENR/Ollama registrations and deletes artifacts from their owning storage; unregistering keeps the files on disk." }),
      el("button", { class: "btn", text: "Force unload all", onclick: () => { closeModal(); bulkApi("unload", ids, true); } }),
      el("button", { class: "btn", text: "Unregister all (keep files)", onclick: () => { closeModal(); bulkApi("unregister", ids, true); } }),
      el("button", { class: "btn danger", text: "Remove all selected (unload + delete)", onclick: () => { closeModal(); bulkApi("delete", ids, true); } }),
    );
  });
}



async function bulkStartModels() {
  const mv = modelsViewState();
  const targets = [...mv.selected].map(id => state.models.find(m => m.id === id))
    .filter(m => m && m.enr_registered && !m.loaded);
  if (!targets.length) {
    toast("No selected ENR-registered models can be started", "err");
    return;
  }
  let ok = 0; const failed = [];
  for (const m of targets) {
    try {
      await api("/api/v1/models/start", { body: { id: m.id, backend: "" } });
      ok++;
    } catch (e) { failed.push(m.id); }
  }
  toast("Started " + ok + "/" + targets.length
    + (failed.length ? " (" + failed.length + " failed)" : ""), failed.length ? "err" : "ok");
  render();
}

async function bulkStopModels() {
  const mv = modelsViewState();
  const ids = [...mv.selected].map(id => state.models.find(m => m.id === id))
    .filter(m => m && m.loaded).map(m => m.id);
  if (!ids.length) {
    toast("No selected running models to stop", "err");
    return;
  }
  await bulkApi("unload", ids, true);
}

async function bulkVerifyModels() {
  const mv = modelsViewState();
  const ids = [...mv.selected];
  if (!ids.length) return;
  let verified = 0; const failed = [];
  for (const id of ids) {
    try {
      const d = await api("/api/v1/catalog/verify", { body: { id } });
      if (d.verified) verified++; else failed.push(id);
    } catch (e) { failed.push(id); }
  }
  toast("Verified " + verified + "/" + ids.length
    + (failed.length ? " (" + failed.length + " failed)" : ""), failed.length ? "err" : "ok");
  render();
}

async function bulkRemoveModels() {
  const mv = modelsViewState();
  bulkRemoveDialog([...mv.selected], "selection");
}

async function bulkRemoveAll() {
  bulkRemoveDialog(filteredModels().map(m => m.id), "all filtered models");
}

// ------------------------------------------------------------ model testing
function openTestDialog(model) {
  openModal("Test model — " + model.id, (body) => {
    body.append(
      el("label", { text: "System prompt (optional)" }),
      el("textarea", { id: "test-sys", rows: 2, placeholder: "Optional system prompt" }),
      el("label", { text: "Prompt" }),
      el("textarea", { id: "test-prompt", rows: 7 }),
    );
    const presetRow = el("div", { class: "toolbar plain", style: "margin-top:8px;margin-bottom:0" });
    const presetSelect = el("select");
    presetSelect.append(el("option", { value: "", text: "Predefined tests…" }));
    for (const p of TEST_PROMPTS) {
      presetSelect.append(el("option", { value: p.id, text: p.label }));
    }
    presetSelect.addEventListener("change", () => {
      const p = TEST_PROMPTS.find((x) => x.id === presetSelect.value);
      if (p) $("#test-prompt").value = p.prompt;
    });
    presetRow.append(presetSelect,
      el("button", { class: "btn small", text: "Reset prompt", onclick: () => { $("#test-prompt").value = DEFAULT_TEST_PROMPT; presetSelect.value = ""; } }));
    body.append(presetRow);

    const params = el("div", { class: "form-grid" });
    const num = (label, id, val, step, min) => {
      const box = el("div", { class: "field" });
      box.append(el("label", { text: label }),
        el("input", { type: "number", id, value: val, step, min }));
      return box;
    };
    params.append(
      num("Temperature", "test-temp", "0.7", "0.1", "0"),
      num("Max tokens", "test-max", "256", "1", "1"),
      num("Top P", "test-topp", "0.9", "0.05", "0"),
      num("Top K", "test-topk", "40", "1", "1"),
    );
    body.append(params);
    body.append(el("label", { text: "Result" }),
      el("div", { id: "test-result", class: "test-result", text: "" }),
      el("div", { id: "test-meta", class: "test-meta" }),
      el("div", { class: "toolbar plain", style: "margin-top:8px;margin-bottom:0" },
        el("button", { class: "btn small", text: "Copy response", onclick: () => copyTestResult() })));
    $("#test-prompt").value = DEFAULT_TEST_PROMPT;
  });

  const ok = $("#modal-ok");
  ok.textContent = "Run Test";
  ok.classList.add("primary");
  ok.onclick = () => runModelTest(model.id);
  const cancel = $("#modal-cancel");
  cancel.textContent = "Close";
  cancel.onclick = () => {
    if (testAbort) testAbort.abort();
    testAbort = null;
    closeModal();
  };
}

async function runModelTest(modelId) {
  const prompt = $("#test-prompt").value;
  const sys = $("#test-sys").value.trim();
  if (!prompt || !prompt.trim()) { toast("Enter a prompt", "err"); return; }
  const messages = [];
  if (sys) messages.push({ role: "system", content: sys });
  messages.push({ role: "user", content: prompt });

  const resultEl = $("#test-result");
  const metaEl = $("#test-meta");
  resultEl.textContent = "";
  metaEl.textContent = "";
  const ok = $("#modal-ok");
  const cancel = $("#modal-cancel");
  ok.disabled = true;
  ok.textContent = "Running…";
  cancel.textContent = "Cancel";
  testAbort = new AbortController();

  const started = Date.now();
  let ttft = null, full = "", tokens = 0, durMs = 0, finish = "", err = null, backendName = "", routingReason = "";
  try {
    const res = await fetch(API_BASE + "/api/v1/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({
        model: modelId,
        messages,
        stream: true,
        max_tokens: parseInt($("#test-max").value || "256", 10),
        temperature: parseFloat($("#test-temp").value || "0.7"),
        top_p: parseFloat($("#test-topp").value || "0.9"),
        top_k: parseInt($("#test-topk").value || "40", 10),
      }),
      signal: testAbort.signal,
    });
    if (!res.ok) {
      const t = await res.text();
      throw new Error("HTTP " + res.status + (t ? " — " + t.slice(0, 200) : ""));
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "", done = false;
    while (!done) {
      const { value, done: streamDone } = await reader.read();
      if (streamDone) break;
      buffer += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buffer.indexOf("\n\n")) >= 0) {
        const frame = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        for (const line of frame.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const c = JSON.parse(line.slice(5).trim());
          if (c.error) err = c.error;
          if (c.backend) backendName = c.backend;
          if (c.routing_reason) routingReason = c.routing_reason;
          if (c.content) {
            if (ttft === null) ttft = Date.now() - started;
            full += c.content;
            resultEl.textContent = full;
          }
          if (c.done) {
            done = true;
            finish = c.finish_reason || "stop";
            tokens = c.completion_tokens || 0;
            durMs = c.elapsed_ms || (Date.now() - started);
          }
        }
      }
    }
    resultEl.scrollTop = resultEl.scrollHeight;
  } catch (e) {
    if (e.name === "AbortError") { full += (full ? "\n" : "") + "(cancelled)"; resultEl.textContent = full; }
    else err = e.message;
  } finally {
    testAbort = null;
  }

  const parts = [];
  if (err) parts.push("error: " + err);
  else {
    if (finish) parts.push("finish: " + finish);
    if (ttft !== null) parts.push("TTFT: " + ttft + " ms");
    if (durMs) parts.push("duration: " + durMs + " ms");
    if (tokens) parts.push("tokens: " + tokens);
    if (tokens && durMs) parts.push("speed: " + (tokens / (durMs / 1000)).toFixed(1) + " tok/s");
    const modelRoute = await modelBackend(modelId);
    if (backendName) parts.push("backend: " + backendName + (modelRoute ? " (" + modelRoute + ")" : ""));
    else if (modelRoute) parts.push("backend: " + modelRoute);
    if (routingReason) parts.push("routing: " + routingReason);
  }
  metaEl.textContent = parts.join(" · ");

  ok.disabled = false;
  ok.textContent = "Run Again";
  cancel.textContent = "Close";
  cancel.onclick = () => {
    if (testAbort) testAbort.abort();
    testAbort = null;
    closeModal();
  };
}

async function modelBackend(id) {
  try {
    const d = await api("/api/v1/catalog/models/" + encodeURIComponent(id));
    const selected = d.selected_backend || "";
    const compute = d.backend || "";
    if (selected && compute) return selected + " · " + compute;
    return selected || compute || null;
  } catch {
    return null;
  }
}

function copyTestResult() {
  const text = ($("#test-result")?.textContent || "").trim();
  if (!text) { toast("Nothing to copy", "err"); return; }
  navigator.clipboard.writeText(text).then(
    () => toast("Response copied"),
    () => toast("Copy failed", "err"),
  );
}

// Model Manager: provider-aware acquisition. ENR Native uses the unified
// discovery/download API (workspace/models destination, native registration);
// Ollama uses the existing provider pull API only.
async function renderModelManager(main) {
  main.append(pageHead("Model Manager", "Download, list and remove models on registered providers"));
  const mm = state.modelManager;
  mm.jobs = [];
  mm.providers = [];

  const formCard = el("div", { class: "card" });
  const providerSelect = el("select");
  try {
    const data = await api("/api/v1/models/providers");
    mm.providers = (data.providers || []).filter(p => (p.capabilities || []).includes("MODEL_PULL"));
  } catch (e) {
    formCard.append(el("div", { class: "empty", text: "Providers unavailable: " + e.message }));
  }
  if (!mm.providers.some(p => p.id === "enr")) {
    mm.providers.unshift({ id: "enr", display_name: "ENR Native" });
  }
  if (!mm.providers.some(p => p.id === "ollama")) {
    mm.providers.push({ id: "ollama", display_name: "Ollama" });
  }
  for (const p of mm.providers) {
    providerSelect.append(el("option", { value: p.id, text: p.display_name + " (" + p.id + ")" }));
  }
  if (!mm.provider || !mm.providers.some(p => p.id === mm.provider)) {
    mm.provider = mm.providers.some(p => p.id === "enr") ? "enr"
      : (mm.providers.length ? mm.providers[0].id : "ollama");
  }
  providerSelect.value = mm.provider;
  if (!mm.source) mm.source = "huggingface";

  const errorBox = el("div", { class: "sub", style: "color:var(--err);min-height:18px" });
  const formFields = el("div", { class: "toolbar plain form-toolbar" });
  const previewBox = el("div", { class: "discovery-preview" });
  const credentialsNote = el("p", { class: "sub", text: "ENR downloads are stored under the configured ENR workspace models directory and registered only in the ENR native model store. Ollama models remain in Ollama storage." });
  let refreshDownloads = () => {};
  let refreshInstalled = () => {};

  function resetPreview() {
    mm.discovery = null;
    previewBox.innerHTML = "";
  }

  function field(label, input) {
    return el("div", { class: "field grow" }, el("label", { text: label }), input);
  }

  function buildEnrRequest() {
    const body = {
      source: mm.source || "huggingface",
      uri: (mm.uri || "").trim(),
      targetProvider: "enr",
    };
    if ((mm.name || "").trim()) body.name = mm.name.trim();
    if ((mm.quantization || "").trim()) body.quantization = mm.quantization.trim();
    if (mm.format) body.format = mm.format;
    if ((mm.preferredSize || "").trim()) body.preferredSize = mm.preferredSize.trim();
    if ((mm.maxSize || "").trim()) body.maxSize = mm.maxSize.trim();
    if ((mm.revision || "").trim()) body.revision = mm.revision.trim();
    if (mm.overwritePolicy) body.overwritePolicy = mm.overwritePolicy;
    if (mm.resumePolicy) body.resumePolicy = mm.resumePolicy;
    return body;
  }

  function renderDiscoveryPreview(data, onSelectVariant) {
    previewBox.innerHTML = "";
    const card = el("div", { class: "card", style: "margin-top:12px" });
    if (data.requires_selection) {
      card.append(el("h3", { text: "Variant selection required" }));
      card.append(el("p", { class: "sub", text: data.reason || "Multiple variants are available; choose one." }));
      const variants = data.variants || [];
      if (variants.length) {
        const table = el("table");
        table.append(tr(["Quantization", "Files", "Total size", "Shards", "Destination", ""], true));
        for (const v of variants) {
          table.append(tr([
            v.quantization || "—",
            String(v.file_count ?? 0),
            fmtBytes(v.total_bytes || 0),
            v.sharded ? "sharded" : "single",
            v.destination_id || "—",
            el("button", {
              class: "btn small primary", text: "Use variant",
              onclick: () => onSelectVariant && onSelectVariant(v),
            }),
          ]));
        }
        card.append(table);
      }
      previewBox.append(card);
      return;
    }
    const r = data.resolved || data;
    card.append(el("h3", { text: "Resolved artifact preview" }));
    const kv = el("dl", { class: "kv" });
    const add = (k, v) => { if (v !== undefined && v !== null && v !== "") kv.append(el("dt", { text: k }), el("dd", { text: String(v) })); };
    add("Resolved model", r.model_id);
    add("Destination", r.destination_id);
    add("Destination directory", data.destination_directory);
    add("Source", (r.source || "") + (r.source_id ? " — " + r.source_id : ""));
    add("Revision", r.revision);
    add("Architecture", r.architecture || "detected after download");
    add("Format", r.format);
    add("Quantization", r.quantization);
    add("Files", String(r.file_count ?? (r.files || []).length));
    add("Total download size", fmtBytes(r.total_bytes || 0) + " (" + String(r.total_bytes || 0) + " bytes)");
    add("Sharded", r.sharded ? "yes" : "no");
    add("Target provider", data.target_provider || "enr");
    add("Target workspace", data.target_workspace || "");
    add("Expected native adapter", r.expected_adapter || "resolved after download");
    add("Verification", r.verification ? ("sha256=" + r.verification.sha256 + ", gguf=" + r.verification.gguf + ", shards=" + r.verification.shards) : "—");
    card.append(kv);
    const files = r.files || [];
    if (files.length) {
      card.append(el("h4", { text: "Required files (" + files.length + ")" }));
      const table = el("table");
      table.append(tr(["#", "File", "Size", "Shard", "Digest"], true));
      for (const f of files) {
        table.append(tr([
          String(f.index ?? ""),
          f.file_name,
          fmtBytes(f.size_bytes || 0),
          f.shard_count > 1 ? ((f.shard_index || "?") + " of " + f.shard_count) : "single",
          (f.digest || "computed after download").slice(0, 16),
        ]));
      }
      card.append(table);
    }
    const warnings = r.warnings || data.warnings || [];
    if (warnings.length) {
      card.append(el("h4", { text: "Compatibility notes" }));
      for (const w of warnings) card.append(el("div", { class: "sub", text: "• " + w }));
    }
    if ((data.variants || []).length > 1) {
      card.append(el("p", { class: "sub", text: "Selected from " + data.variants.length + " discovered variants; change quantization/size and run Discover to review another." }));
    }
    previewBox.append(card);
  }

  function buildEnrForm() {
    const sourceSel = el("select", { "aria-label": "Source type" },
      ...[["huggingface", "Hugging Face"], ["direct", "Direct URL"], ["local", "Local path"]]
        .map(([v, t]) => el("option", { value: v, text: t })));
    sourceSel.value = mm.source || "huggingface";
    const uriInput = el("input", {
      placeholder: sourceSel.value === "huggingface"
        ? "owner/repository[:quantization] (e.g. unsloth/Qwen4-35B-A3B-GGUF)"
        : sourceSel.value === "direct" ? "https://example.org/model.gguf" : "/path/to/model.gguf or directory",
      value: mm.uri || "", style: "min-width:360px",
    });
    const nameInput = el("input", { placeholder: "optional model name", value: mm.name || "" });
    const quantInput = el("input", { placeholder: "e.g. UD-Q4_K_M", value: mm.quantization || "" });
    const formatSel = el("select");
    for (const f of ["gguf", "evo"]) formatSel.append(el("option", { value: f, text: f.toUpperCase() }));
    formatSel.value = mm.format || "gguf";
    const preferredInput = el("input", { placeholder: "e.g. 35GB", value: mm.preferredSize || "" });
    const maxInput = el("input", { placeholder: "optional max e.g. 40GB", value: mm.maxSize || "" });
    const revisionInput = el("input", { placeholder: "main", value: mm.revision || "main" });
    const overwriteSel = el("select");
    for (const [v, t] of [["fail", "Refuse existing installation"], ["replace", "Safe replace on success"]]) {
      overwriteSel.append(el("option", { value: v, text: t }));
    }
    overwriteSel.value = mm.overwritePolicy || "fail";
    const resumeSel = el("select");
    for (const [v, t] of [["resume", "Resume partial download"], ["restart", "Restart from scratch"]]) {
      resumeSel.append(el("option", { value: v, text: t }));
    }
    resumeSel.value = mm.resumePolicy || "resume";
    const discoverBtn = el("button", { class: "btn", text: "Discover" });
    const downloadBtn = el("button", { class: "btn primary", text: "Download" });

    const bindReset = (inp, key) => inp.addEventListener("input", () => {
      mm[key] = inp.value; resetPreview();
    });
    bindReset(uriInput, "uri");
    bindReset(nameInput, "name");
    bindReset(quantInput, "quantization");
    bindReset(preferredInput, "preferredSize");
    bindReset(maxInput, "maxSize");
    bindReset(revisionInput, "revision");
    formatSel.addEventListener("change", () => { mm.format = formatSel.value; resetPreview(); });
    overwriteSel.addEventListener("change", () => { mm.overwritePolicy = overwriteSel.value; resetPreview(); });
    resumeSel.addEventListener("change", () => { mm.resumePolicy = resumeSel.value; resetPreview(); });
    sourceSel.addEventListener("change", () => {
      mm.source = sourceSel.value; resetPreview();
      uriInput.placeholder = mm.source === "huggingface"
        ? "owner/repository[:quantization] (e.g. unsloth/Qwen4-35B-A3B-GGUF)"
        : mm.source === "direct" ? "https://example.org/model.gguf" : "/path/to/model.gguf or directory";
    });
    async function runDiscovery() {
      const data = await api("/api/v1/models/discover", { body: buildEnrRequest() });
      mm.discovery = data;
      renderDiscoveryPreview(data, (variant) => {
        mm.quantization = variant.quantization || "";
        quantInput.value = mm.quantization;
        discoverBtn.click();
      });
      return data;
    }
    discoverBtn.addEventListener("click", async () => {
      errorBox.textContent = "";
      discoverBtn.disabled = true;
      try {
        await runDiscovery();
      } catch (e) {
        errorBox.textContent = e.message;
      } finally {
        discoverBtn.disabled = false;
      }
    });
    downloadBtn.addEventListener("click", async () => {
      if (mm.pulling) return;
      mm.pulling = true; downloadBtn.disabled = true; errorBox.textContent = "";
      try {
        if (!mm.discovery || !mm.discovery.resolved || mm.discovery.requires_selection) {
          const preview = await runDiscovery();
          if (preview.requires_selection || !preview.resolved) {
            return;
          }
        }
        const body = buildEnrRequest();
        const job = await api("/api/v1/models/download", { body });
        mm.jobId = job.jobId || job.job_id;
        toast("Download started: " + (job.model || body.uri) + " (" + String(mm.jobId || "").slice(0, 8) + ")");
        refreshDownloads();
      } catch (e) {
        errorBox.textContent = e.message;
      } finally {
        mm.pulling = false; downloadBtn.disabled = false;
      }
    });
    formFields.innerHTML = "";
    formFields.append(
      field("Source type", sourceSel),
      field("Model URI / repository", uriInput),
      field("Model name (optional)", nameInput),
      field("Quantization / variant", quantInput),
      field("Format", formatSel),
      field("Preferred size", preferredInput),
      field("Max size", maxInput),
      field("Revision", revisionInput),
      field("Overwrite policy", overwriteSel),
      field("Resume policy", resumeSel),
      discoverBtn, downloadBtn,
    );
    resetPreview();
    errorBox.textContent = "";
  }

  function buildOllamaForm() {
    const modelInput = el("input", { placeholder: "Model identifier, e.g. qwen3-vl:30b", value: mm.pullModel || "" });
    modelInput.addEventListener("input", () => { mm.pullModel = modelInput.value; });
    const pullButton = el("button", { class: "btn primary", text: "Pull Model" });
    pullButton.addEventListener("click", async () => {
      const model = modelInput.value.trim();
      if (!model) { errorBox.textContent = "Enter a model identifier"; return; }
      if (mm.pulling) return;
      mm.pulling = true; pullButton.disabled = true; errorBox.textContent = "";
      try {
        const job = await api("/api/v1/models/providers/" + encodeURIComponent(mm.provider) + "/pull",
          { body: { model } });
        mm.jobs.unshift(job.jobId || job.job_id);
        toast("Pull started: " + model + " (" + (job.jobId || job.job_id) + ")");
        refreshDownloads();
      } catch (e) {
        errorBox.textContent = e.message;
      } finally {
        mm.pulling = false; pullButton.disabled = false;
      }
    });
    formFields.innerHTML = "";
    formFields.append(
      el("div", { class: "sub", style: "min-width:240px", text: "Source: Ollama registry (pull by model identifier). Target: Ollama-managed model storage. Hugging Face repositories are acquired through ENR Native." }),
      field("Ollama model identifier", modelInput), pullButton);
    resetPreview();
    errorBox.textContent = "";
  }

  function rebuildForm() {
    const providerMeta = (mm.providers || []).find(p => p.id === mm.provider);
    formCard.querySelector("h3").textContent = "Download Model — Target provider: "
      + (providerMeta ? (providerMeta.display_name + " (" + providerMeta.id + ")") : mm.provider);
    if (mm.provider === "enr") buildEnrForm(); else buildOllamaForm();
  }

  providerSelect.addEventListener("change", () => {
    mm.provider = providerSelect.value;
    rebuildForm();
    refreshInstalled();
  });
  formCard.append(
    el("h3", { text: "Download Model" }),
    el("div", { class: "toolbar plain form-toolbar" },
      el("div", { class: "field" }, el("label", { text: "Target provider" }), providerSelect),
      el("button", { class: "btn", text: "Refresh", onclick: () => refreshInstalled() }),
    ),
    formFields,
    errorBox,
    previewBox,
    credentialsNote,
  );
  main.append(formCard);
  rebuildForm();

  const downloadsCard = el("div", { class: "card", id: "mm-downloads-card" });
  main.append(downloadsCard);
  refreshDownloads = () => renderModelDownloads(downloadsCard);
  refreshDownloads();
  state.timers.push(setInterval(refreshDownloads, 1000));

  const installedCard = el("div", { class: "card", id: "mm-installed-card" });
  main.append(installedCard);
  refreshInstalled = () => renderInstalled(installedCard);
  refreshInstalled();
}

async function inspectDownload(jobId) {
  openModal("Download job: " + jobId, async (body) => {
    body.append(el("div", { class: "empty", text: "Loading…" }));
    try {
      const data = await api("/api/v1/models/downloads/" + encodeURIComponent(jobId));
      body.innerHTML = "";
      body.append(el("pre", { class: "mono", style: "white-space:pre-wrap;font-size:12px", text: JSON.stringify(data, null, 2) }));
    } catch (e) {
      body.innerHTML = "";
      body.append(el("div", { class: "empty", text: "Download details unavailable: " + e.message }));
    }
  });
  return null;
}

async function renderModelDownloads(card) {
  try {
    const data = await api("/api/v1/models/downloads");
    const all = data.downloads || [];
    const recent = all.slice(0, 20);
    if (!recent.length) { card.classList.add("hidden"); return; }
    card.classList.remove("hidden");
    card.innerHTML = "";
    card.append(el("h3", { text: "Download History — ENR Native and Ollama" }));
    for (const d of recent) {
      const row = el("div", { style: "margin-bottom:16px" });
      const details = d.details || {};
      const provider = d.provider || details.target_provider || "";
      const source = details.source || (provider === "ollama" ? "ollama" : "");
      const info = el("div", { class: "row" });
      const pct = d.total_bytes > 0
        ? Math.min(100, Math.round(d.completed_bytes * 100 / d.total_bytes))
        : (d.percent || null);
      const stateCls = d.status === "FAILED" ? "err" : d.status === "COMPLETED" ? "ok"
        : d.status === "CANCELLED" || d.status === "CANCEL_REQUESTED" ? "muted" : "warn";
      info.append(
        badge(provider === "enr" ? "ENR Native" : (provider === "ollama" ? "Ollama" : provider),
          provider === "enr" ? "ok" : "warn"),
        el("span", { class: "mono", text: d.model }),
        badge("source: " + (source || "—"), "muted"),
        badge("target: " + (provider || "—"), provider === "enr" ? "ok" : "warn"),
        details.quantization ? badge(details.quantization, "muted") : el("span"),
        badge(d.status, stateCls),
        details.registration_status ? badge("registration: " + details.registration_status,
          details.registration_status === "REGISTERED" ? "ok" : "muted") : el("span"),
        pct == null ? el("span", { class: "mono", text: fmtBytes(d.completed_bytes) })
          : el("span", { class: "mono", text: pct + "% (" + fmtBytes(d.completed_bytes) + " / " + fmtBytes(d.total_bytes) + ")" }),
      );
      const bar = el("div", { class: "progress" },
        el("div", { style: "width:" + (pct == null ? 0 : pct) + "%" }));
      row.append(info, bar);
      const meta = [];
      if (details.lifecycle_status) meta.push("lifecycle: " + details.lifecycle_status);
      if (details.source_id || details.uri) meta.push("source uri: " + (details.source_id || details.uri));
      if (details.revision) meta.push("revision: " + details.revision);
      if (details.target_workspace) meta.push("workspace: " + details.target_workspace);
      if (details.destination_directory) meta.push("destination: " + details.destination_directory);
      else if (provider === "ollama") meta.push("destination: Ollama-managed storage");
      if (details.current_file) meta.push("current file: " + details.current_file);
      if (details.total_files != null) meta.push("files: " + String(details.completed_files ?? 0) + " / " + String(details.total_files));
      if (details.speed_bytes_per_second > 0) meta.push("speed: " + fmtBytes(details.speed_bytes_per_second) + "/s");
      if (details.eta_seconds != null && details.eta_seconds >= 0) meta.push("ETA: " + fmtDuration(details.eta_seconds * 1000));
      if (details.verification_status) meta.push("verify: " + details.verification_status);
      if (details.architecture) meta.push("arch: " + details.architecture);
      if (details.adapter_id) meta.push("adapter: " + details.adapter_id);
      if (details.registered_id) meta.push("registered: " + details.registered_id);
      if (details.native_ready === true) meta.push("native inference ready");
      if (details.native_ready === false && details.native_readiness_reason) meta.push("not inference-ready: " + details.native_readiness_reason);
      if (meta.length) row.append(el("div", { class: "sub", text: meta.join(" · ") }));
      const layers = d.layers || [];
      if (layers.length) {
        const layerText = layers.slice(0, 8).map(l => (l.name || l.digest || "file") + " [" + (l.status || "") + "]").join(", ")
          + (layers.length > 8 ? ", …" : "");
        row.append(el("div", { class: "sub mono", style: "font-size:12px", text: layerText }));
      }
      if (d.error) row.append(el("div", { class: "sub", style: "color:var(--err)", text: d.error }));
      const actions = el("div", { class: "action-group" });
      if (!["COMPLETED", "FAILED", "CANCELLED"].includes(d.status)) {
        actions.append(el("button", {
          class: "btn small danger", text: "Cancel",
          onclick: async () => {
            try { await api("/api/v1/models/downloads/" + encodeURIComponent(d.job_id) + "/cancel", { method: "POST" }); }
            catch (e) { toast(e.message, "err"); }
          },
        }));
      }
      if (["FAILED", "CANCELLED"].includes(d.status)) {
        actions.append(el("button", {
          class: "btn small primary", text: "Retry",
          onclick: async () => {
            try {
              const next = await api("/api/v1/models/downloads/" + encodeURIComponent(d.job_id) + "/retry", { method: "POST" });
              toast("Retry started: " + (next.jobId || next.job_id));
              refreshDownloads();
            } catch (e) { toast("Retry failed: " + e.message, "err"); }
          },
        }));
        actions.append(el("button", {
          class: "btn small danger", text: "Remove incomplete",
          onclick: async () => {
            if (!confirm("Remove incomplete download job and staged temporary files for " + d.model + "?")) return;
            try {
              const res = await api("/api/v1/models/downloads/" + encodeURIComponent(d.job_id) + "/remove", { method: "POST" });
              toast("Removed incomplete download" + (res.staging_removed ? " and staged files" : ""));
              refreshDownloads();
            } catch (e) { toast("Remove failed: " + e.message, "err"); }
          },
        }));
      }
      actions.append(el("button", {
        class: "btn small", text: "Inspect",
        onclick: () => inspectDownload(d.job_id),
      }));
      if (details.registered_id) {
        actions.append(el("button", {
          class: "btn small", text: "Open installed model",
          onclick: () => showModelDetails(details.registered_id),
        }));
      }
      row.append(actions);
      card.append(row);
    }
  } catch (e) {
    card.innerHTML = "";
    card.classList.remove("hidden");
    card.append(el("h3", { text: "Download History" }),
      el("div", { class: "empty", text: "Download list unavailable: " + e.message }));
  }
}

async function renderInstalledProviderSection(container, providerId, displayName, card) {
  const section = el("div", { style: "margin-bottom:18px" });
  section.append(el("h3", { text: "Installed Models — " + displayName }));
  container.append(section);
  try {
    const data = await api("/api/v1/models/providers/" + encodeURIComponent(providerId) + "/installed");
    const models = data.models || [];
    if (!models.length) {
      section.append(el("div", { class: "empty", text: "No installed models on this provider." }));
      return;
    }
    const table = el("table");
    table.append(tr(["Provider", "Model", "Architecture / Format", "Quantization", "Size", "Digest", "Location", "Actions"], true));
    for (const m of models) {
      const det = m.details || {};
      let location = det.directory || "";
      if (!location && providerId === "enr" && det.models_root) location = det.models_root;
      if (!location && providerId === "ollama") location = "Ollama-managed storage";
      const row = tr([
        badge(providerId === "enr" ? "ENR Native" : providerId, providerId === "enr" ? "ok" : "warn"),
        el("span", { class: "mono", text: m.id }),
        (det.architecture || "—") + " / " + (det.format || "—"),
        det.quantization || "—",
        fmtBytes(m.size_bytes),
        el("span", { class: "mono", text: (m.digest || "").slice(0, 16) + ((m.digest || "").length > 16 ? "…" : "") }),
        el("span", { class: "mono", style: "font-size:12px", text: location || "—" }),
        el("button", {
          class: "btn small danger", text: "Remove",
          onclick: async () => {
            if (!confirm("Remove " + m.id + " from " + providerId + "?")) return;
            try {
              await api("/api/v1/models/providers/" + encodeURIComponent(providerId) + "/"
                + encodeURIComponent(m.id), { method: "DELETE" });
              toast("Removed " + m.id);
              renderInstalled(card);
            } catch (e) { toast(e.message, "err"); }
          },
        }),
      ]);
      table.append(row);
    }
    table.addEventListener("contextmenu", ev => {
      ev.preventDefault();
      openContextMenu(ev.clientX, ev.clientY, [
        { header: "Model Manager — " + providerId },
        { label: "CLEAN", hint: "retention", action: () => openClean("EVO_MODELS") },
        { label: "CLEAN global", hint: "all", action: () => openClean("GLOBAL") },
      ]);
    });
    section.append(table);
  } catch (e) {
    section.append(el("div", { class: "empty", text: "Installed " + displayName + " models unavailable: " + e.message }));
  }
}

async function renderInstalled(card) {
  card.innerHTML = "";
  card.append(el("h2", { text: "Installed Models", style: "margin-top:0" }));
  const body = el("div");
  card.append(body);
  await renderInstalledProviderSection(body, "enr", "ENR Native", card);
  await renderInstalledProviderSection(body, "ollama", "Ollama", card);
}

async function renderDownloads(card) {  card.innerHTML = "";
  try {
    const data = await api("/api/v1/downloads");
    const active = (data.downloads || []).filter(d => d.status === "running");
    const recent = (data.downloads || []).slice(-5).reverse();
    if (!recent.length) { card.classList.add("hidden"); return; }
    card.classList.remove("hidden");
    card.append(el("h3", { text: "Downloads" }));
    for (const d of recent) {
      const row = el("div", { style: "margin-bottom:10px" });
      const info = el("div", { class: "row" });
      const pct = d.total_bytes > 0 ? Math.min(100, Math.round(d.completed_bytes * 100 / d.total_bytes)) : null;
      info.append(
        el("span", { class: "mono", text: d.name + " — " + d.status }),
        pct == null ? el("span", { class: "mono", text: fmtBytes(d.completed_bytes) })
          : el("span", { class: "mono", text: pct + "% (" + fmtBytes(d.completed_bytes) + " / " + fmtBytes(d.total_bytes) + ")" }),
        d.status === "running" && d.status === "running"
          ? el("button", { class: "btn small danger", text: "Cancel", onclick: () => cancelDownload(d.id) })
          : el("span", { class: "spacer" }),
      );
      row.append(info);
      if (pct != null) {
        row.append(el("div", { class: "progress" }, el("div", { style: "width:" + pct + "%" })));
      }
      if (d.error) row.append(el("div", { class: "mono", style: "color:var(--err);font-size:12px", text: d.error }));
      card.append(row);
    }
  } catch { card.classList.add("hidden"); }
}

function doSearch(query) {
  if (!query.trim()) return toast("Enter a search query", "err");
  openModal("Catalog search: " + query, async (body) => {
    body.append(el("div", { class: "empty", text: "Searching…" }));
    try {
      const data = await api("/api/v1/catalog/search?q=" + encodeURIComponent(query) + "&limit=25");
      body.innerHTML = "";
      if (data.errors?.length) {
        for (const e of data.errors) body.append(el("div", { style: "color:var(--warn);font-size:12px;margin-bottom:6px", text: e }));
      }
      if (!data.models?.length) { body.append(el("div", { class: "empty", text: "No results" })); return; }
      const table = el("table");
      table.append(tr(["Model", "Source", "Description", ""], true));
      for (const m of data.models) {
        table.append(tr([
          el("span", { class: "mono", text: m.id }),
          m.source, m.description || "",
          el("button", { class: "btn small primary", text: "Pull", onclick: () => pullModel((m.source === "ollama" ? "" : "hf:") + m.id) }),
        ]));
      }
      body.append(table);
    } catch (e) { body.innerHTML = ""; body.append(el("div", { class: "empty", text: e.message })); }
  });
  $("#modal-ok").classList.add("hidden");
}

function promptPull() {
  const body = openModal("Pull model", (b) => {
    b.append(
      el("label", { text: "Model reference — NAME[:TAG] (Ollama Library) or hf:OWNER/REPO[:QUANT] (Hugging Face)" }),
      el("input", { id: "pull-ref", placeholder: "llama3.2:1b or hf:unsloth/Inkling-2-Mini-GGUF:Q4_K_M or hf:owner/repo" }),
    );
  });
  $("#modal-ok").onclick = () => pullModel($("#pull-ref").value.trim());
}

async function pullModel(ref) {
  if (!ref) return toast("Enter a model reference", "err");
  closeModal();
  try {
    const data = await api("/api/v1/catalog/pull", { body: { name: ref } });
    if (data.requires_selection) {
      return promptGgufSelection(data.model || ref, data.variants || []);
    }
    toast("Pull started: " + ref + " (id " + (data.download_id || "").slice(0, 8) + ")");
    setTimeout(render, 800);
  } catch (e) { toast("Pull failed: " + e.message, "err"); }
}

// A Hugging Face repository holds several GGUF files: let the user pick one
// rather than guessing a quantization. Re-pull with the explicit file path.
function promptGgufSelection(repo, variants) {
  let selected = variants.length ? variants[0].file : "";
  openModal("Select GGUF variant", (b) => {
    b.append(el("p", { class: "sub", text: repo + " contains " + variants.length
      + " GGUF files. Choose the file to pull:" }));
    const list = el("div", { class: "gguf-variants" });
    for (const v of variants) {
      const item = el("label", { style: "display:flex;gap:8px;align-items:center;margin:6px 0;cursor:pointer" });
      const radio = el("input", { type: "radio", name: "gguf-variant", value: v.file });
      if (v.file === selected) radio.checked = true;
      radio.addEventListener("change", () => { selected = v.file; });
      item.append(radio, el("span", {
        text: (v.quant || v.file) + "  —  " + fmtBytes(v.size_bytes || 0) + "  (" + (v.file || "") + ")"
      }));
      list.append(item);
    }
    b.append(list);
  });
  $("#modal-ok").onclick = () => {
    if (!selected) return toast("Select a variant", "err");
    pullModel("hf:" + repo + "/" + selected);
  };
}


// ---------------------------------------------------------------- Ollama model adoption
const OLLAMA_MIGRATION_STAGES = [
  "DISCOVERING", "DISCOVERED", "UNLOADING_OLLAMA", "OLLAMA_UNLOADED",
  "IMPORTING", "IMPORTED", "REGISTERING", "REGISTERED",
  "VALIDATING", "VALIDATED", "DELETING_OLLAMA", "COMPLETED",
];

function migrationStateKind(state, reached) {
  if (!state) return "muted";
  if (state.startsWith("FAILED_") || state === "ROLLBACK_REQUIRED") return "err";
  if (state === "COMPLETED") return "ok";
  if (reached) return "ok";
  return "muted";
}

function renderMigrationProgress(body, journal) {
  body.innerHTML = "";
  const state = journal.state || "";
  const failed = state.startsWith("FAILED_") || state === "ROLLBACK_REQUIRED";
  const reached = new Set();
  const history = journal.history || [];
  for (const h of history) reached.add(h.state);
  reached.add(state);

  const head = el("div", { class: "mig-head" });
  head.append(
    el("div", {}, el("span", { class: "mono", text: journal.ollama_model || "" }),
      "  ", badge(state, failed ? "err" : (state === "COMPLETED" ? "ok" : "warn"))),
    el("div", { class: "sub", text: "Mode: " + (journal.mode || "") + " · migration " + (journal.id || "") }),
  );
  body.append(head);
  const pct = Math.max(0, Math.min(100, Number(journal.progress || 0)));
  body.append(el("div", { class: "mig-progress-label", text: "Progress " + pct + "%" }));
  body.append(el("div", { class: "progress" }, el("div", { style: "width:" + pct + "%" })));
  if (journal.detail) body.append(el("div", { class: "mig-detail", text: journal.detail }));
  if (journal.error) body.append(el("div", { class: "mig-error", text: "Error: " + journal.error }));

  const stageWrap = el("div", { class: "mig-stages" });
  for (const stage of OLLAMA_MIGRATION_STAGES) {
    if (stage === "DELETING_OLLAMA" && journal.mode === "COPY_ONLY" && !reached.has(stage)) continue;
    const item = el("div", { class: "mig-stage " + migrationStateKind(stage, reached.has(stage)) });
    item.append(el("span", { class: "mig-stage-dot", text: reached.has(stage) ? "●" : "○" }),
      el("span", { class: "mono", text: stage }));
    stageWrap.append(item);
  }
  body.append(stageWrap);

  if (history.length) {
    body.append(el("h4", { text: "Stage journal" }));
    const table = el("table", { class: "mig-table" });
    table.append(tr(["Time", "State", "Detail"], true));
    for (const h of history) {
      table.append(tr([
        el("span", { class: "mono mig-time", text: h.timestamp || "" }),
        el("span", { class: "mono", text: h.state || "" }),
        h.detail || "",
      ]));
    }
    body.append(table);
  }

  const report = journal.report || {};
  const runtime = journal.runtime_validation || {};
  const compat = journal.compatibility || {};
  if (state === "COMPLETED" || failed || report.success !== undefined || Object.keys(runtime).length) {
    body.append(el("h4", { text: failed ? "Migration report (failed)" : "Migration report" }));
    const summary = [
      ["Mode", journal.mode],
      ["Ollama model", journal.ollama_model],
      ["ENR model id", journal.enr_model_id],
      ["ENR target", journal.enr_target_path],
      ["Source SHA-256", journal.source_sha256],
      ["Destination SHA-256", journal.destination_sha256],
      ["Hashes match", journal.source_sha256 && journal.source_sha256 === journal.destination_sha256 ? "yes" : "no"],
      ["Architecture / quant", (compat.architecture || "—") + " / " + (compat.quantization || "—")],
      ["Compatibility", (compat.status || "—") + " · " + (compat.execution_class || "—")],
      ["Backend / execution", (runtime.backend || "—") + " / " + (runtime.execution_path || "—")],
      ["Inference", runtime.inference_passed ? ("passed · " + runtime.generated_tokens + " tokens") : (runtime.error ? ("failed: " + runtime.error) : "not run")],
      ["Output sample", (runtime.output_text || "").slice(0, 160)],
      ["VRAM reclaimed", runtime.vram_reclaimed ? "yes" : (runtime.unload_error || "—")],
      ["Ollama deleted", journal.ollama_deleted ? "yes (exact tag)" : (journal.mode === "COPY_ONLY" ? "no (COPY_ONLY)" : "no")],
      ["Ollama retained", report.ollama_retained === true ? "yes" : (journal.ollama_deleted ? "no" : "—")],
      ["Post-delete ENR load", report.post_delete_enr_load_passed === true ? "passed" : (report.post_delete_enr_load ? "failed" : "—")],
    ];
    const table = el("table", { class: "mig-table" });
    for (const [k, v] of summary) {
      table.append(el("tr", {}, el("th", { text: k }), el("td", { class: "mono", text: String(v == null ? "—" : v) })));
    }
    body.append(table);
    if (journal.rollback && journal.rollback.attempted) {
      body.append(el("div", { class: "mig-detail", text:
        "Rollback: performed=" + (journal.rollback.performed ? "yes" : "no")
        + ", removed ENR registration=" + (journal.rollback.removed_enr_registration ? "yes" : "no")
        + ", removed staged file=" + (journal.rollback.removed_staged_file ? "yes" : "no")
        + (journal.rollback.error ? ", error=" + journal.rollback.error : "") }));
    }
  }
}

function pollMigration(id, terminalCallback) {
  let stopped = false;
  const stop = () => { stopped = true; };
  const tick = async () => {
    if (stopped || $("#modal").classList.contains("hidden")) return;
    try {
      const journal = await api("/api/v1/models/ollama/migrations/" + encodeURIComponent(id));
      const body = $("#modal-body");
      renderMigrationProgress(body, journal);
      const state = journal.state || "";
      const terminal = state === "COMPLETED" || state.startsWith("FAILED_") || state === "ROLLBACK_REQUIRED";
      if (terminal) {
        if (typeof terminalCallback === "function") terminalCallback(journal);
        return;
      }
    } catch (e) {
      const body = $("#modal-body");
      body.append(el("div", { class: "mig-error", text: "Polling failed: " + e.message }));
    }
    if (!stopped) setTimeout(tick, 600);
  };
  tick();
}

function showMigrationProgress(id, title) {
  openModal(title || "Ollama migration", (body) => {
    body.append(el("div", { class: "empty", text: "Starting migration…" }));
  });
  const wideBox = document.querySelector(".modal-box");
  if (wideBox) wideBox.classList.add("modal-wide");
  $("#modal-ok").classList.add("hidden");
  $("#modal-cancel").onclick = closeModal;
  pollMigration(id, (journal) => {
    const ok = journal.state === "COMPLETED";
    toast(ok ? "Migration completed: " + journal.ollama_model : "Migration " + journal.state + ": " + journal.ollama_model,
      ok ? "ok" : "err");
    setTimeout(() => { if (!$("#modal").classList.contains("hidden")) render(); }, 10);
  });
}

async function recoverOllamaMigration(id) {
  try {
    const entry = await api("/api/v1/models/ollama/migrations/" + encodeURIComponent(id) + "/recover", { method: "POST", body: {} });
    showMigrationProgress(entry.id || id, "Recovering Ollama migration");
  } catch (e) { toast("Recover failed: " + e.message, "err"); }
}

function promptOllamaImport() {
  let selected = "";
  let mode = "MOVE_AFTER_VERIFICATION";
  const body = openModal("Import from Ollama", async (b) => {
    b.append(el("div", { class: "empty", text: "Discovering installed Ollama models…" }));
    let data;
    try {
      data = await api("/api/v1/models/ollama");
    } catch (e) {
      b.innerHTML = "";
      b.append(el("div", { class: "mig-error", text: "Discovery failed: " + e.message }));
      return;
    }
    b.innerHTML = "";
    if (!data.available) {
      b.append(el("div", { class: "mig-error", text: "Ollama is not available at " + (data.ollama_endpoint || "configured endpoint") + ": " + (data.error || "") }));
      return;
    }
    const models = data.models || [];
    b.append(el("div", { class: "sub", text:
      "Local Ollama endpoint " + data.ollama_endpoint + ". Select a standalone GGUF model to adopt into ENR-owned storage. "
      + "Adapters, projectors and multi-component layouts are reported as unsupported and cannot be imported." }));
    if (!models.length) {
      b.append(el("div", { class: "empty", text: "No installed Ollama models found." }));
      return;
    }
    const compatBadge = (c) => {
      if (!c) return badge("—", "muted");
      if (c.supported) return badge((c.execution_class || "SUPPORTED").replace("_", " "), "ok");
      return badge(c.status || "UNSUPPORTED", "err");
    };
    const table = el("table", { class: "mig-table" });
    table.append(tr(["", "Model / tag", "Size", "Architecture", "Parameters", "Quantization", "Context", "Ollama state", "ENR registration", "Compatibility"], true));
    let firstSelectable = true;
    for (const m of models) {
      const selectable = !!m.migratable;
      const radio = el("input", { type: "radio", name: "ollama-import-model", value: m.name });
      radio.disabled = !selectable;
      if (selectable && firstSelectable) { radio.checked = true; selected = m.name; firstSelectable = false; }
      radio.addEventListener("change", () => { selected = m.name; updateOk(); });
      const compat = m.compatibility || {};
      const reg = m.enr_registered
        ? badge("ENR registered" + (m.enr_model_id && m.enr_model_id !== m.name ? " (" + m.enr_model_id + ")" : ""), "ok")
        : badge("Ollama only", "warn");
      const compatCell = el("span", { title: compat.reason || "" }, compatBadge(compat));
      const row = el("tr");
      row.append(el("td", {}, radio),
        el("td", {}, el("span", { class: "mono", text: m.name })),
        el("td", { class: "num" }, fmtBytes(m.size_bytes)),
        el("td", { text: m.architecture || "—" }),
        el("td", { text: m.parameter_size || (m.parameter_count ? String(m.parameter_count) : "—") }),
        el("td", { text: m.quantization || "—" }),
        el("td", { class: "num", text: m.context_length ? String(m.context_length) : "—" }),
        el("td", {}, badge(m.ollama_state === "running" ? "running" : "stopped", m.ollama_state === "running" ? "ok" : "muted")),
        el("td", {}, reg),
        el("td", {}, compatCell));
      if (!selectable) row.title = m.enr_registered ? "Already registered in ENR — will not be overwritten" : (compat.reason || "Not migratable");
      table.append(row);
    }
    b.append(el("div", { class: "table-scroll" }, table));

    const modeBox = el("div", { class: "mig-modes" });
    b.append(el("h4", { text: "Deletion policy" }));
    const move = el("input", { type: "radio", name: "ollama-import-mode", value: "MOVE_AFTER_VERIFICATION" });
    move.checked = true;
    const copy = el("input", { type: "radio", name: "ollama-import-mode", value: "COPY_ONLY" });
    move.addEventListener("change", () => { if (move.checked) mode = "MOVE_AFTER_VERIFICATION"; });
    copy.addEventListener("change", () => { if (copy.checked) mode = "COPY_ONLY"; });
    modeBox.append(
      el("label", { class: "mig-mode" }, move, el("span", {}, " ",
        el("strong", { text: "MOVE_AFTER_VERIFICATION (default)" }), " — import, verify SHA-256, register, run ENR inference and unload checks, then delete only the selected Ollama tag through the Ollama API.")),
      el("label", { class: "mig-mode" }, copy, el("span", {}, " ",
        el("strong", { text: "COPY_ONLY" }), " — perform the same ENR import and validation, but retain the original Ollama model.")),
    );
    b.append(modeBox);

    const confirmBox = el("div", { class: "mig-confirm" });
    const updateConfirm = () => {
      confirmBox.innerHTML = "";
      if (!selected) {
        confirmBox.append(el("div", { class: "mig-warn", text: "Select a migratable model." }));
        return;
      }
      const m = models.find((x) => x.name === selected);
      const action = mode === "MOVE_AFTER_VERIFICATION"
        ? "After successful ENR validation, delete the exact Ollama tag '" + selected + "' (other Ollama models and shared blobs are preserved by Ollama)."
        : "Keep the original Ollama model '" + selected + "'; only COPY_ONLY validation and ENR import are performed.";
      confirmBox.append(
        el("div", { class: "mig-warn", text: "Confirmation: " + action }),
        el("div", { class: "sub", text: "ENR will copy " + fmtBytes(m ? m.size_bytes : 0)
          + " into ENR-owned storage, verify source/destination SHA-256, register it, run compatibility and deterministic native inference validation, and record every stage in the migration journal." }),
      );
    };
    updateOk = function() { updateConfirm(); };
    updateConfirm();
    b.append(confirmBox);

    // Existing migration history and recovery actions.
    const historyBox = el("div", { class: "mig-history" });
    b.append(historyBox);
    try {
      const hist = await api("/api/v1/models/ollama/migrations");
      const entries = hist.migrations || [];
      historyBox.append(el("h4", { text: "Migration history and recovery" }));
      if (!entries.length) {
        historyBox.append(el("div", { class: "sub", text: "No migrations recorded yet." }));
      } else {
        const htable = el("table", { class: "mig-table" });
        htable.append(tr(["Model", "Mode", "State", "Updated", "Action"], true));
        for (const e of entries.slice(0, 8)) {
          const resumable = !(e.state === "COMPLETED" || e.state.startsWith("FAILED_") || e.state === "ROLLBACK_REQUIRED");
          const canRecover = resumable || e.state === "ROLLBACK_REQUIRED";
          htable.append(el("tr", {},
            el("td", {}, el("span", { class: "mono", text: e.ollama_model || "" })),
            el("td", { text: e.mode || "" }),
            el("td", {}, badge(e.state || "", e.state === "COMPLETED" ? "ok" : (e.state.startsWith("FAILED_") ? "err" : "warn"))),
            el("td", { class: "mono mig-time", text: e.updated_at || "" }),
            el("td", {}, canRecover
              ? el("button", { class: "btn small", text: "Recover", onclick: () => recoverOllamaMigration(e.id) })
              : el("button", { class: "btn small", text: "View", onclick: () => showMigrationProgress(e.id, "Ollama migration") }))));
        }
        historyBox.append(htable);
      }
    } catch (e) {
      historyBox.append(el("div", { class: "sub", text: "Migration history unavailable: " + e.message }));
    }
    updateOk();
  });
  const wideBox = document.querySelector(".modal-box");
  if (wideBox) wideBox.classList.add("modal-wide");
  let updateOk = () => {};
  const ok = $("#modal-ok");
  ok.textContent = "Start migration";
  ok.onclick = async () => {
    if (!selected) return toast("Select a migratable Ollama model", "err");
    const confirmText = mode === "MOVE_AFTER_VERIFICATION"
      ? "Start MOVE_AFTER_VERIFICATION migration for '" + selected + "'?\n\nENR will unload only this Ollama model, copy and verify the GGUF artifact, validate native inference, and delete the exact Ollama tag only after all validation passes. The original Ollama model is preserved on any failure."
      : "Start COPY_ONLY migration for '" + selected + "'?\n\nENR will import and validate the model but retain the original Ollama model.";
    if (!window.confirm(confirmText)) return;
    try {
      const entry = await api("/api/v1/models/ollama/import", { body: { model: selected, mode } });
      showMigrationProgress(entry.id, "Ollama migration: " + selected);
    } catch (e) { toast("Migration failed to start: " + e.message, "err"); }
  };
  // Scroll modal to top for the discovery table.
  const box = document.querySelector(".modal-box");
  if (box) box.scrollTop = 0;
}

function promptImport() {
  const body = openModal("Import GGUF/EVO model", (b) => {
    b.append(
      el("label", { text: "Local file path" }),
      el("input", { id: "import-path", placeholder: "/home/user/models/llama3.gguf" }),
      el("label", { text: "Model id (optional)" }),
      el("input", { id: "import-id", placeholder: "llama3" }),
    );
  });
  $("#modal-ok").onclick = async () => {
    try {
      const data = await api("/api/v1/catalog/import", {
        body: { path: $("#import-path").value.trim(), id: $("#import-id").value.trim() },
      });
      closeModal();
      toast("Imported: " + data.model.id);
      render();
    } catch (e) { toast("Import failed: " + e.message, "err"); }
  };
}

function promptStartModel(id) {
  const body = openModal("Start model — " + id, (b) => {
    b.append(el("label", { text: "Placement policy" }));
    const sel = el("select", { id: "start-placement" },
      ...["", "hybrid", "auto", "gpu_first", "cpu_first", "cuda", "cpu"].map(p =>
        el("option", { value: p, text: p === "" ? "runtime default" : p })));
    b.append(sel,
      el("p", { class: "sub", text: "The selected policy overrides the runtime placement policy for this model load. KV placement, budgets and context are configured in Runtime → Hybrid placement configuration." }));
  });
  $("#modal-ok").onclick = async () => {
    const backend = document.querySelector("#start-placement")?.value || "";
    closeModal();
    await startModel(id, backend);
  };
}

async function startModel(id, backend) {
  try {
    await api("/api/v1/models/start", { body: { id, backend: backend || "" } });
    toast("Started: " + id);
    render();
  } catch (e) { toast("Start failed: " + e.message, "err"); }
}

async function stopModel(id) {
  try {
    await api("/api/v1/models/stop", { body: { id } });
    toast("Stopped: " + id);
    render();
  } catch (e) { toast("Stop failed: " + e.message, "err"); }
}

async function reloadModel(id) {
  try {
    try { await api("/api/v1/models/stop", { body: { id } }); } catch { /* not loaded */ }
    await api("/api/v1/models/start", { body: { id, backend: "" } });
    toast("Reloaded: " + id);
    render();
  } catch (e) { toast("Reload failed: " + e.message, "err"); }
}

async function removeModel(id) {
  if (!confirm("Remove model '" + id + "'?\n\nIt will be unloaded and the artifact deleted. "
      + "Ollama-registered models are unloaded and deleted through Ollama; externally discovered "
      + "models are deleted from their source artifact; unrelated files are not touched.")) return;
  try {
    await api("/api/v1/catalog/models/" + encodeURIComponent(id) + "?force=true",
      { method: "DELETE" });
    toast("Removed (forced): " + id);
    render();
  } catch (e) { toast("Remove failed: " + e.message, "err"); }
}

async function verifyModel(id) {
  try {
    const data = await api("/api/v1/catalog/verify", { body: { id } });
    toast(data.verified ? id + ": artifact verified" : id + ": verification FAILED", data.verified ? "ok" : "err");
  } catch (e) { toast("Verify failed: " + e.message, "err"); }
}

async function exportToOllama(id) {
  if (!confirm("Make '" + id + "' available to the running Ollama as a secondary consumer?")) return;
  try {
    await api("/api/v1/catalog/export", { body: { id } });
    toast(id + ": now available to Ollama (ENR remains the default provider)");
  } catch (e) { toast("Export to Ollama failed: " + e.message, "err"); }
}

async function showModelDetails(id) {
  const body = openModal("Model: " + id, (b) => { b.append(el("div", { class: "empty", text: "Loading…" })); });
  try {
    const data = await api("/api/v1/catalog/models/" + encodeURIComponent(id));
    const entries = {};
    for (const [k, v] of Object.entries(data)) {
      if (typeof v !== "object") entries[k] = v;
    }
    if (data.metadata && typeof data.metadata === "object") {
      const labels = {
        architecture: "Architecture", parameter_count: "Parameters",
        context_length: "Context length", file_type: "File type",
        gguf_version: "GGUF version", tensor_count: "Tensors",
      };
      for (const [k, v] of Object.entries(data.metadata)) {
        if (v === null || v === "" || v === 0 && (k === "parameter_count" || k === "context_length")) continue;
        entries[labels[k] || k] = v;
      }
    }
    body.innerHTML = "";
    body.append(kvCard("Details", entries).firstChild);
    if (data.placement) {
      body.append(placementDetailsCard(data.placement));
    }
  } catch (e) { body.innerHTML = ""; body.append(el("div", { class: "empty", text: e.message })); }
}

async function cancelDownload(id) {
  try { await api("/api/v1/downloads/cancel", { body: { id } }); toast("Cancelled"); }
  catch (e) { toast(e.message, "err"); }
}

// ---------------------------------------------------------------- providers

async function renderProviders(main) {
  const data = await api("/api/v1/providers");
  state.providers = data.providers || [];
  main.append(pageHead("Providers",
    "Local and cloud LLM providers. API keys are stored server-side and never shown.",
    el("button", { class: "btn primary", text: "Add provider", onclick: () => promptAddProvider() })));
  const grid = el("div", { class: "grid cols-2" });
  if (!state.providers.length) {
    grid.append(el("div", { class: "card empty", text: "No providers configured yet." }));
  }
  for (const p of state.providers) {
    const card = el("div", { class: "card" });
    const head = el("div", { class: "row" });
    head.append(
      el("h3", { text: p.id + " — " + p.type, style: "margin:0;flex:1" }),
      p.enabled ? badge("enabled", "ok") : badge("disabled", "muted"),
      p.connected ? badge("connected", "ok") : badge(p.last_test_ok ? "stale" : "untested", "muted"),
    );
    card.append(head);
    const dl = el("dl", { class: "kv" });
    dl.append(
      el("dt", { text: "Name" }), el("dd", { text: p.name || "—" }),
      el("dt", { text: "Base URL" }), el("dd", { text: p.base_url || "—" }),
      el("dt", { text: "API key" }), el("dd", { text: p.api_key_configured ? "configured" : "not set" }),
      el("dt", { text: "Local" }), el("dd", { text: p.local ? "yes" : "no" }),
      el("dt", { text: "Last test" }), el("dd", { text: p.last_test_at ? new Date(p.last_test_at).toLocaleString() + " — " + (p.last_test_message || "") : "never" }),
      el("dt", { text: "Models" }), el("dd", { text: (p.models || []).slice(0, 12).join(", ") + ((p.models || []).length > 12 ? "…" : "") || "—" }),
    );
    card.append(dl);
    card.append(el("div", { class: "card-actions" },
      el("button", { class: "btn small primary", text: "Test connection", onclick: () => testProvider(p.id) }),
      el("button", { class: "btn small", text: "Refresh models", onclick: () => refreshProviderModels(p.id) }),
      el("button", { class: "btn small", text: "Edit", onclick: () => promptEditProvider(p) }),
      el("button", { class: "btn small danger", text: "Remove", onclick: () => removeProvider(p.id) }),
    ));
    grid.append(card);
  }
  main.append(grid);
}

function providerForm(b, p) {
  b.append(
    el("label", { text: "Provider id" }),
    el("input", { id: "p-id", value: p?.id || "", placeholder: "deepseek" }),
    el("label", { text: "Type" }),
    el("select", { id: "p-type" }, ...["deepseek", "openai", "anthropic", "gemini", "openai-compatible", "ollama", "llama.cpp"].map(t =>
      el("option", { value: t, text: t, ...(p?.type === t ? { selected: "true" } : {}) }))),
    el("label", { text: "Display name" }),
    el("input", { id: "p-name", value: p?.name || "", placeholder: "DeepSeek" }),
    el("label", { text: "Base URL (leave blank for the provider default)" }),
    el("input", { id: "p-url", value: p?.base_url || "", placeholder: "https://api.deepseek.com/v1" }),
    el("label", { text: "API key" }),
    el("input", { id: "p-key", type: "password", placeholder: p?.api_key_configured ? "leave blank to keep current key" : "sk-…" }),
    el("label", {}, el("input", { id: "p-enabled", type: "checkbox", style: "width:auto", ...(p?.enabled !== false ? { checked: "true" } : {}) }),
      el("span", { text: " Enabled", style: "margin-left:6px" })),
  );
}

function promptAddProvider() {
  const body = openModal("Add provider", (b) => providerForm(b));
  $("#modal-ok").onclick = async () => {
    try {
      await api("/api/v1/providers", { body: {
        id: $("#p-id").value.trim(),
        type: $("#p-type").value,
        name: $("#p-name").value.trim(),
        base_url: $("#p-url").value.trim(),
        api_key: $("#p-key").value,
        enabled: $("#p-enabled").checked,
      }});
      closeModal();
      toast("Provider added");
      render();
    } catch (e) { toast("Failed: " + e.message, "err"); }
  };
}

function promptEditProvider(p) {
  const body = openModal("Edit provider: " + p.id, (b) => providerForm(b, p));
  $("#modal-ok").onclick = async () => {
    try {
      await api("/api/v1/providers/" + encodeURIComponent(p.id), { method: "PUT", body: {
        name: $("#p-name").value.trim(),
        base_url: $("#p-url").value.trim(),
        api_key: $("#p-key").value,
        enabled: $("#p-enabled").checked,
      }});
      closeModal();
      toast("Provider updated");
      render();
    } catch (e) { toast("Failed: " + e.message, "err"); }
  };
}

async function testProvider(id) {
  toast("Testing " + id + "…");
  try {
    const data = await api("/api/v1/providers/" + encodeURIComponent(id) + "/test", { body: {} });
    toast(data.ok ? (id + ": " + data.message + " (" + data.elapsed_ms + " ms)") : (id + ": " + data.message), data.ok ? "ok" : "err");
    render();
  } catch (e) { toast("Test failed: " + e.message, "err"); }
}

async function refreshProviderModels(id) {
  try {
    const data = await api("/api/v1/providers/" + encodeURIComponent(id) + "/models");
    toast(id + ": " + (data.models || []).length + " models");
    render();
  } catch (e) { toast(e.message, "err"); }
}

async function removeProvider(id) {
  if (!confirm("Remove provider '" + id + "'?")) return;
  try {
    await api("/api/v1/providers/" + encodeURIComponent(id), { method: "DELETE" });
    toast("Provider removed");
    render();
  } catch (e) { toast("Failed: " + e.message, "err"); }
}

// ---------------------------------------------------------------- runtime

async function renderRuntime(main) {
  const [status, devices, modelsData, runtimeModels, runtimeSessions, cfgSnap] = await Promise.all([
    api("/api/v1/status"),
    api("/api/v1/devices"),
    api("/api/v1/catalog/models"),
    api("/api/v1/models").catch(() => ({ models: [] })),
    api("/api/v1/sessions").catch(() => ({ sessions: [] })),
    api("/api/v1/config").catch(() => null),
  ]);
  main.append(pageHead("Runtime", "Loaded models, compute backends and resource allocation"));
  main.append(el("div", { class: "grid cols-4" },
    statCard(String(status.models_loaded || 0), "Loaded models"),
    statCard(String(status.sessions_active || 0), "Active sessions"),
    statCard(String((devices.devices || []).filter(d => d.available).length) + " / " + String((devices.devices || []).length), "Backends available"),
    statCard(status.running ? "running" : "stopped", "Runtime", status.running ? "ok" : "err"),
  ));

  const card = el("div", { class: "card" });
  card.append(el("h3", { text: "Loaded model instances" }));
  const loaded = (modelsData.models || []).filter(m => m.loaded);
  if (!loaded.length) card.append(el("div", { class: "empty", text: "No models loaded. Start a model from the Models page." }));
  else {
    const table = el("table");
    table.append(tr(["Model", "State", "Backend", "Execution", "VRAM", "Sessions", "Requests", "Actions"], true));
    for (const m of loaded) {
      table.append(tr([
        el("span", { class: "mono", text: m.id }),
        stateBadge(true, m.state),
        m.backend || "—",
        m.fused ? badge("fused", "ok") : (m.execution_path || "—"),
        m.vram_bytes ? fmtBytes(m.vram_bytes) : "—",
        String(m.active_sessions || 0),
        String(m.total_requests || 0),
        el("button", { class: "btn small", text: "Stop", onclick: () => stopModel(m.id) }),
      ]));
    }
    card.append(table);
  }
  main.append(card);

  // Planned vs actual placement, KV metrics and backend counters.
  const pmCard = el("div", { class: "card" });
  pmCard.append(el("h3", { text: "Placement, KV cache and runtime metrics (planned vs actual)" }));
  const pmModels = (runtimeModels.models || []);
  const kvByModel = new Map();
  for (const s of (runtimeSessions.sessions || [])) {
    const kv = s.kv || {};
    const cur = kvByModel.get(s.model) || { gpu: 0, host: 0, alloc: 0, count: 0, gpuLayers: 0, hostLayers: 0 };
    cur.gpu += Number(kv.gpu_bytes || 0);
    cur.host += Number(kv.host_bytes || 0);
    cur.alloc += Number(kv.allocated_bytes || 0);
    cur.gpuLayers += Number(kv.gpu_layers || 0);
    cur.hostLayers += Number(kv.host_layers || 0);
    cur.count += 1;
    kvByModel.set(s.model, cur);
  }
  if (!pmModels.length) {
    pmCard.append(el("div", { class: "empty", text: "No loaded native models." }));
  } else {
    const pmTable = el("table");
    pmTable.append(tr(["Model", "Planned class / policy", "Planned KV", "Actual KV bytes (GPU / host)",
      "CPU / GPU resident ops", "Expert cache hits / misses / evict", "H2D / D2H bytes", "Alloc failures"], true));
    for (const m of pmModels) {
      const plan = m.planned || {};
      const act = m.actual || {};
      const bm = act.backend_metrics || {};
      const c = bm.counters || {};
      const gm = bm.gpu_backend_metrics || {};
      const mkv = kvByModel.get(m.id) || { gpu: 0, host: 0 };
      pmTable.append(tr([
        el("span", { class: "mono", text: m.id }),
        (plan.execution_class || "—") + " / " + (plan.policy || "—"),
        (plan.kv_placement || "—") + " · " + (plan.kv_gpu_layers != null ? (plan.kv_gpu_layers + " GPU layers") : "—"),
        fmtBytes(mkv.gpu) + " / " + fmtBytes(mkv.host),
        (c.cpu_host_resident_quantized_ops ?? 0) + " / " + (c.gpu_resident_quantized_ops ?? 0),
        (gm.quantized_weight_cache_hits ?? 0) + " / " + (gm.quantized_weight_cache_misses ?? 0) + " / " + (gm.quantized_weight_cache_evictions ?? 0),
        fmtBytes(gm.host_to_device_bytes) + " / " + fmtBytes(gm.device_to_host_bytes),
        String(gm.allocation_failures ?? 0),
      ]));
    }
    pmCard.append(pmTable);
  }
  main.append(pmCard);

  const kvCardEl = el("div", { class: "card" });
  kvCardEl.append(el("h3", { text: "Live session KV cache" }));
  const sessions = runtimeSessions.sessions || [];
  if (!sessions.length) kvCardEl.append(el("div", { class: "empty", text: "No live sessions." }));
  else {
    const st = el("table");
    st.append(tr(["Session", "Model", "Requested", "Actual", "GPU layers", "Host layers", "GPU bytes", "Host bytes", "Allocated bytes"], true));
    for (const s of sessions) {
      const kv = s.kv || {};
      st.append(tr([
        el("span", { class: "mono", text: (s.id || "").slice(0, 8) }),
        s.model || "—",
        kv.requested_placement || "—",
        kv.placement || "—",
        String(kv.gpu_layers ?? 0),
        String(kv.host_layers ?? 0),
        fmtBytes(kv.gpu_bytes), fmtBytes(kv.host_bytes), fmtBytes(kv.allocated_bytes),
      ]));
    }
    kvCardEl.append(st);
  }
  main.append(kvCardEl);

  // Hybrid/placement configuration form.
  if (cfgSnap) {
    const configCard = el("div", { class: "card" });
    configCard.append(el("h3", { text: "Hybrid placement configuration" }));
    const effective = cfgSnap.effective || cfgSnap;
    const rt = (effective.runtime) || {};
    const draft = JSON.parse(JSON.stringify(cfgSnap));
    for (const k of ["defaults", "effective", "diagnostics", "validation", "configDirectory", "configFile"]) delete draft[k];
    if (!draft.runtime) draft.runtime = {};
    const form = el("div", { class: "grid cols-2" });
    const mkField = (label, input) => el("div", { class: "field" }, el("label", { text: label }), input);
    const mkSelect = (key, values) => {
      const sel = el("select");
      for (const v of values) sel.append(el("option", { value: v, text: v }));
      sel.value = rt[key] || (draft.runtime && draft.runtime[key]) || values[0];
      sel.addEventListener("change", () => { draft.runtime[key] = sel.value; });
      return sel;
    };
    const mkNum = (key, value) => {
      const inp = el("input", { type: "number", min: "0", step: "1" });
      inp.value = String(rt[key] ?? value ?? 0);
      inp.addEventListener("input", () => { draft.runtime[key] = Number(inp.value) || 0; });
      return inp;
    };
    form.append(
      mkField("Placement policy", mkSelect("placementPolicy", ["cuda", "cpu", "auto", "hybrid", "gpu_first", "cpu_first"])),
      mkField("KV placement", mkSelect("kvPlacement", ["auto", "host", "gpu", "hybrid"])),
      mkField("GPU reserve bytes", mkNum("gpuReserveBytes", 512 * 1024 * 1024)),
      mkField("GPU budget bytes (0 = actual free)", mkNum("gpuBudgetBytes", 0)),
      mkField("Expert cache bytes", mkNum("expertCacheBytes", 4 * 1024 * 1024 * 1024)),
      mkField("Hybrid context tokens (0 = default)", mkNum("hybridContextTokens", 0)),
      mkField("Hybrid batch size (0 = default)", mkNum("hybridBatchSize", 0)),
    );
    const saveBtn = el("button", { class: "btn primary", text: "Save placement configuration" });
    saveBtn.addEventListener("click", async () => {
      try {
        const res = await api("/api/v1/config/save", {
          body: { configuration: draft, expectedRevision: draft.revision != null ? draft.revision : -1 },
        });
        if (!res.saved) {
          toast("Configuration rejected: " + JSON.stringify(res.validation || res), "err");
          return;
        }
        toast("Placement configuration saved (applies to subsequent model loads)");
        render();
      } catch (e) { toast("Save failed: " + e.message, "err"); }
    });
    configCard.append(form, el("div", { class: "toolbar" }, saveBtn,
      el("span", { class: "sub", text: "Policy, budgets, expert cache, KV placement and context/batch are persisted through the ENR configuration authority." })));
    main.append(configCard);
  }

  const devCard = el("div", { class: "card" });
  devCard.append(el("h3", { text: "Compute devices" }));
  if (!devices.devices?.length) devCard.append(el("div", { class: "empty", text: "No devices reported." }));
  else {
    const table = el("table");
    table.append(tr(["Type", "Index", "Name", "Memory total", "Memory free", "Available", "Driver"], true));
    for (const d of devices.devices) {
      table.append(tr([
        el("span", { class: "mono", text: d.type }),
        String(d.index), d.name || "—",
        fmtBytes(d.total_memory_bytes), fmtBytes(d.free_memory_bytes),
        d.available ? badge("yes", "ok") : badge("no", "err"),
        d.driver_version || "—",
      ]));
    }
    devCard.append(table);
  }
  main.append(devCard);
}

// ---------------------------------------------------------------- playground

async function renderPlayground(main) {
  try {
    const data = await api("/v1/models");
    state.routable = (data.data || []).map(m => m.id);
  } catch { state.routable = state.models.map(m => m.id); }
  main.append(pageHead("Playground", "Interactive chat with streaming. Compare two models side by side."));
  const controls = el("div", { class: "toolbar playground-controls" });
  const modelSelect = el("select", { id: "chat-model" },
    ...(state.routable.length ? state.routable.map(m => el("option", { value: m, text: m }))
      : [el("option", { value: "", text: "no models available" })]));
  if (!state.routable.length) modelSelect.disabled = true;
  const temp = el("input", { id: "chat-temp", type: "number", step: "0.1", min: "0", max: "2", value: "0.7", style: "width:96px", title: "temperature" });
  const maxTokens = el("input", { id: "chat-max", type: "number", min: "1", value: "256", style: "width:104px", title: "max tokens" });
  controls.append(
    el("div", { class: "field grow" }, el("label", { text: "Model" }), modelSelect),
    el("div", { class: "field" }, el("label", { text: "Temperature" }), temp),
    el("div", { class: "field" }, el("label", { text: "Max tokens" }), maxTokens),
  );
  main.append(controls);

  const chatBox = chatPanel("chat", state.chat);
  main.append(chatBox);

  const cmp = el("div", { class: "card", style: "margin-top:16px" });
  cmp.append(el("h3", { text: "Model comparison" }));
  const cmpModels = el("div", { class: "compare", style: "margin-bottom:10px" },
    modelPicker("cmp-a", state.compare.a),
    modelPicker("cmp-b", state.compare.b),
  );
  cmp.append(cmpModels);
  const cmpBtn = el("div", { class: "row", style: "margin-top:8px" },
    el("input", { id: "cmp-prompt", placeholder: "Prompt for both models…" }),
    el("button", { class: "btn primary", text: "Compare", onclick: runCompare }),
  );
  cmp.append(cmpBtn);
  const cmpResults = el("div", { class: "compare", style: "margin-top:10px" },
    chatPanel("cmp-res-a", state.compare.a, true),
    chatPanel("cmp-res-b", state.compare.b, true),
  );
  cmp.append(cmpResults);
  main.append(cmp);
}

function modelPicker(id, slot) {
  const select = el("select", { id },
    ...(state.routable.length ? state.routable.map(m => el("option", { value: m, text: m }))
      : [el("option", { value: "", text: "no models" })]));
  select.value = slot.model;
  select.addEventListener("change", () => { slot.model = select.value; });
  return select;
}

function chatPanel(id, slot, readOnly = false) {
  const box = el("div", { class: "card" });
  const messages = el("div", { class: "messages", id: id + "-messages", style: "height:260px" });
  box.append(messages);
  if (!readOnly) {
    const input = el("div", { class: "chat-input" },
      el("textarea", { id: id + "-input", placeholder: "Type a message…", rows: "2" }),
      el("button", { class: "btn primary", text: "Send", style: "max-width:110px", onclick: () => sendChat(id, slot) }),
    );
    box.append(input);
    $("#" + id + "-input", box).addEventListener("keydown", e => {
      if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendChat(id, slot); }
    });
  }
  return box;
}

function appendMsg(id, role, text, meta) {
  const box = $("#" + id + "-messages");
  const msg = el("div", { class: "msg " + role }, el("span", { text }));
  if (meta) msg.append(el("div", { class: "meta", text: meta }));
  box.append(msg);
  box.scrollTop = box.scrollHeight;
  return msg;
}

async function sendChat(id, slot) {
  const input = $("#" + id + "-input");
  const text = input.value.trim();
  if (!text || slot.streaming) return;
  input.value = "";
  const model = slot.model || $("#chat-model")?.value || state.routable[0];
  if (!model) return toast("No model selected", "err");
  slot.messages.push({ role: "user", content: text });
  appendMsg(id, "user", text);
  appendMsg(id, "assistant", "");
  const out = $("#" + id + "-messages").lastChild;
  slot.streaming = true;
  const started = Date.now();
  let backendName = "", routingReason = "";
  try {
    const res = await fetch(API_BASE + "/api/v1/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders() },
      body: JSON.stringify({
        model,
        messages: slot.messages,
        stream: true,
        max_tokens: parseInt($("#chat-max")?.value || "256", 10),
        temperature: parseFloat($("#chat-temp")?.value || "0.7"),
      }),
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "", full = "", done = false;
    while (!done) {
      const { value, done: streamDone } = await reader.read();
      if (streamDone) break;
      buffer += decoder.decode(value, { stream: true });
      let idx;
      while ((idx = buffer.indexOf("\n\n")) >= 0) {
        const frame = buffer.slice(0, idx);
        buffer = buffer.slice(idx + 2);
        for (const line of frame.split("\n")) {
          if (!line.startsWith("data:")) continue;
          const chunk = JSON.parse(line.slice(5).trim());
          if (chunk.content) { full += chunk.content; out.firstChild.textContent = full; }
          if (chunk.backend) backendName = chunk.backend;
          if (chunk.routing_reason) routingReason = chunk.routing_reason;
          if (chunk.done) {
            done = true;
            out.append(el("div", { class: "meta", text: (backendName ? backendName + " · " : "")
              + (chunk.finish_reason || "stop") + " · "
              + (chunk.prompt_tokens || 0) + "→" + (chunk.completion_tokens || 0) + " tok · "
              + (Date.now() - started) + " ms" }));
          }
          if (chunk.error) out.append(el("div", { class: "meta", text: "error: " + chunk.error }));
        }
      }
    }
    slot.messages.push({ role: "assistant", content: full });
    out.scrollIntoView({ behavior: "smooth" });
  } catch (e) {
    out.firstChild.textContent = "(error: " + e.message + ")";
  } finally {
    slot.streaming = false;
  }
}

async function runCompare() {
  const prompt = $("#cmp-prompt").value.trim();
  if (!prompt) return toast("Enter a prompt", "err");
  const a = state.compare.a.model || state.routable[0];
  const b = state.compare.b.model || state.routable[0];
  if (!a || !b) return toast("Select two models", "err");
  const am = $("#cmp-res-a-messages"), bm = $("#cmp-res-b-messages");
  am.innerHTML = ""; bm.innerHTML = "";
  appendMsg("cmp-res-a", "user", prompt, a);
  appendMsg("cmp-res-b", "user", prompt, b);
  await Promise.all([streamOnce(a, prompt, "cmp-res-a"), streamOnce(b, prompt, "cmp-res-b")]);
}

async function streamOnce(model, prompt, id) {
  const started = Date.now();
  let full = "", meta = "", backendName = "", routingReason = "";
  const res = await fetch(API_BASE + "/api/v1/chat", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: JSON.stringify({ model, messages: [{ role: "user", content: prompt }], stream: true, max_tokens: 256 }),
  });
  if (!res.ok) { appendMsg(id, "assistant", "HTTP " + res.status); return; }
  appendMsg(id, "assistant", "");
  const out = $("#" + id + "-messages").lastChild;
  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "", done = false;
  while (!done) {
    const { value, done: streamDone } = await reader.read();
    if (streamDone) break;
    buffer += decoder.decode(value, { stream: true });
    let idx;
    while ((idx = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, idx);
      buffer = buffer.slice(idx + 2);
      for (const line of frame.split("\n")) {
        if (!line.startsWith("data:")) continue;
        const chunk = JSON.parse(line.slice(5).trim());
        if (chunk.content) { full += chunk.content; out.firstChild.textContent = full; }
        if (chunk.backend) backendName = chunk.backend;
        if (chunk.routing_reason) routingReason = chunk.routing_reason;
        if (chunk.done) { done = true; meta = (backendName ? backendName + " · " : "") + (chunk.finish_reason || "stop") + " · " + (Date.now() - started) + " ms"; }
        if (chunk.error) meta = "error: " + chunk.error;
      }
    }
  }
  out.append(el("div", { class: "meta", text: meta }));
}

// ---------------------------------------------------------------- diagnostics

async function renderDiagnostics(main) {
  main.append(pageHead("Diagnostics", "System, runtime and provider state — genuine values only"));
  const tabs = el("div", { class: "tabs" },
    el("button", { class: "btn active", text: "Logs", onclick: (e) => diagTab("logs", e.target) }),
    el("button", { class: "btn", text: "System", onclick: (e) => diagTab("system", e.target) }),
    el("button", { class: "btn", text: "API endpoints", onclick: (e) => diagTab("api", e.target) }),
  );
  main.append(tabs);
  const container = el("div", { id: "diag-body" });
  main.append(container);
  diagTab("logs", $(".tabs .btn.active"));
}

function diagTab(tab, btn) {
  document.querySelectorAll(".tabs .btn").forEach(b => b.classList.remove("active"));
  btn.classList.add("active");
  const container = $("#diag-body");
  container.innerHTML = "";
  state.timers.forEach(clearInterval);
  state.timers = [];
  if (tab === "logs") {
    const logs = el("div", { class: "logs", id: "log-view" });
    container.append(logs);
    const refresh = async () => {
      try {
        const data = await api("/api/v1/logs?source=all&tail=300");
        logs.innerHTML = "";
        for (const line of data.logs || []) {
          logs.append(el("div", { class: "log-line" },
            el("span", { class: "lvl " + line.level, text: line.level.padEnd(7) }),
            el("span", { class: "mono", text: new Date(line.timestamp_ms).toLocaleTimeString() + " " }),
            el("span", { text: "[" + line.logger + "] " + line.message })));
        }
        logs.scrollTop = logs.scrollHeight;
      } catch { /* auth or transient */ }
    };
    refresh();
    state.timers.push(setInterval(refresh, 3000));
  } else if (tab === "system") {
    (async () => {
      try {
        const data = await api("/api/v1/diagnostics");
        container.append(el("div", { class: "grid cols-2" },
          kvCard("Health", { status: data.health?.status, checks: (data.health_checks || []).join("; ") || "none" }),
          kvCard("Runtime status", {
            running: data.status?.running,
            uptime: fmtDuration(data.status?.uptime_ms),
            requests: data.status?.total_requests,
            tokens: data.status?.total_generated_tokens,
            "tokens/sec": data.status?.tokens_per_second,
          }),
          kvCard("CPU", data.hardware?.cpu || {}),
          kvCard("RAM", data.hardware?.ram || {}),
        ));
        const gpus = data.hardware?.gpus || [];
        if (gpus.length) container.append(el("div", { class: "grid cols-2" }, ...gpus.map(g => kvCard("GPU " + g.index, g))));
      } catch (e) { container.append(el("div", { class: "empty", text: e.message })); }
    })();
  } else if (tab === "api") {
    (async () => {
      const endpoints = [
        ["GET  /api/v1/health", "/api/v1/health"],
        ["GET  /api/v1/status", "/api/v1/status"],
        ["GET  /api/v1/devices", "/api/v1/devices"],
        ["GET  /api/v1/metrics", "/api/v1/metrics"],
        ["GET  /api/tags", "/api/tags"],
        ["GET  /api/version", "/api/version"],
        ["GET  /api/ps", "/api/ps"],
        ["GET  /v1/models", "/v1/models"],
        ["GET  /api/v1/catalog/models", "/api/v1/catalog/models"],
        ["GET  /api/v1/downloads", "/api/v1/downloads"],
        ["GET  /api/v1/providers", "/api/v1/providers"],
        ["GET  /api/v1/dashboard", "/api/v1/dashboard"],
        ["GET  /", "/api/wcc/info"],
      ];
      const table = el("table");
      table.append(tr(["Endpoint", "Description", "Status"], true));
      for (const [desc, path] of endpoints) {
        const row = tr([el("span", { class: "mono", text: desc }), "", "…"]);
        table.append(row);
        api(path).then(() => {
          row.cells[1].textContent = "—";
          row.cells[2].innerHTML = "";
          row.cells[2].append(badge("200 OK", "ok"));
        }).catch(e => {
          row.cells[2].innerHTML = "";
          row.cells[2].append(badge(String(e.message).slice(0, 60), "err"));
        });
      }
      container.append(el("div", { class: "card" }, table));
    })();
  }
}

// ---------------------------------------------------------------- CLEAN

const CLEAN_SCOPES = ["GLOBAL", "SETTINGS", "SESSIONS_CHATS", "PROJECTS", "REPOSITORIES", "EVO_MODELS"];

function openClean(scope) {
  closeContextMenu();
  state.clean.scope = scope || "GLOBAL";
  state.clean.preview = null;
  state.clean.result = null;
  state.page = "clean";
  if (location.hash !== "#clean") location.hash = "#clean";
  render();
}

function cleanActionBadge(action) {
  const kind = action === "DELETE" ? "err"
    : action === "BLOCK" ? "warn"
    : action === "EXCLUDE" ? "muted" : "ok";
  return badge(action, kind);
}

async function renderClean(main) {
  const clean = state.clean;
  main.append(pageHead("CLEAN",
    "Unified retention and safe cleanup for ENR-owned settings, models, caches and runtime resources"));

  const scopeCard = el("div", { class: "card" });
  const scopeSelect = el("select", { "aria-label": "CLEAN scope" });
  for (const scope of CLEAN_SCOPES) scopeSelect.append(el("option", { value: scope, text: scope }));
  scopeSelect.value = clear_safeScope(clean.scope);
  scopeSelect.addEventListener("change", () => { clean.scope = scopeSelect.value; });
  const previewButton = el("button", {
    class: "btn primary", text: "Preview CLEAN",
    onclick: async () => {
      try {
        clean.preview = await api("/api/v1/clean/preview", { body: { scope: clean.scope } });
        clean.result = null;
        toast("CLEAN preview ready — nothing has been deleted");
        render();
      } catch (e) { toast("Preview failed: " + e.message, "err"); }
    },
  });
  scopeCard.append(
    el("h3", { text: "CLEAN scope" }),
    el("div", { class: "toolbar plain" },
      el("div", { class: "field" }, el("label", { text: "Scope" }), scopeSelect),
      previewButton,
      el("span", { class: "spacer" }),
      el("button", { class: "btn", text: "Refresh manifests", onclick: () => render() }),
    ),
    el("div", { class: "sub", text: "Preview is read-only and persisted as a manifest. Settings retention keeps the 10 newest entries per sub-category "
      + "(updatedAt/updated_at, fallback createdAt/created_at else 0). Changes are applied only after explicit confirmation. "
      + "Caches are included in GLOBAL scope." }),
  );
  main.append(scopeCard);

  if (clean.preview) {
    const p = clean.preview;
    const card = el("div", { class: "card data-card" });
    const totals = { retained: 0, toDelete: 0, blocked: 0, excluded: 0 };
    for (const c of p.categories || []) {
      totals.retained += c.retained || 0;
      totals.toDelete += c.to_delete != null ? c.to_delete : (c.toDelete || 0);
      totals.blocked += c.blocked || 0;
      totals.excluded += c.excluded || 0;
    }
    card.append(
      el("h3", { text: "Preview — " + p.scope }),
      el("div", { class: "sub" },
        el("span", { class: "mono", text: "operationId: " + p.operationId }),
        el("span", { text: " · " }),
        el("span", { class: "mono", text: "generatedAt: " + p.generatedAt }),
        el("span", { text: " · " }),
        el("span", { class: "mono", text: "settingsRetention: " + p.settingsRetention }),
        el("span", { text: " · " }),
        el("span", { class: "mono", text: "planHash: " + (p.planHash || "").slice(0, 16) }),
      ),
    );

    const catTable = el("table", { class: "data-table" });
    catTable.append(tr(["Category", "Found", "Retained", "To delete", "Blocked", "Excluded"], true));
    for (const c of p.categories || []) {
      catTable.append(tr([
        el("span", { class: "mono", text: c.category }),
        String(c.found || 0),
        String(c.retained || 0),
        String(c.toDelete != null ? c.toDelete : (c.to_delete || 0)),
        String(c.blocked || 0),
        String(c.excluded || 0),
      ]));
    }
    card.append(catTable);

    const detail = el("div", { class: "table-scroll" });
    const dTable = el("table", { class: "data-table" });
    dTable.append(tr(["Category", "Sub-category", "ID", "Location", "Size", "Updated", "Action", "Reason"], true));
    for (const c of p.categories || []) {
      for (const item of c.items || []) {
        dTable.append(tr([
          el("span", { class: "mono", text: item.category }),
          el("span", { class: "mono", text: item.subCategory || "" }),
          el("span", { class: "mono", text: item.id || "" }),
          el("span", { class: "mono", text: item.location || "" }),
          fmtBytes(item.sizeBytes),
          item.updatedAtMillis ? new Date(item.updatedAtMillis).toLocaleString() : "—",
          cleanActionBadge(item.action),
          item.reason || "",
        ]));
      }
    }
    detail.append(dTable);
    card.append(el("h4", { text: "Plan details" }), detail);

    const executeClean = async (force) => {
      const summary = (force ? "FORCE DELETE " : "") + "CLEAN operation " + p.operationId
        + " (" + p.scope + ")?\n\n"
        + "Retained: " + totals.retained + ", to delete: " + totals.toDelete
        + ", blocked: " + totals.blocked + ", excluded: " + totals.excluded
        + (force
          ? "\n\nFORCE DELETE cancels/removes blocked ENR-owned runtime sessions/obsolete models/temp files. "
            + "External/unowned/Ollama models and symlinks remain protected."
          : "\n\nThis will apply the listed deletions after live re-planning. "
            + "Active resources and external/unowned models are preserved.");
      if (!window.confirm(summary)) return;
      try {
        clean.result = await api("/api/v1/clean/execute", {
          body: { operationId: p.operationId, scope: p.scope, confirm: true, force: !!force },
        });
        clean.preview = null;
        if (p.scope === "GLOBAL" || p.scope === "EVO_MODELS") {
          try {
            const data = await api("/api/v1/catalog/models");
            state.models = data.models || [];
          } catch { /* model list refresh is best effort */ }
        }
        toast((force ? "FORCE " : "") + "CLEAN " + clean.result.status + " — manifest " + clean.result.manifestPath);
        render();
      } catch (e) { toast("CLEAN execute failed: " + e.message, "err"); }
    };
    const confirmButton = el("button", {
      class: "btn danger", text: "Confirm and Execute CLEAN",
      onclick: () => executeClean(false),
    });
    const actions = [confirmButton];
    if (totals.blocked > 0) {
      actions.push(el("button", {
        class: "btn danger", text: "FORCE DELETE blocked (" + totals.blocked + ")",
        style: "background:#b91c1c;border-color:#991b1b;margin-left:8px",
        onclick: () => executeClean(true),
      }));
      actions.push(el("span", { class: "sub", text: "Blocked items require explicit FORCE DELETE." }));
    } else {
      actions.push(el("span", { class: "sub", text: "Explicit confirmation is required before any deletion." }));
    }
    card.append(el("div", { class: "toolbar plain" }, ...actions));
    main.append(card);
  }

  if (clean.result) {
    const r = clean.result;
    const card = el("div", { class: "card data-card" });
    const kind = r.status === "COMPLETED" ? "ok" : r.status === "PARTIAL" ? "warn" : "err";
    card.append(
      el("h3", {}, "CLEAN report ", badge(r.status, kind)),
      el("div", { class: "sub" },
        el("span", { class: "mono", text: "operationId: " + r.operationId }),
        el("span", { text: " · " }),
        el("span", { class: "mono", text: "executedAt: " + r.executedAt }),
        el("span", { text: " · manifest: " }),
        el("span", { class: "mono", text: r.manifestPath })),
    );
    const table = el("div", { class: "table-scroll" });
    const t = el("table", { class: "data-table" });
    t.append(tr(["Category", "Sub-category", "ID", "Location", "Action", "Result", "Failure reason"], true));
    for (const item of r.items || []) {
      t.append(tr([
        el("span", { class: "mono", text: item.category }),
        el("span", { class: "mono", text: item.subCategory || "" }),
        el("span", { class: "mono", text: item.id || "" }),
        el("span", { class: "mono", text: item.location || "" }),
        cleanActionBadge(item.action),
        item.result || "",
        item.failureReason || "",
      ]));
    }
    table.append(t);
    card.append(table);
    main.append(card);
  }

  const manifestsCard = el("div", { class: "card data-card" });
  manifestsCard.append(el("h3", { text: "Cleanup manifests" }));
  try {
    const data = await api("/api/v1/clean/manifests");
    clean.manifests = data.manifests || [];
    if (!clean.manifests.length) {
      manifestsCard.append(el("div", { class: "empty", text: "No CLEAN manifests yet." }));
    } else {
      const table = el("table", { class: "data-table" });
      table.append(tr(["Operation ID", "Timestamp", "Scope", "Status", "Path", ""], true));
      for (const m of clean.manifests) {
        table.append(tr([
          el("span", { class: "mono", text: m.operationId || "" }),
          el("span", { class: "mono", text: m.timestamp || "" }),
          m.scope || "",
          m.status || "",
          el("span", { class: "mono", text: m.manifestPath || "" }),
          el("button", {
            class: "btn small", text: "View",
            onclick: async () => {
              try {
                const manifest = await api("/api/v1/clean/manifests/" + encodeURIComponent(m.operationId));
                openModal("CLEAN manifest — " + m.operationId, (body) => {
                  body.append(el("pre", { style: "white-space:pre-wrap;max-height:520px;overflow:auto", text: JSON.stringify(manifest, null, 2) }));
                });
                $("#modal-ok").classList.add("hidden");
              } catch (e) { toast("Manifest unavailable: " + e.message, "err"); }
            },
          }),
        ]));
      }
      manifestsCard.append(table);
    }
  } catch (e) {
    manifestsCard.append(el("div", { class: "empty", text: "Manifests unavailable: " + e.message }));
  }
  main.append(manifestsCard);
}

function clear_safeScope(scope) {
  return CLEAN_SCOPES.includes(scope) ? scope : "GLOBAL";
}

// ---------------------------------------------------------------- boot

async function boot() {
  try {
    const info = await fetch("/api/wcc/info").then(r => r.json());
    if (info.api_base_url) API_BASE = info.api_base_url;
    if (info.auth_required) $("#token-btn").classList.remove("hidden");
    if (info.auth_required && !info.auth_ok && !state.token) promptToken();
  } catch { /* server not reachable */ }
  $("#token-btn").addEventListener("click", promptToken);
  // Theme toggle: UPM design standard light/dark pair (default dark).
  (function initTheme() {
    let saved = null;
    try { saved = localStorage.getItem("enr.theme"); } catch (e) { /* ignore */ }
    if (saved === "light" || saved === "dark") {
      document.documentElement.dataset.theme = saved;
    }
    const btn = $("#theme-btn");
    if (btn) {
      btn.addEventListener("click", () => {
        const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
        document.documentElement.dataset.theme = next;
        try { localStorage.setItem("enr.theme", next); } catch (e) { /* ignore */ }
      });
    }
  })();
  setInterval(ping, 5000);
  ping();
  window.addEventListener("hashchange", () => {
    const page = location.hash.replace("#", "") || "dashboard";
    if (state.page !== page) { state.page = page; render(); }
  });
  state.page = location.hash.replace("#", "") || "dashboard";
  render();
}

async function ping() {
  const dot = $("#conn-dot");
  try {
    const res = await fetch(API_BASE + "/api/v1/health");
    dot.className = "dot " + (res.ok ? "ok" : "");
  } catch { dot.className = "dot"; }
}

document.addEventListener("DOMContentLoaded", boot);
