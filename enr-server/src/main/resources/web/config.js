/* ENR independent configuration UI (vanilla JS, no external dependencies). */
"use strict";

const cfg = {
  apiBase: "",
  token: localStorage.getItem("enr_token") || "",
  snapshot: null,
  working: null,
  clean: null,
  tab: "overview",
  validation: null,
  diagnostics: null,
  runtimeStatus: null,
  runtimeDashboard: null,
  modelSelection: null,
  profileSelection: null,
  providerTest: null,
  negotiation: null,
};

const $ = (sel, root) => (root || document).querySelector(sel);
const el = (tag, attrs = {}, ...children) => {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") node.className = v;
    else if (k === "text") node.textContent = v;
    else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
    else if (v === true) node.setAttribute(k, "");
    else if (v !== false && v != null) node.setAttribute(k, v);
  }
  for (const child of children) {
    if (child == null) continue;
    node.append(child.nodeType ? child : document.createTextNode(String(child)));
  }
  return node;
};
const deep = (v) => JSON.parse(JSON.stringify(v));
const stripDerived = (s) => {
  const c = deep(s);
  for (const k of ["defaults", "effective", "diagnostics", "validation", "configDirectory", "configFile"]) delete c[k];
  return c;
};
const human = (key) => String(key)
  .replace(/([a-z0-9])([A-Z])/g, "$1 $2")
  .replace(/[_-]+/g, " ")
  .replace(/\b\w/g, (c) => c.toUpperCase());
const isScalar = (v) => v === null || ["string", "number", "boolean"].includes(typeof v);
const isScalarArray = (v) => Array.isArray(v) && v.every(isScalar);

function getPath(obj, path) {
  let cur = obj;
  for (const p of path) {
    if (cur == null) return undefined;
    cur = cur[p];
  }
  return cur;
}
function setPath(obj, path, value) {
  let cur = obj;
  for (let i = 0; i < path.length - 1; i++) {
    const p = path[i];
    if (cur[p] == null || typeof cur[p] !== "object") cur[p] = {};
    cur = cur[p];
  }
  cur[path[path.length - 1]] = value;
}

function toast(text, kind) {
  const node = $("#cfg-toast");
  node.textContent = text;
  node.className = "cfg-toast" + (kind === "err" ? " err" : "");
  clearTimeout(toast._t);
  toast._t = setTimeout(() => node.classList.add("hidden"), 3600);
}
function banner(text, kind) {
  const node = $("#cfg-banner");
  if (!text) { node.className = "cfg-banner hidden"; return; }
  node.textContent = text;
  node.className = "cfg-banner" + (kind ? " " + kind : "");
}
function authHeaders() {
  return cfg.token ? { Authorization: "Bearer " + cfg.token } : {};
}
async function api(path, opts = {}) {
  const res = await fetch(cfg.apiBase + path, {
    method: opts.method || (opts.body ? "POST" : "GET"),
    headers: { "Content-Type": "application/json", ...authHeaders() },
    body: opts.body ? JSON.stringify(opts.body) : undefined,
  });
  const text = await res.text();
  let data = {};
  try { data = text ? JSON.parse(text) : {}; } catch { data = { raw: text }; }
  if (!res.ok) {
    const msg = data?.error?.message || data?.message || data?.raw || ("HTTP " + res.status);
    const err = new Error(msg);
    err.status = res.status;
    err.data = data;
    throw err;
  }
  return data;
}

function markDirty() {
  const dirty = JSON.stringify(cfg.working) !== JSON.stringify(cfg.clean);
  const pill = $("#cfg-dirty");
  pill.textContent = dirty ? "unsaved changes" : "saved";
  pill.className = "cfg-pill " + (dirty ? "cfg-dirty" : "cfg-clean");
  renderSide();
}
function renderSide() {
  if (!cfg.snapshot) return;
  $("#cfg-path").textContent = cfg.snapshot.configFile || "—";
  const rev = $("#cfg-rev");
  rev.textContent = "revision " + (cfg.working?.revision ?? "—");
  const life = $("#cfg-lifecycle");
  life.innerHTML = "";
  if (!cfg.working) { life.textContent = "No configuration loaded."; return; }
  const ctx = cfg.working.context || {};
  const rt = cfg.working.runtime || {};
  const gen = cfg.working.generation || {};
  const kv = el("div", { class: "cfg-kv" },
    el("span", { class: "k", text: "Active profile" }), el("span", { class: "v", text: cfg.working.activeProfile || "DEFAULT" }),
    el("span", { class: "k", text: "Default context" }), el("span", { class: "v", text: String(ctx.defaultContextTokens ?? "—") + " tok" }),
    el("span", { class: "k", text: "Output reservation" }), el("span", { class: "v", text: String(ctx.outputReservationTokens ?? "—") + " tok" }),
    el("span", { class: "k", text: "Output budget" }), el("span", { class: "v", text: String(gen.outputTokenBudget ?? "—") + " tok" }),
    el("span", { class: "k", text: "Resident model limit" }), el("span", { class: "v", text: String(rt.maxResidentModels ?? "—") }),
  );
  life.append(kv);
  const val = $("#cfg-validation");
  val.innerHTML = "";
  if (!cfg.validation) { val.textContent = "Not validated yet. Press Validate."; return; }
  val.append(el("div", { class: "cfg-muted", text: cfg.validation.valid ? "Configuration is valid" : "Configuration has validation errors" }));
  const issues = cfg.validation.issues || [];
  if (!issues.length) val.append(el("div", { class: "cfg-muted", text: "No issues reported." }));
  for (const issue of issues) {
    val.append(el("div", { class: "cfg-issue" + (issue.severity === "warning" ? " warning" : "") },
      el("strong", { text: issue.path + " (" + issue.owner + "): " }), issue.message));
  }
}

// ------------------------------------------------------------ form renderer
function renderField(parent, label, value, onChange, bool) {
  const row = el("div", { class: "cfg-field" + (bool ? " cfg-bool" : "") });
  row.append(el("label", { text: human(label) }));
  let input;
  if (typeof value === "boolean") {
    input = el("input", { type: "checkbox" });
    input.checked = value;
    input.addEventListener("change", () => onChange(input.checked));
  } else if (typeof value === "number") {
    input = el("input", { type: "number", step: "any" });
    input.value = String(value);
    input.addEventListener("input", () => {
      const n = Number(input.value);
      onChange(Number.isFinite(n) ? n : 0);
    });
  } else {
    input = el("input", { type: "text" });
    input.value = value == null ? "" : String(value);
    input.addEventListener("input", () => onChange(input.value));
  }
  row.append(input);
  parent.append(row);
}

function renderValueForm(parent, obj, path, rerender) {
  if (obj == null || typeof obj !== "object" || Array.isArray(obj)) {
    renderField(parent, path[path.length - 1] || "value", obj, (v) => {
      setPath(cfg.working, path, v);
      markDirty();
    });
    return;
  }
  for (const [key, value] of Object.entries(obj)) {
    const childPath = [...path, key];
    if (value != null && typeof value === "object" && !Array.isArray(value)) {
      const group = el("fieldset", { class: "cfg-group" });
      group.append(el("legend", { text: human(key) }));
      renderValueForm(group, value, childPath, rerender);
      parent.append(group);
    } else if (isScalarArray(value)) {
      renderField(parent, key + " (comma separated)", value.join(", "), (v) => {
        const arr = v.split(",").map((s) => s.trim()).filter((s) => s.length > 0);
        setPath(cfg.working, childPath, arr);
        markDirty();
      });
    } else if (Array.isArray(value)) {
      const group = el("fieldset", { class: "cfg-group" });
      group.append(el("legend", { text: human(key) + " (array; edit items below)" }));
      value.forEach((item, idx) => {
        if (item && typeof item === "object" && !Array.isArray(item)) {
          const sub = el("div", { class: "cfg-subgroup" });
          sub.append(el("div", { class: "cfg-subtitle", text: "Item " + (idx + 1) }));
          renderValueForm(sub, item, [...childPath, idx], rerender);
          group.append(sub);
        } else {
          renderValueForm(group, item, [...childPath, idx], rerender);
        }
      });
      parent.append(group);
    } else {
      renderField(parent, key, value, (v) => {
        setPath(cfg.working, childPath, v);
        markDirty();
      });
    }
  }
}

function section(title, help) {
  const s = el("section", { class: "cfg-section" });
  s.append(el("h2", { text: title }));
  if (help) s.append(el("p", { class: "cfg-help", text: help }));
  return s;
}

function kvTable(rows, headers) {
  const wrap = el("div", { class: "cfg-table-wrap" });
  const table = el("table", { class: "cfg-table" });
  const thead = el("thead");
  const tr = el("tr");
  for (const h of headers) tr.append(el("th", { text: h }));
  thead.append(tr);
  const tbody = el("tbody");
  for (const row of rows) {
    const r = el("tr");
    for (const cell of row) r.append(el("td", {}, cell == null ? "—" : String(cell)));
    tbody.append(r);
  }
  table.append(thead, tbody);
  wrap.append(table);
  return wrap;
}

// ------------------------------------------------------------ tabs
function renderOverview(container) {
  const s = section("Overview", "Actual runtime status, hardware, loaded models and effective values. Effective values are computed from the configuration and live runtime capabilities.");
  const diag = cfg.diagnostics || {};
  const hw = diag.hardware || {};
  const rt = cfg.working.runtime || {};
  const grid = el("div", { class: "cfg-grid" });
  const statusRows = [
    ["Active profile", cfg.working.activeProfile || "DEFAULT"],
    ["Config file", cfg.snapshot?.configFile || "—"],
    ["Revision", cfg.working.revision],
    ["Preferred backend", rt.preferredBackend],
    ["Preferred backend policy", rt.gpuAllocationPolicy],
    ["Placement policy", rt.placementPolicy],
    ["KV placement", rt.kvPlacement],
    ["GPU reserve / budget bytes", String(rt.gpuReserveBytes ?? "—") + " / " + String(rt.gpuBudgetBytes ?? "—")],
    ["Expert cache bytes", rt.expertCacheBytes],
    ["Hybrid context / batch", String(rt.hybridContextTokens ?? "—") + " / " + String(rt.hybridBatchSize ?? "—")],
    ["Concurrent requests", rt.maxConcurrentRequests],
    ["Resident model limit", rt.maxResidentModels],
    ["CPU threads", rt.cpuThreads],
    ["Runtime devices", (hw.devices || []).map((d) => d.name + " (" + Math.round((d.freeMemoryBytes || 0) / 1048576) + " MiB free)").join("; ") || "none reported"],
  ];
  const statusCard = el("div", { class: "cfg-card" });
  statusCard.append(el("h3", { text: "Runtime" }));
  const kv = el("div", { class: "cfg-kv" });
  for (const [k, v] of statusRows) {
    kv.append(el("span", { class: "k", text: k }), el("span", { class: "v", text: v == null ? "—" : String(v) }));
  }
  statusCard.append(kv);
  grid.append(statusCard);
  if (cfg.runtimeStatus) {
    const card = el("div", { class: "cfg-card" });
    card.append(el("h3", { text: "ENR runtime status" }));
    const k2 = el("div", { class: "cfg-kv" });
    for (const [k, v] of [["running", cfg.runtimeStatus.running], ["models loaded", cfg.runtimeStatus.models_loaded], ["sessions active", cfg.runtimeStatus.sessions_active], ["total requests", cfg.runtimeStatus.total_requests], ["tokens/s", cfg.runtimeStatus.tokens_per_second]]) {
      k2.append(el("span", { class: "k", text: k }), el("span", { class: "v", text: String(v ?? "—") }));
    }
    card.append(k2);
    grid.append(card);
  }
  s.append(grid);
  s.append(el("h3", { text: "Loaded model effective configuration" }));
  const models = cfg.diagnostics?.effectiveModels || cfg.snapshot?.diagnostics?.effectiveModels || [];
  if (!models.length) {
    s.append(el("p", { class: "cfg-muted", text: "No models are currently loaded. Effective negotiation can still be previewed in Context & Memory." }));
  } else {
    s.append(kvTable(models.map((m) => [
      m.model, m.status, m.requestedContext, m.effectiveContext, m.outputReservation, m.availableInputContext,
      m.maxContext, m.gpuAllocation, m.reason,
    ]), ["Model", "Status", "Requested ctx", "Effective ctx", "Output reserve", "Available input", "Model max", "GPU", "Reason"]));
  }
  const actions = el("div", { class: "cfg-toolbar" });
  actions.append(el("button", { class: "cfg-btn", text: "Refresh runtime diagnostics", onclick: refreshDiagnostics }));
  s.append(actions);
  container.append(s);
}

function ensureModelSelection() {
  const profiles = cfg.working.models?.profiles || {};
  const keys = Object.keys(profiles);
  if (!cfg.modelSelection || !keys.includes(cfg.modelSelection)) cfg.modelSelection = keys[0] || null;
  return { profiles, keys };
}
function renderModels(container) {
  const s = section("Models", "Independent per-model profiles. Architecture adapter, tokenizer, chat template, context capability/allocation, output budget, reasoning, tool protocol, sampling, resource requirements and overrides are stored per model.");
  const { profiles, keys } = ensureModelSelection();
  const bar = el("div", { class: "cfg-toolbar" });
  const sel = el("select");
  for (const k of keys) sel.append(el("option", { value: k, text: k }));
  sel.value = cfg.modelSelection || "";
  sel.addEventListener("change", () => { cfg.modelSelection = sel.value; render(); });
  bar.append(el("label", { text: "Model profile" }), sel);
  s.append(bar);
  if (cfg.modelSelection && profiles[cfg.modelSelection]) {
    const p = el("div", { class: "cfg-grid" });
    renderValueForm(p, profiles[cfg.modelSelection], ["models", "profiles", cfg.modelSelection], render);
    s.append(p);
  }
  const addBar = el("div", { class: "cfg-toolbar" });
  const input = el("input", { type: "text", placeholder: "new model profile id" });
  input.style.width = "220px";
  addBar.append(el("label", { text: "Add profile" }), input,
    el("button", { class: "cfg-btn", text: "Add", onclick: () => {
      const id = input.value.trim();
      if (!id) return toast("Enter a profile id", "err");
      if (cfg.working.models.profiles[id]) return toast("Profile already exists", "err");
      cfg.working.models.profiles[id] = deep(cfg.working.models.profiles["default"] || {});
      cfg.modelSelection = id;
      markDirty(); render();
    } }),
    el("button", { class: "cfg-btn cfg-danger", text: "Delete selected", onclick: () => {
      if (!cfg.modelSelection || cfg.modelSelection === "default") return toast("Cannot delete the default profile", "err");
      delete cfg.working.models.profiles[cfg.modelSelection];
      cfg.modelSelection = null; markDirty(); render();
    } }));
  s.append(addBar);
  s.append(el("h3", { text: "Loaded model effective values" }));
  const loaded = cfg.diagnostics?.effectiveModels || [];
  s.append(kvTable(loaded.map((m) => [m.model, m.status, m.requestedContext, m.effectiveContext, m.outputReservation, m.availableInputContext, m.gpuAllocation]), ["Model", "Status", "Requested", "Effective", "Output reserve", "Available input", "GPU"]));
  container.append(s);
}

function renderProviders(container) {
  const s = section("Providers", "Native ENR and other configured inference providers. Provider ownership remains with ENR; EVO-Code accesses providers through documented APIs.");
  const grid = el("div", { class: "cfg-grid" });
  renderValueForm(grid, cfg.working.providers || {}, ["providers"], render);
  s.append(grid);
  const bar = el("div", { class: "cfg-toolbar" });
  bar.append(el("button", { class: "cfg-btn", text: "Test provider connectivity", onclick: testProviders }));
  s.append(bar);
  if (cfg.providerTest) {
    s.append(kvTable(cfg.providerTest.map((r) => [r.id, r.ok ? "REACHABLE" : "FAILED", r.detail]), ["Provider", "Result", "Details"]));
  }
  container.append(s);
}

function renderContext(container) {
  const s = section("Context & Memory", "Allocation policy, automatic context allocation, safety margin, output reservation, validation and memory-aware reduction. Effective context is calculated from the live model architecture and device memory, never blindly copied from configuration.");
  const grid = el("div", { class: "cfg-grid" });
  renderValueForm(grid, cfg.working.context || {}, ["context"], render);
  s.append(grid);
  s.append(el("h3", { text: "Runtime negotiation preview" }));
  const bar = el("div", { class: "cfg-toolbar" });
  const models = Object.keys(cfg.working.models?.profiles || {});
  const modelSel = el("select");
  for (const m of models) modelSel.append(el("option", { value: m, text: m }));
  const ctxInput = el("input", { type: "number", value: String(cfg.working.context?.defaultContextTokens || 32768) });
  ctxInput.style.width = "110px";
  const outInput = el("input", { type: "number", value: String(cfg.working.context?.outputReservationTokens || 4096) });
  outInput.style.width = "100px";
  bar.append(el("label", { text: "Model" }), modelSel,
    el("label", { text: "Requested context" }), ctxInput,
    el("label", { text: "Reserved output" }), outInput,
    el("button", { class: "cfg-btn", text: "Negotiate", onclick: async () => {
      try {
        cfg.negotiation = await api("/api/v1/config/negotiate", { method: "POST", body: {
          model: modelSel.value, requiredContext: Number(ctxInput.value), reservedOutput: Number(outInput.value),
          requiredCapabilities: ["chat", "streaming", "tool_calling"],
        } });
        render();
      } catch (e) { banner(e.message, "error"); toast(e.message, "err"); }
    } }));
  s.append(bar);
  if (cfg.negotiation) {
    const n = cfg.negotiation;
    s.append(kvTable([
      ["model", n.model], ["status", n.status], ["requestedContext", n.requestedContext], ["effectiveContext", n.effectiveContext],
      ["availableInputContext", n.availableInputContext], ["outputReservation", n.outputReservation],
      ["maxContext", n.maxContext], ["runtimeMaxContext", n.runtimeMaxContext], ["memoryBoundContext", n.memoryBoundContext],
      ["capabilities", (n.capabilities || []).join(", ")], ["gpuAllocation", n.gpuAllocation], ["reason", n.reason],
    ], ["Negotiation field", "Value"]));
    if ((n.conflicts || []).length) {
      s.append(kvTable(n.conflicts.map((c) => [c.field, c.owner, c.requested, c.effective, c.message]), ["Conflict field", "Owner", "Requested", "Effective", "Action"]));
    }
  }
  s.append(el("h3", { text: "Effective context of loaded models" }));
  const loaded = cfg.diagnostics?.effectiveModels || [];
  s.append(kvTable(loaded.map((m) => [m.model, m.requestedContext, m.effectiveContext, m.outputReservation, m.availableInputContext, m.maxContext, m.status, m.reason]),
    ["Model", "Requested", "Effective", "Output reserve", "Available input", "Model max", "Status", "Reason"]));
  container.append(s);
}

function renderRuntimeSettings(container) {
  const s = section("Runtime & Placement", "Placement policy (GPU_FIRST, CPU_FIRST, HYBRID, AUTO), KV placement (auto/host/gpu/hybrid), GPU reserve and budget, expert cache budget, and hybrid context/batch limits. Changes are applied to subsequent model loads through the ENR configuration authority.");
  const grid = el("div", { class: "cfg-grid" });
  renderValueForm(grid, cfg.working.runtime || {}, ["runtime"], render);
  s.append(grid);
  const notes = kvTable([
    ["Placement policy", "cuda | cpu | auto | hybrid | gpu_first | cpu_first"],
    ["KV placement", "auto | host | gpu | hybrid"],
    ["GPU reserve bytes", "Device memory kept free for runtime/allocator (non-negative)"],
    ["GPU budget bytes", "Upper cap on usable GPU budget; 0 = actual free device memory"],
    ["Expert cache bytes", "Bounded device LRU cache for streamed MoE experts; 0 disables GPU expert cache"],
    ["Hybrid context / batch", "0 = default context/batch planning limits"],
  ], ["Setting", "Meaning"]);
  s.append(el("h3", { text: "Placement settings reference" }));
  s.append(notes);
  container.append(s);
}

function renderInference(container) {
  const s = section("Inference", "Generation and reasoning defaults. Per-model profiles can override sampling and reasoning policy.");
  const grid = el("div", { class: "cfg-grid" });
  const gen = el("fieldset", { class: "cfg-group" });
  gen.append(el("legend", { text: "Generation" }));
  renderValueForm(gen, cfg.working.generation || {}, ["generation"], render);
  const rea = el("fieldset", { class: "cfg-group" });
  rea.append(el("legend", { text: "Reasoning" }));
  renderValueForm(rea, cfg.working.reasoning || {}, ["reasoning"], render);
  grid.append(gen, rea);
  s.append(grid);
  container.append(s);
}

function renderTools(container) {
  const s = section("Tool Compatibility", "Supported tool-call formats, native structured calling, chat-template compatibility, parsing, termination and tool-result continuation.");
  const grid = el("div", { class: "cfg-grid" });
  renderValueForm(grid, cfg.working.tools || {}, ["tools"], render);
  s.append(grid);
  s.append(el("h3", { text: "Model tool-call capability matrix" }));
  const rows = Object.entries(cfg.working.models?.profiles || {}).map(([name, p]) => {
    const tp = p.toolProtocol || {};
    const caps = p.contextCapabilities || {};
    return [name, p.architectureAdapter || "—", caps.supportsToolCalling === false ? "no" : "yes", tp.protocol || "—", tp.nativeStructured === false ? "no" : "yes", tp.continueAfterToolResult === false ? "no" : "yes"];
  });
  s.append(kvTable(rows, ["Model profile", "Adapter", "Tool calling capable", "Protocol", "Native structured", "Continue after result"]));
  container.append(s);
}

function renderProfiles(container) {
  const s = section("Profiles", "Built-in and user profiles. The active profile overlays the base configuration. ENR profiles are independent from EVO-Code profiles.");
  const profiles = cfg.working.profiles || {};
  const keys = Object.keys(profiles);
  if (!cfg.profileSelection || !keys.includes(cfg.profileSelection)) cfg.profileSelection = cfg.working.activeProfile || keys[0] || null;
  const bar = el("div", { class: "cfg-toolbar" });
  const activeSel = el("select");
  for (const k of keys) activeSel.append(el("option", { value: k, text: k }));
  activeSel.value = cfg.working.activeProfile || "DEFAULT";
  activeSel.addEventListener("change", () => { cfg.working.activeProfile = activeSel.value; markDirty(); renderSide(); });
  bar.append(el("label", { text: "Active profile" }), activeSel);
  const editSel = el("select");
  for (const k of keys) editSel.append(el("option", { value: k, text: k }));
  editSel.value = cfg.profileSelection || "";
  editSel.addEventListener("change", () => { cfg.profileSelection = editSel.value; render(); });
  bar.append(el("label", { text: "Edit profile" }), editSel);
  const nameInput = el("input", { type: "text", placeholder: "new profile name" });
  nameInput.style.width = "170px";
  bar.append(nameInput,
    el("button", { class: "cfg-btn", text: "Add profile", onclick: () => {
      const id = nameInput.value.trim().replace(/[^A-Za-z0-9_.-]/g, "_");
      if (!id) return toast("Enter a profile name", "err");
      if (cfg.working.profiles[id]) return toast("Profile already exists", "err");
      cfg.working.profiles[id] = { description: "", builtIn: false, overrides: {} };
      cfg.profileSelection = id;
      markDirty(); render();
    } }),
    el("button", { class: "cfg-btn cfg-danger", text: "Delete profile", onclick: () => {
      const id = cfg.profileSelection;
      if (!id || id === cfg.working.activeProfile) return toast("Cannot delete the active profile", "err");
      if (profiles[id]?.builtIn) return toast("Built-in profiles cannot be deleted", "err");
      delete cfg.working.profiles[id];
      cfg.profileSelection = cfg.working.activeProfile;
      markDirty(); render();
    } }));
  s.append(bar);
  if (cfg.profileSelection && profiles[cfg.profileSelection]) {
    const p = el("div");
    renderValueForm(p, profiles[cfg.profileSelection], ["profiles", cfg.profileSelection], render);
    s.append(p);
  }
  container.append(s);
}

function renderDiagnostics(container) {
  const s = section("Diagnostics", "Validation issues, effective runtime values, hardware, provider mapping and loaded-model context facts. No secrets are shown.");
  const bar = el("div", { class: "cfg-toolbar" });
  bar.append(el("button", { class: "cfg-btn", text: "Run validation", onclick: validateConfig }),
    el("button", { class: "cfg-btn", text: "Refresh diagnostics", onclick: refreshDiagnostics }));
  s.append(bar);
  const val = cfg.validation;
  if (val) {
    s.append(el("h3", { text: "Validation (" + (val.valid ? "valid" : "invalid") + ")" }));
    const issues = val.issues || [];
    s.append(issues.length ? kvTable(issues.map((i) => [i.severity, i.owner, i.path, i.message]), ["Severity", "Owner", "Path", "Message"]) : el("p", { class: "cfg-muted", text: "No validation issues." }));
  }
  const d = cfg.diagnostics || {};
  s.append(el("h3", { text: "Effective loaded models" }));
  const loaded = d.effectiveModels || [];
  s.append(loaded.length ? kvTable(loaded.map((m) => [m.model, m.status, m.requestedContext, m.effectiveContext, m.availableInputContext, m.maxContext, m.reason]), ["Model", "Status", "Requested", "Effective", "Input budget", "Max", "Reason"]) : el("p", { class: "cfg-muted", text: "No loaded models currently." }));
  s.append(el("h3", { text: "Hardware" }));
  const hw = d.hardware || {};
  const hwRows = [["processors", hw.processors], ["maxHeapBytes", hw.maxHeapBytes]];
  for (const g of (hw.devices || [])) {
    hwRows.push([g.name || ("device " + g.index),
      "type=" + g.type + "; total=" + g.totalMemoryBytes + " B; free=" + g.freeMemoryBytes + " B; driver=" + g.driverVersion]);
  }
  s.append(kvTable(hwRows, ["Hardware item", "Value"]));
  s.append(el("h3", { text: "Diagnostic snapshot" }));
  s.append(el("div", { class: "cfg-json", text: JSON.stringify(d, null, 2) }));
  container.append(s);
}

function renderConfiguration(container) {
  const s = section("Configuration", "ENR-owned persistence: atomic save, automatic recoverable backups, rollback, import/export, restore defaults. ENR never restarts services automatically.");
  const kv = el("div", { class: "cfg-kv" });
  kv.append(
    el("span", { class: "k", text: "Owner" }), el("span", { class: "v", text: "ENR" }),
    el("span", { class: "k", text: "Scheme" }), el("span", { class: "v", text: "schemaVersion " + cfg.working.schemaVersion }),
    el("span", { class: "k", text: "Revision" }), el("span", { class: "v", text: String(cfg.working.revision) }),
    el("span", { class: "k", text: "Config directory" }), el("span", { class: "v", text: cfg.snapshot?.configDirectory || "—" }),
    el("span", { class: "k", text: "Config file" }), el("span", { class: "v", text: cfg.snapshot?.configFile || "—" }),
    el("span", { class: "k", text: "Backups" }), el("span", { class: "v", text: cfg.snapshot?.backupDirectory || "—" }),
  );
  s.append(kv);
  const bar = el("div", { class: "cfg-toolbar" });
  const fileInput = el("input", { type: "file", accept: ".json,application/json" });
  fileInput.style.display = "none";
  fileInput.addEventListener("change", async () => {
    const file = fileInput.files && fileInput.files[0];
    if (!file) return;
    try {
      const parsed = JSON.parse(await file.text());
      delete parsed.exportedAt; delete parsed.exportMetadata; delete parsed.defaults; delete parsed.effective;
      delete parsed.diagnostics; delete parsed.validation; delete parsed.configDirectory; delete parsed.configFile;
      const res = await api("/api/v1/config/import", { method: "POST", body: { configuration: parsed, expectedRevision: cfg.working.revision } });
      toast(res.saved ? "Configuration imported and saved" : "Import validation failed", res.saved ? "" : "err");
      if (res.saved) await load(); else { cfg.validation = res.validation; render(); }
    } catch (e) { banner(e.message, "error"); toast(e.message, "err"); }
    fileInput.value = "";
  });
  bar.append(
    el("button", { class: "cfg-btn", text: "Export JSON", onclick: async () => {
      try {
        const exp = await api("/api/v1/config/export");
        const blob = new Blob([JSON.stringify(exp, null, 2)], { type: "application/json" });
        const a = el("a", { href: URL.createObjectURL(blob), download: "enr-config-export.json" });
        document.body.append(a); a.click(); a.remove();
        toast("Exported ENR configuration");
      } catch (e) { toast(e.message, "err"); }
    } }),
    el("button", { class: "cfg-btn", text: "Import JSON", onclick: () => fileInput.click() }),
    fileInput,
    el("button", { class: "cfg-btn", text: "Refresh backups", onclick: load }),
  );
  s.append(bar);
  s.append(el("h3", { text: "Backups and rollback" }));
  const backups = cfg.snapshot?.diagnostics?.backups || [];
  if (!backups.length) s.append(el("p", { class: "cfg-muted", text: "No backups yet. A backup is created automatically before every save/reset/rollback." }));
  else {
    s.append(kvTable(backups.map((b) => [b.id, b.createdAt, b.bytes, el("button", { class: "cfg-btn", text: "Rollback", onclick: async () => {
      if (!window.confirm("Roll back ENR configuration to " + b.id + "?")) return;
      try {
        const res = await api("/api/v1/config/rollback", { method: "POST", body: { backupId: b.id } });
        toast("Rolled back to " + b.id); await load();
      } catch (e) { banner(e.message, "error"); toast(e.message, "err"); }
    } })]), ["Backup id", "Created", "Bytes", "Action"]));
  }
  s.append(el("h3", { text: "Lifecycle impact" }));
  s.append(el("p", { class: "cfg-help", text: "Context/cache/model policy changes require reloading loaded models; backend policy changes require a service restart; no service is restarted automatically. The Save response reports the exact lifecycle impact. Conflict detection uses the configuration revision." }));
  container.append(s);
}

function render() {
  if (!cfg.working) return;
  document.querySelectorAll("#cfg-tabs button").forEach((b) => b.classList.toggle("active", b.dataset.tab === cfg.tab));
  const container = $("#cfg-content");
  container.innerHTML = "";
  switch (cfg.tab) {
    case "overview": renderOverview(container); break;
    case "models": renderModels(container); break;
    case "providers": renderProviders(container); break;
    case "context": renderContext(container); break;
    case "runtime": renderRuntimeSettings(container); break;
    case "inference": renderInference(container); break;
    case "tools": renderTools(container); break;
    case "profiles": renderProfiles(container); break;
    case "diagnostics": renderDiagnostics(container); break;
    case "configuration": renderConfiguration(container); break;
  }
  renderSide();
}

async function load() {
  try {
    const info = await (await fetch("/api/wcc/info")).json();
    cfg.apiBase = info.api_base_url || "";
    $("#cfg-conn").textContent = "connected " + cfg.apiBase;
    cfg.snapshot = await api("/api/v1/config");
    cfg.clean = stripDerived(cfg.snapshot);
    cfg.working = deep(cfg.clean);
    cfg.validation = cfg.snapshot.validation || null;
    cfg.diagnostics = cfg.snapshot.diagnostics || null;
    try { cfg.runtimeStatus = await api("/api/v1/status"); } catch { cfg.runtimeStatus = null; }
    banner("");
    render();
  } catch (e) {
    $("#cfg-conn").textContent = "disconnected";
    banner("Cannot load ENR configuration: " + e.message, "error");
  }
}

async function refreshDiagnostics() {
  try {
    const d = await api("/api/v1/config/diagnostics");
    cfg.diagnostics = d.diagnostics;
    cfg.validation = d.validation;
    try { cfg.runtimeStatus = await api("/api/v1/status"); } catch { /* optional */ }
    render();
    toast("Diagnostics refreshed");
  } catch (e) { banner(e.message, "error"); toast(e.message, "err"); }
}

async function validateConfig() {
  try {
    cfg.validation = await api("/api/v1/config/validate", { method: "POST", body: { configuration: cfg.working } });
    renderSide();
    banner(cfg.validation.valid ? "Configuration is valid." : "Configuration validation failed (" + (cfg.validation.errorCount || 0) + " errors).",
      cfg.validation.valid ? "ok" : "error");
    if (cfg.tab === "diagnostics") render();
    toast(cfg.validation.valid ? "Validation passed" : "Validation failed", cfg.validation.valid ? "" : "err");
  } catch (e) { banner(e.message, "error"); toast(e.message, "err"); }
}

async function saveConfig() {
  const btn = $("#cfg-save");
  btn.disabled = true;
  try {
    const res = await api("/api/v1/config", { method: "PUT", body: {
      configuration: cfg.working, expectedRevision: cfg.clean.revision,
    } });
    if (!res.saved) {
      cfg.validation = res.validation;
      banner("Configuration was not saved: validation failed.", "error");
      render();
      return;
    }
    cfg.snapshot = res.configuration;
    cfg.clean = stripDerived(cfg.snapshot);
    cfg.working = deep(cfg.clean);
    cfg.validation = cfg.snapshot.validation;
    cfg.diagnostics = cfg.snapshot.diagnostics;
    const life = res.lifecycle || {};
    banner("Saved revision " + res.revision + " — " + (life.message || "applied") + (life.requiresModelReload ? " · model reload required" : "") + (life.requiresServiceRestart ? " · service restart required" : ""), "ok");
    toast("ENR configuration saved (revision " + res.revision + ")");
    render();
  } catch (e) {
    if (e.status === 409) {
      banner("Conflict: " + e.message + " — current revision was not overwritten. Press Reload to fetch the latest configuration.", "error");
    } else {
      banner("Save failed: " + e.message, "error");
    }
    toast(e.message, "err");
  } finally { btn.disabled = false; }
}

async function resetDefaults() {
  if (!window.confirm("Restore built-in ENR DEFAULT configuration? A backup of the current configuration is created first.")) return;
  try {
    const res = await api("/api/v1/config/reset", { method: "POST", body: { expectedRevision: cfg.clean.revision } });
    cfg.snapshot = res.configuration;
    cfg.clean = stripDerived(cfg.snapshot);
    cfg.working = deep(cfg.clean);
    cfg.validation = cfg.snapshot.validation;
    cfg.diagnostics = cfg.snapshot.diagnostics;
    banner("Built-in ENR defaults restored (revision " + res.revision + ").", "ok");
    toast("Defaults restored");
    render();
  } catch (e) { banner(e.message, "error"); toast(e.message, "err"); }
}

async function testProviders() {
  try {
    const list = await api("/api/v1/providers");
    const providers = list.providers || list || [];
    const arr = Array.isArray(providers) ? providers : Object.values(providers);
    const results = [];
    for (const p of arr) {
      const id = p.id || p.name;
      if (!id) continue;
      try {
        const r = await api("/api/v1/providers/" + encodeURIComponent(id) + "/test", { method: "POST", body: {} });
        results.push({ id, ok: r.ok !== false && r.reachable !== false && r.success !== false, detail: JSON.stringify(r) });
      } catch (e) {
        results.push({ id, ok: false, detail: e.message });
      }
    }
    cfg.providerTest = results;
    render();
  } catch (e) { cfg.providerTest = [{ id: "providers", ok: false, detail: e.message }]; render(); }
}

document.querySelectorAll("#cfg-tabs button").forEach((b) => {
  b.addEventListener("click", () => { cfg.tab = b.dataset.tab; render(); });
});
$("#cfg-validate").addEventListener("click", validateConfig);
$("#cfg-save").addEventListener("click", saveConfig);
$("#cfg-reload").addEventListener("click", () => {
  if (JSON.stringify(cfg.working) !== JSON.stringify(cfg.clean) && !window.confirm("Discard unsaved ENR configuration changes and reload from disk?")) return;
  load();
});
$("#cfg-reset").addEventListener("click", resetDefaults);
load();
