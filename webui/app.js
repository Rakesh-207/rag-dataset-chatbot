/* ==========================================================================
   ScholarBase — RAG Dataset Chatbot UI logic (vanilla JS, no build step)
   ========================================================================== */
"use strict";

/* API base URL — "" means same origin as this page (works behind the tunnel
   and when served by FastAPI). For a Cloudflare Pages deploy, set e.g.
   "https://rag.sometunnel.online". */
const API_BASE = "";

/* ---------------------------------- state ---------------------------------- */
const DEFAULT_SETTINGS = {
  provider: null,          // null => server default
  model: "",               // "" => provider default
  topK: 5,
  minSimilarity: 0.3,
  temperature: 0.1,
  compare: false,
  compareB: "ollama",
};

const state = {
  settings: loadSettings(),
  providers: {},           // from /api/health: name -> {available, models, reason}
  defaultProvider: "mock",
  health: null,
  busy: false,
  evalRunning: false,
  convoId: 0,              // bumped by New chat; in-flight responses are dropped
};

function loadSettings() {
  try {
    const raw = localStorage.getItem("scholarbase.settings");
    if (!raw) return { ...DEFAULT_SETTINGS };
    return { ...DEFAULT_SETTINGS, ...JSON.parse(raw) };
  } catch { return { ...DEFAULT_SETTINGS }; }
}
function saveSettings() {
  try { localStorage.setItem("scholarbase.settings", JSON.stringify(state.settings)); } catch {}
}

/* ---------------------------------- els ---------------------------------- */
const $ = (id) => document.getElementById(id);
const els = {
  tabs: { chat: $("tab-chat"), eval: $("tab-eval") },
  views: { chat: $("view-chat"), eval: $("view-eval") },
  healthPill: $("health-pill"), healthDot: $("health-dot"), healthLabel: $("health-label"),
  messages: $("chat-messages"), chatScroll: $("chat-scroll"), hero: $("chat-empty"),
  composer: $("composer"), input: $("question-input"), sendBtn: $("send-btn"),
  compareToggle: $("compare-toggle"), compareBar: $("compare-bar"),
  compareA: $("compare-provider-a"), compareB: $("compare-provider-b"),
  drawer: $("settings-drawer"), backdrop: $("drawer-backdrop"),
  btnSettings: $("btn-settings"), btnCloseSettings: $("btn-close-settings"),
  providerList: $("provider-list"),
  modelPickerBtn: $("model-picker-btn"), mpLabel: $("mp-label"), mpBadge: $("mp-badge"),
  mpSpinner: $("mp-spinner"), pickerMenu: $("picker-menu"), btnNewchat: $("btn-newchat"),
  sliders: {
    topK: $("slider-top-k"), minSim: $("slider-min-sim"), temp: $("slider-temp"),
  },
  outs: { topK: $("out-top-k"), minSim: $("out-min-sim"), temp: $("out-temp") },
  sysinfo: $("sysinfo"), btnReset: $("btn-reset"),
  toasts: $("toasts"),
  evalProvider: $("eval-provider"), evalRun: $("eval-run"), evalStatus: $("eval-status"),
  evalStatusText: $("eval-status-text"), evalMetrics: $("eval-metrics"),
  evalResults: $("eval-results"), evalRows: $("eval-rows"), evalMeta: $("eval-meta"),
};

/* ---------------------------------- api ---------------------------------- */
async function api(path, options = {}, timeoutMs = 150000) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(`${API_BASE}${path}`, { ...options, signal: controller.signal });
    let data = null;
    try { data = await response.json(); } catch { /* non-JSON body */ }
    if (!response.ok) {
      const err = (data && data.error) || {};
      throw new ApiError(err.message || `Request failed (HTTP ${response.status})`, err.code || `HTTP_${response.status}`);
    }
    return data;
  } catch (error) {
    if (error instanceof ApiError) throw error;
    if (error.name === "AbortError") throw new ApiError("The request timed out. The provider may be busy — try again or switch provider.", "TIMEOUT");
    throw new ApiError(`Could not reach the API at ${API_BASE || "same origin"}. Is the server running?`, "NETWORK");
  } finally { clearTimeout(timer); }
}

class ApiError extends Error {
  constructor(message, code) { super(message); this.code = code; }
}

/* ---------------------------------- utils ---------------------------------- */
function escapeHtml(text) {
  const div = document.createElement("div");
  div.textContent = String(text ?? "");
  return div.innerHTML;
}

function toast(message, kind = "info", ttl = 5200) {
  const el = document.createElement("div");
  el.className = `toast is-${kind}`;
  const icon = kind === "error"
    ? '<svg class="toast-icon" viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 8v4M12 16h.01"/></svg>'
    : '<svg class="toast-icon" viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/></svg>';
  el.innerHTML = `${icon}<span>${escapeHtml(message)}</span>`;
  els.toasts.appendChild(el);
  setTimeout(() => { el.classList.add("leaving"); setTimeout(() => el.remove(), 240); }, ttl);
}

function providerDisplayName(name) {
  return { mock: "Mock", groq: "Groq", ollama: "Ollama" }[name] || name;
}

const PROVIDER_GROUP_LABELS = { groq: "Groq (cloud)", ollama: "Self-hosted (Ollama)", mock: "Offline" };

const MODEL_FRIENDLY_NAMES = {
  "openai/gpt-oss-120b": "GPT-OSS 120B",
  "openai/gpt-oss-safeguard-20b": "GPT-OSS Safeguard 20B",
  "openai/gpt-oss-20b": "GPT-OSS 20B",
  "qwen/qwen3.8-27b": "Qwen3.8 27B",
  "allam-2-7b": "Allam 2 7B",
  "llama-3.1-8b-instant": "Llama 3.1 8B (instant)",
  "llama3.2:3b": "Llama 3.2 3B",
  "hf.co/LiquidAI/LFM2-1.2B-GGUF:Q4_K_M": "LFM2 1.2B (edge)",
  "mock-extractive": "Mock (offline)",
};

function friendlyModel(modelId) {
  if (!modelId) return "";
  if (MODEL_FRIENDLY_NAMES[modelId]) return MODEL_FRIENDLY_NAMES[modelId];
  const tail = String(modelId).split("/").pop().split(":")[0];
  return tail.replace(/[-_.]/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());
}

function providerUnavailableHint(provider) {
  if (provider === "groq") return "add GROQ_API_KEY to enable";
  if (provider === "ollama") return "Ollama daemon not reachable";
  return "unavailable";
}

function providerDescription(name) {
  return {
    mock: "Offline extractive — always available",
    groq: "Groq cloud API · fastest generation",
    ollama: "Self-hosted on the VPS · private",
  }[name] || "";
}

/* ---------------------------------- tabs ---------------------------------- */
function showTab(which) {
  for (const key of ["chat", "eval"]) {
    const active = key === which;
    els.tabs[key].classList.toggle("is-active", active);
    els.tabs[key].setAttribute("aria-selected", String(active));
    els.views[key].classList.toggle("is-hidden", !active);
  }
  history.replaceState(null, "", which === "chat" ? "#chat" : "#eval");
}
els.tabs.chat.addEventListener("click", () => showTab("chat"));
els.tabs.eval.addEventListener("click", () => showTab("eval"));

/* ---------------------------------- health / config ---------------------------------- */
const _fallbackNotified = new Set();

/** Align the active provider/model selection with live availability + catalog. */
function reconcileActiveModel() {
  const providers = state.providers;
  const availableNames = Object.keys(providers).filter((p) => providers[p]?.available);
  // follow the server default until the user explicitly picks one
  if (!state.settings.provider) state.settings.provider = state.defaultProvider;
  // if the active provider vanished, fall back (notify once per provider)
  if (!providers[state.settings.provider]?.available && availableNames.length) {
    const fallback = providers[state.defaultProvider]?.available ? state.defaultProvider : availableNames[0];
    if (!_fallbackNotified.has(state.settings.provider)) {
      toast(`${providerDisplayName(state.settings.provider)} unavailable — using ${providerDisplayName(fallback)}`, "info");
      _fallbackNotified.add(state.settings.provider);
    }
    state.settings.provider = fallback;
    state.settings.model = "";
  }
  // resolve/drop stale model ids (provider catalogs rotate)
  const models = providers[state.settings.provider]?.models || [];
  if (!state.settings.model || (models.length && !models.includes(state.settings.model))) {
    state.settings.model = models[0] || "";
  }
  saveSettings();
}

async function refreshHealth() {
  els.healthLabel.textContent = "checking…";
  els.healthPill.className = "health-pill";
  try {
    const health = await api("/api/health", {}, 8000);
    state.health = health;
    state.providers = health.providers || {};
    state.defaultProvider = health.default_provider || "mock";
    const degraded = !state.providers[state.defaultProvider]?.available && Object.keys(state.providers).some((p) => state.providers[p]?.available);
    const anyUp = Object.values(state.providers).some((p) => p?.available);
    els.healthPill.classList.add(anyUp ? (degraded ? "is-degraded" : "is-ok") : "is-down");
    const datasetRows = health.dataset?.rows;
    els.healthLabel.textContent = anyUp
      ? `online${datasetRows ? ` · ${datasetRows} rows` : ""}`
      : "providers down";
    reconcileActiveModel();
    renderModelPicker();
    renderProviderCards();
    renderProviderSelects();
    renderEvalSelects();
    renderSysinfo();
  } catch (error) {
    els.healthPill.classList.add("is-down");
    els.healthLabel.textContent = "offline";
    els.modelPickerBtn.classList.add("is-ready"); // stop the spinner
    els.mpLabel.textContent = "offline";
    toast(error.message, "error");
  }
}

function renderSysinfo() {
  const h = state.health;
  if (!h) { els.sysinfo.innerHTML = ""; return; }
  const index = h.index || {};
  const rows = [
    ["Dataset rows", h.dataset?.rows ?? "—"],
    ["Index", index.state === "ready" ? `${index.documents ?? "?"} docs` : index.state || "—"],
    ["Embeddings", index.embedding_model?.split("/").pop() || h.dataset?.path || "—"],
    ["Default provider", providerDisplayName(h.default_provider)],
    ["API uptime", h.uptime_s != null ? `${Math.floor(h.uptime_s / 60)}m ${h.uptime_s % 60}s` : "—"],
  ];
  els.sysinfo.innerHTML = rows.map(([k, v]) => `<div class="sysinfo-row"><span>${escapeHtml(k)}</span><b>${escapeHtml(v)}</b></div>`).join("");
}

/* ---------------------------------- settings drawer ---------------------------------- */
function openDrawer() {
  els.drawer.classList.add("is-open");
  els.drawer.setAttribute("aria-hidden", "false");
  els.backdrop.hidden = false;
}
function closeDrawer() {
  els.drawer.classList.remove("is-open");
  els.drawer.setAttribute("aria-hidden", "true");
  els.backdrop.hidden = true;
}
els.btnSettings.addEventListener("click", openDrawer);
els.btnCloseSettings.addEventListener("click", closeDrawer);
els.backdrop.addEventListener("click", closeDrawer);
document.addEventListener("keydown", (e) => { if (e.key === "Escape") { closeDrawer(); closePicker(); } });

function renderProviderCards() {
  const order = ["mock", "groq", "ollama"];
  els.providerList.innerHTML = order.map((name) => {
    const info = state.providers[name] || { available: false, reason: "unknown" };
    const selected = (state.settings.provider || state.defaultProvider) === name;
    return `
      <label class="provider-card ${selected ? "is-selected" : ""}" data-provider="${name}">
        <input type="radio" name="provider" value="${name}" ${selected ? "checked" : ""}>
        <span class="provider-radio" aria-hidden="true"></span>
        <span class="provider-info">
          <span class="provider-name">${providerDisplayName(name)}</span>
          <span class="provider-desc">${escapeHtml(info.available ? providerDescription(name) : (info.reason || "unavailable"))}</span>
        </span>
        <span class="provider-avail ${info.available ? "is-ok" : "is-no"}">
          <span class="dot"></span>${info.available ? "available" : "off"}
        </span>
      </label>`;
  }).join("");

  els.providerList.querySelectorAll("input[name=provider]").forEach((radio) => {
    radio.addEventListener("change", () => {
      state.settings.provider = radio.value;
      state.settings.model = state.providers[radio.value]?.models?.[0] || ""; // provider default
      saveSettings();
      renderProviderCards();
      renderModelPicker();
      syncProviderSelects();
    });
  });
}

function renderModelDatalist() { /* replaced by the header model picker */ }

/* ------------------------- header model picker ------------------------- */
let pickerOpen = false;

function activeModelInfo() {
  const provider = state.settings.provider || state.defaultProvider;
  const models = state.providers[provider]?.models || [];
  const model = state.settings.model || models[0] || "";
  return { provider, model };
}

/** Header button: friendly model name + provider badge. */
function renderModelPicker() {
  if (!state.health) return; // keep the loading spinner until the catalog arrives
  const { provider, model } = activeModelInfo();
  els.modelPickerBtn.disabled = false;
  els.modelPickerBtn.classList.add("is-ready");
  els.mpLabel.textContent = friendlyModel(model) || providerDisplayName(provider);
  els.mpLabel.title = model || provider;
  els.mpBadge.textContent = providerDisplayName(provider);
  els.mpBadge.hidden = false;
  if (pickerOpen) renderPickerMenu();
}

/** Grouped, ChatGPT-style dropdown built from the live /api/health catalog. */
function renderPickerMenu() {
  const { provider: activeProvider, model: activeModel } = activeModelInfo();
  const order = ["groq", "ollama", "mock"];
  els.pickerMenu.innerHTML = order.map((name) => {
    const info = state.providers[name] || { available: false, models: [], reason: "" };
    const head = `<div class="picker-group-head"><span>${PROVIDER_GROUP_LABELS[name] || providerDisplayName(name)}</span>${
      info.available ? `<span class="picker-count">${info.models.length} model${info.models.length === 1 ? "" : "s"}</span>` : ""
    }</div>`;
    if (!info.available) {
      return `<div class="picker-group is-disabled">${head}<div class="picker-empty">${escapeHtml(providerUnavailableHint(name))}</div></div>`;
    }
    const items = info.models.map((m) => {
      const active = name === activeProvider && m === activeModel;
      return `<button type="button" class="picker-item ${active ? "is-active" : ""}" role="option" aria-selected="${active}" data-provider="${name}" data-model="${escapeHtml(m)}">
        <svg class="pi-check" viewBox="0 0 24 24" width="15" height="15" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="m5 12 5 5L20 7"/></svg>
        <span class="pi-name">${escapeHtml(friendlyModel(m))}</span>
        <span class="pi-id">${escapeHtml(m)}</span>
      </button>`;
    }).join("");
    return `<div class="picker-group">${head}${items}</div>`;
  }).join("");
}

function openPicker() {
  pickerOpen = true;
  renderPickerMenu(); // rebuild so availability is fresh at open time
  els.pickerMenu.hidden = false;
  els.modelPickerBtn.classList.add("is-open");
  els.modelPickerBtn.setAttribute("aria-expanded", "true");
}

function closePicker() {
  pickerOpen = false;
  els.pickerMenu.hidden = true;
  els.modelPickerBtn.classList.remove("is-open");
  els.modelPickerBtn.setAttribute("aria-expanded", "false");
}

function selectModel(provider, model) {
  if (!state.providers[provider]?.available) return;
  state.settings.provider = provider;
  state.settings.model = model || (state.providers[provider].models[0] || "");
  saveSettings();
  closePicker();
  renderModelPicker();
  renderProviderCards();  // drawer radio cards follow the picker
  syncProviderSelects();  // compare column A follows the picker
  renderEvalSelects();    // evaluation provider follows too
  toast(`${friendlyModel(state.settings.model)} · ${providerDisplayName(provider)} selected`, "info", 2200);
}

els.modelPickerBtn.addEventListener("click", (e) => {
  e.stopPropagation();
  pickerOpen ? closePicker() : openPicker();
});
els.pickerMenu.addEventListener("click", (e) => {
  const item = e.target.closest(".picker-item");
  if (!item) return;
  e.stopPropagation();
  selectModel(item.dataset.provider, item.dataset.model);
});
document.addEventListener("click", (e) => {
  if (pickerOpen && !e.target.closest(".model-picker")) closePicker();
});

/* ------------------------- new chat ------------------------- */
function clearConversation() {
  state.convoId += 1; // in-flight responses for the old conversation are dropped
  els.messages.innerHTML = "";
  els.hero.style.display = "";
  state.busy = false;
  els.sendBtn.disabled = !textarea.value.trim();
  toast("Conversation cleared", "info", 2400);
}
els.btnNewchat.addEventListener("click", clearConversation);

function bindSliders() {
  const fill = (input) => {
    const min = Number(input.min), max = Number(input.max), val = Number(input.value);
    input.style.setProperty("--fill", `${((val - min) / (max - min)) * 100}%`);
  };
  const specs = [
    { input: els.sliders.topK, out: els.outs.topK, key: "topK", fmt: (v) => String(v) },
    { input: els.sliders.minSim, out: els.outs.minSim, key: "minSimilarity", fmt: (v) => v.toFixed(2) },
    { input: els.sliders.temp, out: els.outs.temp, key: "temperature", fmt: (v) => v.toFixed(2) },
  ];
  for (const spec of specs) {
    const apply = () => {
      spec.out.textContent = spec.fmt(Number(spec.input.value));
      fill(spec.input);
    };
    spec.input.value = state.settings[spec.key];
    apply();
    spec.input.addEventListener("input", () => {
      state.settings[spec.key] = Number(spec.input.value);
      apply();
      saveSettings();
    });
    spec.fill = fill;
  }
  els.btnReset.addEventListener("click", () => {
    state.settings = { ...DEFAULT_SETTINGS };
    saveSettings();
    els.compareToggle.checked = false;
    state.settings.compare = false;
    syncCompareUI();
    hydrateControls();
    renderProviderCards();
    if (state.health) {
      reconcileActiveModel();
      renderModelPicker();
    }
    toast("Settings reset to defaults", "info");
  });
}

function hydrateControls() {
  els.sliders.topK.value = state.settings.topK;
  els.sliders.minSim.value = state.settings.minSimilarity;
  els.sliders.temp.value = state.settings.temperature;
  for (const input of Object.values(els.sliders)) input.dispatchEvent(new Event("input"));
  els.compareToggle.checked = state.settings.compare;
  syncCompareUI();
}

/* ---------------------------------- composer / compare ---------------------------------- */
function renderProviderSelects() {
  const options = Object.keys(state.providers)
    .map((name) => ({ name, ok: state.providers[name]?.available }))
    .filter((p) => p.ok);
  const html = options.map((p) => `<option value="${p.name}">${providerDisplayName(p.name)}</option>`).join("");
  els.compareA.innerHTML = html;
  els.compareB.innerHTML = html;
  const first = options[0]?.name || "mock";
  if (![...els.compareA.options].some((o) => o.value === (state.settings.provider || state.defaultProvider))) {
    els.compareA.value = first;
  } else {
    els.compareA.value = state.settings.provider || state.defaultProvider;
  }
  els.compareB.value = [...els.compareB.options].some((o) => o.value === state.settings.compareB)
    ? state.settings.compareB
    : (options.find((p) => p.name !== els.compareA.value)?.name || first);
}

function syncProviderSelects() {
  const provider = state.settings.provider || state.defaultProvider;
  if ([...els.compareA.options].some((o) => o.value === provider)) els.compareA.value = provider;
}

function syncCompareUI() {
  els.compareBar.hidden = !state.settings.compare;
}
els.compareToggle.addEventListener("change", () => {
  state.settings.compare = els.compareToggle.checked;
  saveSettings();
  syncCompareUI();
});
els.compareA.addEventListener("change", () => {
  state.settings.provider = els.compareA.value;
  state.settings.model = state.providers[els.compareA.value]?.models?.[0] || "";
  saveSettings();
  renderProviderCards();
  renderModelPicker();
});
els.compareB.addEventListener("change", () => { state.settings.compareB = els.compareB.value; saveSettings(); });

const textarea = els.input;
function autosize() {
  textarea.style.height = "auto";
  textarea.style.height = `${Math.min(textarea.scrollHeight, 160)}px`;
}
textarea.addEventListener("input", () => { autosize(); els.sendBtn.disabled = !textarea.value.trim() || state.busy; });
textarea.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); els.composer.requestSubmit(); }
});
els.composer.addEventListener("submit", (e) => {
  e.preventDefault();
  const question = textarea.value.trim();
  if (!question || state.busy) return;
  textarea.value = ""; autosize(); els.sendBtn.disabled = true;
  if (state.settings.compare) sendCompare(question); else sendChat(question);
});
document.querySelectorAll("#example-chips .chip").forEach((chip) => {
  chip.addEventListener("click", () => { textarea.value = chip.dataset.q; autosize(); els.sendBtn.disabled = false; textarea.focus(); });
});

/* ---------------------------------- chat rendering ---------------------------------- */
function scrollChat() {
  els.chatScroll.scrollTop = els.chatScroll.scrollHeight;
}
function hideHero() { els.hero.style.display = "none"; }

function addUserMessage(question) {
  hideHero();
  const el = document.createElement("div");
  el.className = "msg msg-user";
  el.innerHTML = `<div class="bubble">${escapeHtml(question)}</div>`;
  els.messages.appendChild(el);
  scrollChat();
}

function latencyCaption(payload) {
  const l = payload.latency_ms || {};
  const parts = [];
  if (l.retrieval != null) parts.push(`retrieval ${l.retrieval} ms`);
  if (l.generation != null) parts.push(`generation ${l.generation} ms`);
  if (l.total != null) parts.push(`total ${l.total} ms`);
  return parts.join(" · ");
}

function sourceCardHtml(source, rank) {
  const pct = Math.round((source.similarity || 0) * 100);
  return `
    <div class="source-card" style="animation-delay:${rank * 60}ms">
      <div class="source-top">
        <span class="cat-chip">${escapeHtml(source.category || "general")}</span>
        <span class="row-id">row #${escapeHtml(source.id)}</span>
        <span class="sim-num">${pct}% match</span>
      </div>
      <div class="sim-bar"><div class="sim-fill" style="width:${pct}%"></div></div>
      <p class="source-q">Q: ${escapeHtml(source.question)}</p>
      <p class="source-a">A: ${escapeHtml(source.answer)}</p>
    </div>`;
}

function answerCardHtml(payload) {
  const refusal = payload.refusal;
  const grounded = payload.grounded && !refusal;
  const sources = payload.sources || [];
  return `
    <div class="answer-card ${refusal ? "is-refusal" : ""}">
      <div class="answer-text">${escapeHtml(payload.answer)}</div>
      ${refusal && payload.refusal_hint ? `<div class="refusal-hint">💡 ${escapeHtml(payload.refusal_hint)}</div>` : ""}
      ${payload.note ? `<div class="note-line">ⓘ ${escapeHtml(payload.note)}</div>` : ""}
      <div class="answer-caption">
        ${payload.meta ? '<span class="badge badge-meta">◇ dataset overview</span>' : ""}
        ${grounded ? '<span class="badge badge-grounded">✓ grounded</span>' : ""}
        ${refusal ? '<span class="badge badge-refusal">⚠ not found in dataset</span>' : ""}
        <span class="badge badge-chip">${escapeHtml(providerDisplayName(payload.provider))} · ${escapeHtml(payload.model || "")}</span>
        <span>${escapeHtml(latencyCaption(payload))}</span>
      </div>
      ${sources.length ? `
        <details class="sources">
          <summary>
            <svg class="chev" viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round"><path d="m9 6 6 6-6 6"/></svg>
            Sources (${sources.length})
          </summary>
          <div class="source-list">${sources.map(sourceCardHtml).join("")}</div>
        </details>` : ""}
    </div>`;
}

function appendAnswer(payload) {
  const el = document.createElement("div");
  el.className = "msg msg-bot";
  el.innerHTML = answerCardHtml(payload);
  els.messages.appendChild(el);
  scrollChat();
}

function appendTyping(question) {
  hideHero();
  const el = document.createElement("div");
  el.className = "msg msg-bot typing";
  el.innerHTML = `
    <div class="answer-card">
      <div class="typing-row">
        <span class="typing-dots"><i></i><i></i><i></i></span>
        <span class="typing-label"><span class="shimmer">retrieving from the dataset…</span></span>
      </div>
    </div>`;
  els.messages.appendChild(el);
  scrollChat();
  return el;
}

function removeTyping(el) { el.remove(); }

function setBusy(busy) {
  state.busy = busy;
  els.sendBtn.disabled = busy || !textarea.value.trim();
}

async function sendChat(question) {
  addUserMessage(question);
  const typing = appendTyping(question);
  const convo = state.convoId; // New chat mid-flight discards this response
  setBusy(true);
  const provider = state.settings.provider || state.defaultProvider;
  const body = {
    question,
    provider,
    model: state.settings.model || undefined,
    top_k: state.settings.topK,
    min_similarity: state.settings.minSimilarity,
    temperature: state.settings.temperature,
  };
  try {
    const payload = await api("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (convo !== state.convoId) return;
    removeTyping(typing);
    appendAnswer(payload);
  } catch (error) {
    if (convo !== state.convoId) return;
    removeTyping(typing);
    appendErrorBubble(error);
    toast(error.message, "error");
  } finally {
    if (convo === state.convoId) {
      setBusy(false);
      textarea.focus();
    }
  }
}

function appendErrorBubble(error) {
  const el = document.createElement("div");
  el.className = "msg msg-bot";
  el.innerHTML = `<div class="compare-error">✕ ${escapeHtml(error.message)}</div>`;
  els.messages.appendChild(el);
  scrollChat();
}

async function sendCompare(question) {
  addUserMessage(question);
  const typing = appendTyping(question);
  const convo = state.convoId;
  setBusy(true);
  const body = {
    question,
    providers: [els.compareA.value, els.compareB.value],
    model: state.settings.model || undefined,
    top_k: state.settings.topK,
    min_similarity: state.settings.minSimilarity,
    temperature: state.settings.temperature,
  };
  try {
    const data = await api("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    }, 200000);
    if (convo !== state.convoId) return;
    removeTyping(typing);

    const wrap = document.createElement("div");
    wrap.className = "msg msg-bot";
    const cols = data.results.map((result) => {
      if (!result.ok) {
        return `<div><div class="compare-col-head"><span class="provider-tag">${providerDisplayName(result.provider)}</span></div>
                <div class="compare-error">✕ ${escapeHtml(result.error || "failed")}</div></div>`;
      }
      return `<div>
        <div class="compare-col-head">
          <span class="provider-tag">${providerDisplayName(result.provider)}</span>
          ${result.refusal ? '<span class="badge badge-refusal">⚠ refusal</span>' : '<span class="badge badge-grounded">✓ grounded</span>'}
          <span style="margin-left:auto;color:var(--text-faint);font-size:11.5px">${escapeHtml(latencyCaption(result))}</span>
        </div>
        ${answerCardHtml(result)}
      </div>`;
    });
    wrap.innerHTML = `<div class="compare-grid">${cols.join("")}</div>`;
    els.messages.appendChild(wrap);
    scrollChat();
  } catch (error) {
    if (convo !== state.convoId) return;
    removeTyping(typing);
    appendErrorBubble(error);
    toast(error.message, "error");
  } finally {
    if (convo === state.convoId) setBusy(false);
  }
}

/* ---------------------------------- evaluation ---------------------------------- */
function renderEvalSelects() {
  const options = Object.keys(state.providers).filter((p) => state.providers[p]?.available);
  els.evalProvider.innerHTML = options
    .map((p) => `<option value="${p}">${providerDisplayName(p)}</option>`)
    .join("") || '<option value="mock">Mock</option>';
  const preferred = state.settings.provider || state.defaultProvider;
  els.evalProvider.value = [...els.evalProvider.options].some((o) => o.value === preferred)
    ? preferred
    : "mock";
}

const TYPE_LABELS = { factual: "factual", paraphrased: "paraphrased", out_of_dataset: "out-of-dataset" };

function renderEvaluation(data) {
  const s = data.summary || {};
  const pct = (v) => `${Math.round((v || 0) * 100)}%`;
  const toneClass = (v) => (v >= 0.9 ? "good" : v >= 0.6 ? "mid" : "bad");
  const metrics = [
    { label: "In-dataset accuracy", value: pct(s.in_dataset_accuracy), cls: toneClass(s.in_dataset_accuracy) },
    { label: "Refusal accuracy (out-of-dataset)", value: pct(s.refusal_accuracy), cls: toneClass(s.refusal_accuracy) },
    { label: "Mean best similarity", value: (s.mean_best_similarity ?? 0).toFixed(3), cls: "" },
    { label: "Mean latency", value: `${Math.round((s.mean_latency_s || 0) * 1000)} ms`, cls: "" },
  ];
  els.evalMetrics.innerHTML = metrics.map((m, i) => `
    <div class="metric-card" style="animation-delay:${i * 70}ms">
      <div class="metric-value ${m.cls}">${escapeHtml(m.value)}</div>
      <div class="metric-label">${escapeHtml(m.label)}</div>
    </div>`).join("");
  els.evalMetrics.hidden = false;

  els.evalRows.innerHTML = (data.results || []).map((r) => `
    <tr>
      <td class="num-cell">${escapeHtml(r.id)}</td>
      <td class="type-cell">${escapeHtml(TYPE_LABELS[r.type] || r.type)}</td>
      <td class="q-cell">${escapeHtml(r.question)}</td>
      <td><span class="pill pill-${escapeHtml(r.verdict)}">${escapeHtml(r.verdict)}</span>${r.error ? `<div style="color:var(--text-faint);font-size:11px;margin-top:3px">${escapeHtml(r.error)}</div>` : ""}</td>
      <td class="num-cell">${Number(r.best_similarity || 0).toFixed(3)}</td>
      <td class="num-cell">${Math.round((r.latency_s || 0) * 1000)} ms</td>
    </tr>`).join("");
  els.evalResults.hidden = false;
  els.evalMeta.textContent =
    `${data.provider} · ${data.model || ""} · ${(data.elapsed_s ?? 0).toFixed(1)}s run${data.cached ? " · cached (run with refresh to redo)" : ""}`;
}

async function runEvaluation() {
  if (state.evalRunning) return;
  state.evalRunning = true;
  els.evalRun.disabled = true;
  els.evalStatus.hidden = false;
  els.evalStatusText.innerHTML = '<span class="shimmer">Running the 16-case battery — retrieval + generation per case…</span>';
  els.evalMetrics.hidden = true;
  els.evalResults.hidden = true;
  try {
    const provider = els.evalProvider.value;
    const data = await api(`/api/evaluate?provider=${encodeURIComponent(provider)}`, {}, 620000);
    els.evalStatus.hidden = true;
    renderEvaluation(data);
    if (data.note) toast(data.note, "info");
  } catch (error) {
    els.evalStatus.hidden = true;
    els.evalStatusText.textContent = error.message;
    toast(error.message, "error", 8000);
  } finally {
    state.evalRunning = false;
    els.evalRun.disabled = false;
  }
}
els.evalRun.addEventListener("click", runEvaluation);
els.evalProvider.addEventListener("change", () => { state.settings.provider = els.evalProvider.value; saveSettings(); });

/* ---------------------------------- boot ---------------------------------- */
function applyHashRoute() {
  showTab(location.hash === "#eval" ? "eval" : "chat");
}
window.addEventListener("hashchange", applyHashRoute);

function boot() {
  bindSliders();
  hydrateControls();
  applyHashRoute();
  refreshHealth().then(() => { renderEvalSelects(); });
  setInterval(refreshHealth, 60000); // keep availability badges fresh
  autosize();
}
boot();
